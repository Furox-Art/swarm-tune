from concurrent.futures import Future, ThreadPoolExecutor
import time
import torch
from swarm_tune.compress import compress_delta, decompress_delta
from swarm_tune.checkpoint import save_merged_to_drive
from swarm_tune.tunnel import send_payload, serve_round


def compute_compressed_deltas(
    base_state: dict[str, torch.Tensor],
    trained_state: dict[str, torch.Tensor],
    top_k_ratio: float = 0.1,
) -> dict[str, dict]:
    """Compute weight deltas and compress each tensor with Top-K + int8."""
    compressed: dict[str, dict] = {}
    for key, base_val in base_state.items():
        if not base_val.is_floating_point():
            continue
        delta = trained_state[key].detach().cpu().float() - base_val.detach().cpu().float()
        compressed[key] = compress_delta(delta, top_k_ratio=top_k_ratio)
    return compressed


def apply_compressed_deltas(
    base_state: dict[str, torch.Tensor],
    compressed_deltas: dict[str, dict],
) -> dict[str, torch.Tensor]:
    """Reconstruct a full state_dict by applying compressed deltas to base_state."""
    updated: dict[str, torch.Tensor] = {}
    for key, base_val in base_state.items():
        if key in compressed_deltas:
            delta = decompress_delta(compressed_deltas[key], device="cpu")
            updated[key] = (base_val.detach().cpu().float() + delta).to(base_val.dtype)
        else:
            updated[key] = base_val.detach().cpu().clone()
    return updated


class SwarmTrainer:
    """Local trainer with graceful timeout stop, Top-K delta compression, and async send."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        top_k_ratio: float = 0.1,
        max_runtime_seconds: float | None = None,
        stop_before_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.top_k_ratio = top_k_ratio
        self.max_runtime_seconds = max_runtime_seconds
        self.stop_before_seconds = stop_before_seconds
        self.start_time = time.monotonic()
        self._executor = ThreadPoolExecutor(max_workers=1)

    def should_stop(self) -> bool:
        if self.max_runtime_seconds is None:
            return False
        elapsed = time.monotonic() - self.start_time
        return elapsed >= max(0.0, self.max_runtime_seconds - self.stop_before_seconds)

    def train_steps(self, step_fn, num_steps: int) -> tuple[int, list[float]]:
        """Run up to num_steps, stopping gracefully before timeout."""
        losses: list[float] = []
        completed = 0
        self.model.train()
        for _ in range(num_steps):
            if self.should_stop():
                break
            loss_val = float(step_fn(self.model, self.optimizer))
            losses.append(loss_val)
            completed += 1
        return completed, losses

    def send_deltas_async(
        self,
        base_state: dict[str, torch.Tensor],
        host: str,
        port: int,
    ) -> Future:
        """Compress deltas and send to coordinator in a background thread."""
        trained_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        compressed = compute_compressed_deltas(base_state, trained_state, self.top_k_ratio)
        return self._executor.submit(send_payload, host, port, compressed)

    def close(self) -> None:
        self._executor.shutdown(wait=True)


def run_coordinator_round(
    base_state: dict[str, torch.Tensor],
    host: str = "0.0.0.0",
    port: int = 29500,
    expected_workers: int = 1,
    drive_dir: str = "/content/drive/MyDrive/swarm-tune",
    filename: str | None = None,
):
    """Collect compressed deltas from workers, merge them, and save to Google Drive."""
    def _handle(compressed_deltas: dict[str, dict]):
        worker_state = apply_compressed_deltas(base_state, compressed_deltas)
        return {"status": "ok"}, worker_state

    worker_states = serve_round(host, port, expected_workers, _handle)
    out_path = save_merged_to_drive(worker_states, drive_dir=drive_dir, filename=filename)
    return out_path, worker_states
