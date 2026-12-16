from concurrent.futures import Future, ThreadPoolExecutor
import time
import torch
from swarm_tune.compress import compress_delta, decompress_delta
from swarm_tune.checkpoint import save_merged_to_drive
from swarm_tune.merge import merge_state_dicts
from swarm_tune.tunnel import send_payload, serve_round


def compute_compressed_deltas(
    base_state: dict[str, torch.Tensor],
    trained_state: dict[str, torch.Tensor],
    top_k_ratio: float = 0.1,
    residuals: dict[str, torch.Tensor] | None = None,
) -> dict[str, dict]:
    """Compute weight deltas with optional error feedback and compress with Top-K + int8."""
    compressed: dict[str, dict] = {}
    for key, base_val in base_state.items():
        if not base_val.is_floating_point():
            continue
        delta = trained_state[key].detach().cpu().float() - base_val.detach().cpu().float()
        if residuals is not None and key in residuals:
            delta = delta + residuals[key]
        payload = compress_delta(delta, top_k_ratio=top_k_ratio)
        compressed[key] = payload
        if residuals is not None:
            sent = decompress_delta(payload, device="cpu")
            residuals[key] = delta - sent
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
    """Local trainer with graceful timeout stop, Top-K error feedback, and async sync."""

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
        self.residuals: dict[str, torch.Tensor] = {}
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
        """Compress deltas (accumulating error-feedback residuals) and send in background."""
        trained_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        compressed = compute_compressed_deltas(
            base_state, trained_state, self.top_k_ratio, residuals=self.residuals
        )
        return self._executor.submit(send_payload, host, port, compressed)

    def sync_round(
        self,
        base_state: dict[str, torch.Tensor],
        host: str,
        port: int,
        timeout: float = 120.0,
    ) -> dict[str, torch.Tensor]:
        """Send compressed deltas, receive merged state_dict if provided, and load into model."""
        reply = self.send_deltas_async(base_state, host, port).result(timeout=timeout)
        if isinstance(reply, dict) and "merged_deltas" in reply:
            merged_state = apply_compressed_deltas(base_state, reply["merged_deltas"])
            self.model.load_state_dict(merged_state, strict=False)
            return merged_state
        return base_state

    def close(self) -> None:
        self._executor.shutdown(wait=True)


def run_coordinator_round(
    base_state: dict[str, torch.Tensor],
    host: str = "0.0.0.0",
    port: int = 29500,
    expected_workers: int = 1,
    drive_dir: str = "/content/drive/MyDrive/swarm-tune",
    filename: str | None = None,
    top_k_ratio: float = 0.1,
):
    """Collect compressed deltas from all workers, merge them, save to Drive, and broadcast merged deltas back."""
    merged_holder: dict[str, object] = {}

    def _handle(compressed_deltas: dict[str, dict]):
        worker_state = apply_compressed_deltas(base_state, compressed_deltas)
        return {"status": "ok"}, worker_state

    def _merge_and_reply(worker_states: list[dict[str, torch.Tensor]]):
        merged_state = merge_state_dicts(worker_states)
        out_path = save_merged_to_drive(worker_states, drive_dir=drive_dir, filename=filename)
        merged_deltas = compute_compressed_deltas(base_state, merged_state, top_k_ratio=top_k_ratio)
        merged_holder["merged_state"] = merged_state
        merged_holder["out_path"] = out_path
        return {"status": "ok", "merged_deltas": merged_deltas}

    serve_round(host, port, expected_workers, _handle, merge_fn=_merge_and_reply)
    return merged_holder["out_path"], merged_holder["merged_state"]
