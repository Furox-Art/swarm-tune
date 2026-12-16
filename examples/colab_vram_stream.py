"""Example: Combine vram-stream (local VRAM+RAM workspace) with swarm-tune (multi-node Top-K sync)."""
import torch
from vram_stream import verify_cuda_workspace
from swarm_tune import SwarmTrainer, compress_delta
from swarm_tune.compress import compression_stats


def main() -> None:
    report = verify_cuda_workspace(vram_bytes=16 * 2**20, ram_bytes=16 * 2**20)
    print(f"[vram-stream] Verified={report['verified']}, GPU accessible={report['gpu_accessible_bytes']} bytes")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.nn.Linear(256, 256).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.SGD(model.parameters(), lr=0.05)

    trainer = SwarmTrainer(model, opt, top_k_ratio=0.1, max_runtime_seconds=3600, stop_before_seconds=120)
    steps_done, losses = trainer.train_steps(
        lambda m, o: (o.zero_grad(), loss := (m(torch.randn(8, 256, device=device)) ** 2).mean(), loss.backward(), o.step(), loss.item())[-1],
        num_steps=5,
    )
    trained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    compressed = {k: compress_delta(trained_state[k] - base_state[k], 0.1) for k in base_state}
    raw_b, comp_b, ratio = compression_stats(base_state, compressed)
    print(f"[swarm-tune] {steps_done} steps, last_loss={losses[-1]:.4f}, compression={ratio:.1f}x ({raw_b} -> {comp_b} bytes)")
    trainer.close()


if __name__ == "__main__":
    main()
