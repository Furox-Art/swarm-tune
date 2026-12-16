import socket
import threading
import tempfile
from pathlib import Path
import torch

from swarm_tune import (
    SwarmTrainer,
    compress_delta,
    decompress_delta,
    merge_state_dicts,
    run_coordinator_round,
    save_merged_to_drive,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_compress_and_decompress():
    tensor = torch.zeros(1000)
    tensor[5] = 4.0
    tensor[42] = -2.0
    payload = compress_delta(tensor, top_k_ratio=0.01)
    assert payload["values"].dtype == torch.int8
    assert payload["values"].numel() == 10
    reconstructed = decompress_delta(payload)
    assert abs(reconstructed[5].item() - 4.0) < 0.05
    assert abs(reconstructed[42].item() + 2.0) < 0.05


def test_merge_and_save_to_drive():
    sd1 = {"w": torch.tensor([1.0, 3.0])}
    sd2 = {"w": torch.tensor([3.0, 5.0])}
    merged = merge_state_dicts([sd1, sd2])
    assert torch.allclose(merged["w"], torch.tensor([2.0, 4.0]))

    with tempfile.TemporaryDirectory() as tmp:
        out = save_merged_to_drive([sd1, sd2], drive_dir=tmp, filename="test.pt")
        assert out.exists()
        loaded = torch.load(out, weights_only=True)
        assert torch.allclose(loaded["w"], torch.tensor([2.0, 4.0]))


def test_end_to_end_coordinator_and_workers():
    port = _free_port()
    base_model = torch.nn.Linear(16, 16)
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    with tempfile.TemporaryDirectory() as tmp:
        result = {}

        def _host():
            out_path, merged_state = run_coordinator_round(
                base_state=base_state,
                host="127.0.0.1",
                port=port,
                expected_workers=2,
                drive_dir=tmp,
                filename="swarm_merged.pt",
            )
            result["out_path"] = out_path
            result["keys"] = len(merged_state)

        t = threading.Thread(target=_host, daemon=True)
        t.start()

        synced_states = []

        def _worker():
            m = torch.nn.Linear(16, 16)
            m.load_state_dict(base_state)
            opt = torch.optim.SGD(m.parameters(), lr=0.05)
            trainer = SwarmTrainer(m, opt, top_k_ratio=0.2, max_runtime_seconds=600, stop_before_seconds=60)

            def _step(mod, o):
                x = torch.randn(4, 16)
                loss = (mod(x) ** 2).mean()
                o.zero_grad()
                loss.backward()
                o.step()
                return loss.item()

            done, _ = trainer.train_steps(_step, 3)
            assert done == 3
            merged = trainer.sync_round(base_state, "127.0.0.1", port, timeout=10)
            synced_states.append(merged)
            trainer.close()

        workers = [threading.Thread(target=_worker) for _ in range(2)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=10)

        t.join(timeout=10)
        assert result["keys"] == len(base_state)
        assert Path(result["out_path"]).exists()
        assert len(synced_states) == 2
        assert torch.allclose(synced_states[0]["weight"], synced_states[1]["weight"])


def test_graceful_stop_before_timeout():
    m = torch.nn.Linear(8, 8)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    # max_runtime_seconds=10, stop_before_seconds=15 -> should stop immediately
    trainer = SwarmTrainer(m, opt, max_runtime_seconds=10.0, stop_before_seconds=15.0)
    done, _ = trainer.train_steps(lambda mod, o: 0.0, 5)
    trainer.close()
    assert done == 0


def test_load_text_samples():
    from swarm_tune.cli import load_text_samples

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "data.jsonl"
        p.write_text('{"text": "hello"}\n{"prompt": "world"}\n', encoding="utf-8")
        assert load_text_samples(str(p)) == ["hello", "world"]


def test_error_feedback_residuals():
    from swarm_tune.trainer import compute_compressed_deltas

    base = {"w": torch.zeros(100)}
    trained = {"w": torch.linspace(0.01, 1.0, 100)}
    residuals = {}
    compute_compressed_deltas(base, trained, top_k_ratio=0.1, residuals=residuals)
    assert "w" in residuals
    assert residuals["w"].abs().sum().item() > 0


def test_load_checkpoint_and_compression_stats():
    from swarm_tune import load_checkpoint
    from swarm_tune.compress import compression_stats

    base = {"w": torch.zeros(1000)}
    compressed = {"w": compress_delta(torch.ones(1000), top_k_ratio=0.1)}
    raw_b, comp_b, ratio = compression_stats(base, compressed)
    assert raw_b == 4000
    assert comp_b == 500
    assert ratio == 8.0

    with tempfile.TemporaryDirectory() as tmp:
        out = save_merged_to_drive([{"w": torch.tensor([2.0, 4.0])}], drive_dir=tmp, filename="ckpt.pt")
        loaded = load_checkpoint(out)
        assert torch.allclose(loaded["w"], torch.tensor([2.0, 4.0]))
