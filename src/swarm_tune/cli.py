import argparse
import json
from pathlib import Path
import torch
from swarm_tune.checkpoint import load_checkpoint
from swarm_tune.trainer import SwarmTrainer, run_coordinator_round
from swarm_tune.tunnel import ssh_tunnel


def load_text_samples(dataset_path: str | None) -> list[str]:
    """Load training texts from a .jsonl or .txt file."""
    if dataset_path is None:
        return []
    path = Path(dataset_path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix == ".jsonl":
        samples = []
        for line in lines:
            obj = json.loads(line)
            text = obj.get("text") or obj.get("prompt") or obj.get("content") or str(obj)
            samples.append(text)
        return samples
    return lines


def _load_model_and_state(model_name: str | None, device: str, for_training: bool = False) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    if model_name is None:
        model = torch.nn.Linear(64, 64).to(device)
    else:
        from transformers import AutoModelForCausalLM
        # Keep FP32 weights during training so autocast + GradScaler work without NaN.
        dtype = torch.float32 if for_training else torch.float16
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return model, base_state


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="swarm-tune",
        description="Distributed multi-node training over SSH tunnels with Top-K compression and Drive merge.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    host_p = sub.add_parser("host", help="Start coordinator node and save merged model to Drive.")
    host_p.add_argument("--model", default=None, help="Optional Hugging Face model ID.")
    host_p.add_argument("--bind", default="0.0.0.0")
    host_p.add_argument("--port", type=int, default=29500)
    host_p.add_argument("--workers", type=int, default=1)
    host_p.add_argument("--rounds", type=int, default=1)
    host_p.add_argument("--drive-dir", default="/content/drive/MyDrive/swarm-tune")
    host_p.add_argument("--filename", default=None)
    host_p.add_argument("--resume", default=None, help="Optional checkpoint .pt path to resume from.")

    join_p = sub.add_parser("join", help="Train locally and send Top-K deltas to coordinator.")
    join_p.add_argument("--model", default=None, help="Optional Hugging Face model ID.")
    join_p.add_argument("--dataset", default=None, help="Optional .txt or .jsonl dataset path.")
    join_p.add_argument("--host", default="127.0.0.1")
    join_p.add_argument("--port", type=int, default=29500)
    join_p.add_argument("--ssh-target", default=None, help="Optional user@host for SSH tunnel.")
    join_p.add_argument("--top-k", type=float, default=0.1)
    join_p.add_argument("--steps", type=int, default=5)
    join_p.add_argument("--rounds", type=int, default=1)
    join_p.add_argument("--max-minutes", type=float, default=None)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.command == "host":
        _, base_state = _load_model_and_state(args.model, device="cpu", for_training=False)
        if args.resume:
            base_state = load_checkpoint(args.resume)
            print(f"[swarm-tune] Resumed host weights from {args.resume}")
        print(f"[swarm-tune] Host listening on {args.bind}:{args.port} for {args.workers} worker(s), {args.rounds} round(s)...")
        out_path = None
        for r in range(1, args.rounds + 1):
            round_file = args.filename if args.rounds == 1 else f"round_{r}_{args.filename or 'merged.pt'}"
            out_path, base_state = run_coordinator_round(
                base_state=base_state,
                host=args.bind,
                port=args.port,
                expected_workers=args.workers,
                drive_dir=args.drive_dir,
                filename=round_file,
            )
            print(f"[swarm-tune] Round {r}/{args.rounds} merged checkpoint saved to: {out_path}")
    elif args.command == "join":
        model, base_state = _load_model_and_state(args.model, device=device, for_training=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5) if args.model else torch.optim.SGD(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and args.model is not None))
        max_sec = args.max_minutes * 60.0 if args.max_minutes is not None else None
        trainer = SwarmTrainer(model, opt, top_k_ratio=args.top_k, max_runtime_seconds=max_sec)

        samples = load_text_samples(args.dataset)
        tokenizer = None
        if args.model and samples:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        step_idx = [0]

        def _step(m, o):
            o.zero_grad()
            if args.model:
                if tokenizer and samples:
                    text = samples[step_idx[0] % len(samples)]
                    batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64, padding=True).to(device)
                    x = batch["input_ids"]
                else:
                    x = torch.randint(100, 5000, (2, 64), device=device)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    loss = m(x, labels=x).loss
                scaler.scale(loss).backward()
                scaler.step(o)
                scaler.update()
            else:
                x = torch.randn(8, 64, device=device)
                loss = (m(x) ** 2).mean()
                loss.backward()
                o.step()
            step_idx[0] += 1
            return loss.item()

        def _run_and_send():
            nonlocal base_state
            for r in range(1, args.rounds + 1):
                if trainer.should_stop():
                    print(f"[swarm-tune] Stopping gracefully before timeout at round {r}")
                    break
                steps_done, losses = trainer.train_steps(_step, args.steps)
                base_state = trainer.sync_round(base_state, args.host, args.port, timeout=120)
                last_loss = f"{losses[-1]:.4f}" if losses else "n/a"
                print(f"[swarm-tune] Round {r}/{args.rounds}: {steps_done} steps on {device} (last_loss={last_loss}), synced with host")
            trainer.close()

        if args.ssh_target:
            with ssh_tunnel(args.ssh_target, local_port=args.port, remote_port=args.port):
                _run_and_send()
        else:
            _run_and_send()


if __name__ == "__main__":
    main()
