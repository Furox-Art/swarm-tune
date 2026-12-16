# swarm-tune

Distributed multi-node model training over SSH tunnels with Top-K compression and automatic Google Drive checkpoint merging.

## Features
- **Independent Local Training + Merge:** Each node trains independently and merges weights periodically or at completion.
- **Top-K + INT8 Compression:** Sends only the most important weight deltas quantized to `int8` to minimize network bottlenecks.
- **SSH Tunnel Support:** Built-in SSH port-forwarding (`--ssh-target`) for low-bandwidth multi-VM / Colab setups.
- **Graceful Timeout Stop:** Automatically stops training before VM/Colab timeout (`--max-minutes`).
- **Direct Google Drive Save:** Merges and saves checkpoints directly to `/content/drive/MyDrive/swarm-tune`.

## Install
```bash
pip install -e .
```

## Quick Start
```bash
# Coordinator node (merges and saves to Drive):
swarm-tune host --model Qwen/Qwen2.5-0.5B-Instruct --workers 2 --drive-dir /content/drive/MyDrive/swarm-tune

# Worker node (trains on GPU and sends Top-K deltas over SSH tunnel):
swarm-tune join --model Qwen/Qwen2.5-0.5B-Instruct --ssh-target user@host --top-k 0.1 --steps 20 --max-minutes 50
```

## License
MIT
