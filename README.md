# swarm-tune

Distributed multi-node model training over SSH tunnels with Top-K compression and automatic Google Drive checkpoint merging.

## Features
- **Independent Local Training + Merge:** Each node trains independently and merges weights periodically or at completion.
- **Top-K + INT8 Compression:** Sends only the most important weight deltas quantized to `int8` to minimize network bottlenecks.
- **SSH Tunnel Support:** Designed for low-bandwidth multi-VM / Colab setups.
- **Direct Google Drive Save:** Merges and saves checkpoints directly to `/content/drive/MyDrive/swarm-tune`.

## Install
```bash
pip install -e .
```

## License
MIT
