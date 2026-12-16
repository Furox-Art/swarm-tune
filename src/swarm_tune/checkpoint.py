from pathlib import Path
import time
import torch
from swarm_tune.merge import merge_state_dicts


def save_merged_to_drive(
    state_dicts: list[dict[str, torch.Tensor]],
    drive_dir: str = "/content/drive/MyDrive/swarm-tune",
    filename: str | None = None,
) -> Path:
    """Merge state_dicts and save directly to Google Drive."""
    merged = merge_state_dicts(state_dicts)
    out_dir = Path(drive_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if filename is None:
        filename = f"merged_{int(time.time())}.pt"
    out_path = out_dir / filename
    torch.save(merged, out_path)
    return out_path


def load_checkpoint(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a saved merged state_dict from disk/Drive."""
    return torch.load(Path(path), map_location="cpu", weights_only=True)
