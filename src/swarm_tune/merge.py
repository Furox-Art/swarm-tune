import torch


def merge_state_dicts(state_dicts: list[dict[str, torch.Tensor]], weights: list[float] | None = None) -> dict[str, torch.Tensor]:
    """Weighted average of multiple model state_dicts."""
    if not state_dicts:
        raise ValueError("state_dicts must not be empty")
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)
    total_w = sum(weights)
    norm_weights = [w / total_w for w in weights]

    merged: dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        acc = torch.zeros_like(state_dicts[0][key], dtype=torch.float32)
        for sd, w in zip(state_dicts, norm_weights):
            acc += sd[key].to(torch.float32) * w
        merged[key] = acc.to(state_dicts[0][key].dtype)
    return merged
