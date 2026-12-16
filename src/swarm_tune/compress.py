import torch


def compress_delta(delta: torch.Tensor, top_k_ratio: float = 0.1) -> dict:
    """Select Top-K largest magnitude elements and quantize them to int8."""
    flat = delta.detach().flatten()
    k = max(1, int(flat.numel() * top_k_ratio))
    values, indices = torch.topk(flat.abs(), k)
    signed_vals = flat[indices]

    max_val = signed_vals.abs().max().clamp(min=1e-8)
    scale = (max_val / 127.0).item()
    quantized = torch.round(signed_vals / scale).clamp(-127, 127).to(torch.int8)

    return {
        "indices": indices.to(torch.int32),
        "values": quantized,
        "scale": scale,
        "shape": tuple(delta.shape),
    }


def decompress_delta(payload: dict, device: str = "cpu") -> torch.Tensor:
    """Reconstruct sparse quantized delta tensor."""
    numel = 1
    for dim in payload["shape"]:
        numel *= dim
    out = torch.zeros(numel, dtype=torch.float32, device=device)
    vals = payload["values"].to(device=device, dtype=torch.float32) * payload["scale"]
    out[payload["indices"].to(device=device, dtype=torch.long)] = vals
    return out.view(payload["shape"])
