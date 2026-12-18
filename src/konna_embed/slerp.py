"""SLERP checkpoint merging (DESIGN.md §9.6)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch


def slerp_tensor(a: torch.Tensor, b: torch.Tensor, t: float = 0.5) -> torch.Tensor:
    """Spherical linear interpolation between two tensors of the same shape."""
    t = float(t)
    if not torch.is_floating_point(a):
        return a.clone() if t < 0.5 else b.clone()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch in SLERP: {tuple(a.shape)} vs {tuple(b.shape)}")
    a_f = a.detach().to(torch.float32)
    b_f = b.detach().to(torch.float32)
    flat_a = a_f.reshape(-1)
    flat_b = b_f.reshape(-1)
    na = torch.linalg.norm(flat_a)
    nb = torch.linalg.norm(flat_b)
    if float(na) < 1e-12 or float(nb) < 1e-12:
        out = (1.0 - t) * a_f + t * b_f
        return out.to(dtype=a.dtype)
    cos_omega = torch.dot(flat_a, flat_b) / (na * nb)
    cos_omega = torch.clamp(cos_omega, -1.0, 1.0)
    omega = torch.acos(cos_omega)
    sin_omega = torch.sin(omega)
    if float(sin_omega.abs()) < 1e-6:
        out = (1.0 - t) * a_f + t * b_f
    else:
        s0 = torch.sin((1.0 - t) * omega) / sin_omega
        s1 = torch.sin(t * omega) / sin_omega
        out = s0 * a_f + s1 * b_f
    return out.reshape_as(a).to(dtype=a.dtype)


def merge_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Pairwise/iterative SLERP merge of multiple model state dicts.

    With two dicts this is exactly ``SLERP(sd0, sd1, t)`` where ``t`` is the
    normalized weight of the second.  For 3+ dicts, entries are merged
    cumulatively using running normalized weights.
    """
    if not state_dicts:
        raise ValueError("at least one state dict is required")
    if len(state_dicts) == 1:
        return {k: v.clone() for k, v in state_dicts[0].items()}
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)
    if len(weights) != len(state_dicts):
        raise ValueError("weights must match state_dicts length")
    import math

    raw_weights = [float(w) for w in weights]
    if any(not math.isfinite(w) or w < 0 for w in raw_weights):
        raise ValueError("weights must be finite and non-negative")
    total_w = float(sum(raw_weights))
    if total_w <= 0:
        raise ValueError("weights must have positive sum")
    norm_w = [w / total_w for w in raw_weights]

    merged = {k: v.clone() for k, v in state_dicts[0].items()}
    acc_w = norm_w[0]
    for idx in range(1, len(state_dicts)):
        w = norm_w[idx]
        if w <= 0:
            continue
        t = w / (acc_w + w)
        new_merged: Dict[str, torch.Tensor] = {}
        for key, tensor in merged.items():
            other = state_dicts[idx].get(key)
            if other is None or other.shape != tensor.shape:
                new_merged[key] = tensor
            else:
                new_merged[key] = slerp_tensor(tensor, other, t=t)
        merged = new_merged
        acc_w += w
    return merged


def merge_checkpoints(
    checkpoint_paths: Sequence[Union[str, Path]],
    out_path: Union[str, Path],
    *,
    weights: Optional[Sequence[float]] = None,
    merge_align_map: bool = True,
) -> Dict[str, Any]:
    """Load model checkpoints, SLERP-merge weights and save a merged checkpoint."""
    if not checkpoint_paths:
        raise ValueError("no checkpoints supplied")
    payloads: List[Dict[str, Any]] = [
        torch.load(p, map_location="cpu", weights_only=False)
        for p in checkpoint_paths
    ]
    base_cfg = payloads[0].get("konna_config")
    for idx, payload in enumerate(payloads[1:], start=1):
        if payload.get("konna_config") != base_cfg:
            raise ValueError(
                f"checkpoint {checkpoint_paths[idx]} has a different konna_config"
            )
    base_keys = set(payloads[0]["model"].keys())
    for idx, payload in enumerate(payloads[1:], start=1):
        keys = set(payload["model"].keys())
        if keys != base_keys:
            raise ValueError(
                f"checkpoint {checkpoint_paths[idx]} has mismatched model keys"
            )
    merged_model = merge_state_dicts([p["model"] for p in payloads], weights=weights)
    out: Dict[str, Any] = {
        "model": merged_model,
        "konna_config": payloads[0].get("konna_config"),
        "step": max(int(p.get("step", 0)) for p in payloads),
        "epoch": max(int(p.get("epoch", 0)) for p in payloads),
        "next_batch": 0,
        "merged_from": [str(p) for p in checkpoint_paths],
    }
    if merge_align_map and all("align_map" in p for p in payloads):
        out["align_map"] = merge_state_dicts(
            [p["align_map"] for p in payloads], weights=weights
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    return out
