"""Straight-through output quantizers (DESIGN.md §7.8).

The forward pass yields the hard-quantized value; gradients flow through the
soft ``tanh`` branch via the straight-through estimator (STE).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from .config import FP16_SCALE_FLOOR


def quantize_int8_ste(z: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """q = clamp(round(tanh(z / alpha) * 127), -127, 127) with STE."""
    a = alpha.clamp_min(1e-6)
    soft = torch.tanh(z / a) * 127.0
    hard = torch.clamp(torch.round(soft.detach()), -127.0, 127.0)
    return hard + soft - soft.detach()


def quantize_binary_ste(z: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Binary sign(tanh(z / alpha)) in {-1, +1} with STE.

    The forward value is *exactly* ±1 (the straight-through term ``soft -
    soft.detach()`` cancels numerically), while gradients still flow through
    the soft ``tanh`` branch.  Materialising the hard value with ``where``
    avoids FP rounding drift (e.g. 0.99999994) that would otherwise leak into
    downstream pack/round-trip checks.
    """
    a = alpha.clamp_min(1e-6)
    soft = torch.tanh(z / a)
    hard = torch.where(
        soft.detach() >= 0, torch.ones_like(soft), -torch.ones_like(soft)
    )
    return hard + (soft - soft.detach())


def pack_binary(binary: torch.Tensor) -> torch.Tensor:
    """Pack a tensor of {-1, +1} values along the last dim into uint8 bytes.

    ``binary`` may have any leading shape; the last dimension is packed MSB
    first with zero-padding to a multiple of 8 bits (DESIGN.md §7.8/§11.8).
    """
    bits = (binary > 0).to(torch.uint8)
    *lead, dim = bits.shape
    pad = (-dim) % 8
    if pad:
        pad_shape = (*lead, pad)
        bits = torch.cat([bits, torch.zeros(pad_shape, dtype=bits.dtype, device=bits.device)], dim=-1)
    bits = bits.reshape(*lead, -1, 8)
    weights = (1 << torch.arange(7, -1, -1, device=bits.device)).to(torch.int32)
    packed = (bits.to(torch.int32) * weights).sum(dim=-1).to(torch.uint8)
    return packed


def unpack_binary(packed: torch.Tensor, dim: int) -> torch.Tensor:
    """Inverse of :func:`pack_binary` for a requested bit length ``dim``."""
    *lead, nbytes = packed.shape
    shifts = torch.arange(7, -1, -1, device=packed.device).to(torch.int32)
    bits = ((packed.to(torch.int32).unsqueeze(-1) >> shifts) & 1).reshape(*lead, nbytes * 8)
    bits = bits[..., :dim]
    return bits * 2 - 1


def int8_round_trip(values: torch.Tensor) -> torch.Tensor:
    """Simulate storage as signed int8 (clamp/round) for parity tests."""
    return torch.clamp(torch.round(values), -127.0, 127.0)


# --------------------------------------------------------------- weight QAT
# All weight scales are rounded through float16 before use.  Export stores
# float16 scales, so training-time fake quant and the exported/dequantized
# weights are bit-identical (DESIGN.md §9.7 parity requirement).
def _fp16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(x.dtype)


def _fp16_scale(x: torch.Tensor) -> torch.Tensor:
    """Round a scale to float16 and keep it strictly positive."""
    return _fp16_round(x).clamp_min(FP16_SCALE_FLOOR)


def _ste_quantize_scaled(
    scaled: torch.Tensor, qmin: int, qmax: int
) -> torch.Tensor:
    hard = torch.clamp(torch.round(scaled.detach()), qmin, qmax)
    return hard + scaled - scaled.detach()


def quantize_weight_int8_ste(weight: torch.Tensor) -> torch.Tensor:
    """Per-output-row symmetric INT8 weight QAT with STE.

    Weight shape ``(rows, cols)``; each row gets one float16-rounded scale.
    """
    w = weight.float()
    if w.ndim < 2:
        return quantize_vector_int8_ste(weight)
    rows = w.shape[0]
    flat = w.reshape(rows, -1)
    scale = _fp16_scale(
        (flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0).detach()
    )
    q = _ste_quantize_scaled(flat / scale, -127, 127)
    return (q * scale).reshape_as(w).to(weight.dtype)


def quantize_vector_int8_ste(weight: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 QAT for small vectors (sparse weights)."""
    w = weight.float().reshape(-1)
    scale = _fp16_scale(
        (w.abs().amax().clamp_min(1e-8) / 127.0).detach()
    )
    q = _ste_quantize_scaled(w / scale, -127, 127)
    return (q * scale).reshape_as(weight).to(weight.dtype)


def quantize_weight_int4_group128_ste(
    weight: torch.Tensor, group_size: int = 128
) -> torch.Tensor:
    """Group-wise symmetric INT4 ([-7, 7]) weight QAT with STE.

    Groups run along the flattened feature dimension of each output row.
    Scales are float16-rounded to match the exported blob.
    """
    w = weight.float()
    if w.ndim < 2:
        return quantize_vector_int8_ste(weight)
    rows = w.shape[0]
    flat = w.reshape(rows, -1)
    cols = flat.shape[1]
    groups = (cols + group_size - 1) // group_size
    padded_cols = groups * group_size
    if padded_cols != cols:
        flat = torch.cat(
            [flat, flat.new_zeros((rows, padded_cols - cols))], dim=1
        )
    grouped = flat.reshape(rows, groups, group_size)
    scale = _fp16_scale(
        (grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0).detach()
    )
    q = _ste_quantize_scaled(grouped / scale, -7, 7)
    deq = (q * scale).reshape(rows, padded_cols)[:, :cols]
    return deq.reshape_as(w).to(weight.dtype)


def quantize_weight_ste(weight: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in ("none", "", None):
        return weight
    if mode == "int8":
        return quantize_weight_int8_ste(weight)
    if mode == "int4_group128":
        return quantize_weight_int4_group128_ste(weight)
    raise ValueError(f"unknown weight QAT mode '{mode}'")
