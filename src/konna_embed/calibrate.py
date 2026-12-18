"""QAT calibration utilities (DESIGN.md §9.7)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .qat import quantize_binary_ste, quantize_int8_ste


@torch.no_grad()
def collect_normalized_dense(
    model,
    tokenizer,
    texts: Sequence[str],
    *,
    task: str = "query",
    batch_size: int = 16,
    max_length: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Dict[int, torch.Tensor]:
    """Collect float MRL slices at every width for a calibration corpus."""
    from .trainer import resolve_device

    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    max_length = (
        model.config.max_seq_len if max_length is None else int(max_length)
    )
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    max_length = min(max_length, model.config.max_seq_len)
    device = resolve_device("auto") if device is None else device
    model.eval()
    model.to(device)
    chunks: Dict[int, List[torch.Tensor]] = {k: [] for k in model.config.mrl_dims}
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        if not batch:
            continue
        out = model.embed_texts(
            tokenizer,
            batch,
            task=task,
            device=device,
            qat_mode="none",
            max_length=max_length,
        )
        for k in model.config.mrl_dims:
            chunks[k].append(out.dense_float[k].detach().float().cpu())
    return {
        k: (torch.cat(v, dim=0) if v else torch.zeros((0, k)))
        for k, v in chunks.items()
    }


@torch.no_grad()
def calibrate_alpha_int8(
    slices: Dict[int, torch.Tensor],
    d_model: int,
    *,
    grid_size: int = 24,
) -> torch.Tensor:
    """Choose per-dimension alpha minimising INT8 tanh-quantisation MSE.

    For each dimension j we search alpha_j over a log grid around the mean
    absolute activation and minimise ``mean((round(tanh(z/alpha)*127)/127 *
    alpha - z)^2)`` over the calibration samples (all MRL widths that include
    dimension j contribute).
    """
    if int(d_model) <= 0:
        raise ValueError("d_model must be positive")
    if int(grid_size) <= 0:
        raise ValueError("grid_size must be positive")
    if not slices:
        return torch.ones(d_model)
    # Gather per-dimension samples (slices[k][:, j] for k > j)
    dims_samples: List[List[torch.Tensor]] = [[] for _ in range(d_model)]
    for k, z in slices.items():
        if z.numel() == 0:
            continue
        z = z.float()
        for j in range(min(k, d_model)):
            dims_samples[j].append(z[:, j])
    alpha = torch.ones(d_model)
    for j in range(d_model):
        if not dims_samples[j]:
            continue
        values = torch.cat(dims_samples[j], dim=0)
        mean_abs = float(values.abs().mean())
        max_abs = float(values.abs().max())
        if max_abs < 1e-8:
            alpha[j] = 1.0
            continue
        base = max(mean_abs, 1e-6)
        candidates = torch.exp(
            torch.linspace(
                torch.log(torch.tensor(base * 0.15)).item(),
                torch.log(torch.tensor(max_abs * 2.0)).item(),
                grid_size,
            )
        )
        best_alpha = base
        best_mse = float("inf")
        for cand in candidates:
            c = float(cand)
            q = torch.round(torch.tanh(values / c) * 127.0) / 127.0
            deq = q * c
            mse = float(((deq - values) ** 2).mean())
            if mse < best_mse:
                best_mse = mse
                best_alpha = c
        alpha[j] = best_alpha
    return alpha


@torch.no_grad()
def calibrate_model_alpha(
    model,
    tokenizer,
    texts: Sequence[str],
    *,
    task: str = "query",
    batch_size: int = 16,
    max_length: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Run INT8 calibration on ``texts`` and update ``model.dense_head.alpha``."""
    if not texts:
        raise ValueError("calibration texts must be non-empty")
    slices = collect_normalized_dense(
        model,
        tokenizer,
        texts,
        task=task,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    alpha = calibrate_alpha_int8(slices, model.config.d_model)
    device_alpha = alpha.to(
        device=model.dense_head.alpha.device, dtype=model.dense_head.alpha.dtype
    )
    model.dense_head.alpha.data.copy_(device_alpha)
    return alpha


@torch.no_grad()
def evaluate_quantization_retention(
    model,
    tokenizer,
    texts: Sequence[str],
    *,
    task: str = "query",
    batch_size: int = 16,
    max_length: Optional[int] = None,
    device: Optional[torch.device] = None,
    dim: Optional[int] = None,
) -> Dict[str, float]:
    """Mean cosine similarity between FP dense vectors and INT8/binary outputs."""
    dim = model.config.mrl_dims[0] if dim is None else int(dim)
    if dim not in model.config.mrl_dims:
        raise ValueError(
            f"dim={dim} is not an MRL width; available: {model.config.mrl_dims}"
        )
    collected = collect_normalized_dense(
        model,
        tokenizer,
        texts,
        task=task,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    ref = collected[dim]
    if ref.numel() == 0:
        return {"int8_cosine": 0.0, "binary_cosine": 0.0}
    alpha = model.dense_head.alpha.detach().float().cpu()[:dim]
    z = ref.float()
    q8 = torch.clamp(
        torch.round(torch.tanh(z / alpha.clamp_min(1e-6)) * 127.0),
        -127.0,
        127.0,
    )
    q8 = F.normalize(q8, p=2, dim=-1, eps=1e-12)
    qb = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
    qb = F.normalize(qb, p=2, dim=-1, eps=1e-12)
    z_norm = F.normalize(z, p=2, dim=-1, eps=1e-12)
    return {
        "int8_cosine": float((q8 * z_norm).sum(dim=-1).mean()),
        "binary_cosine": float((qb * z_norm).sum(dim=-1).mean()),
    }
