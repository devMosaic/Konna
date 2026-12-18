"""Geometric distillation utilities (DESIGN.md §8.2, §8.3).

The alignment map A: R^d_student -> R^d_teacher is training-only and is
discarded at export time.  Teachers are frozen and offline-scored; this module
only consumes cached teacher vectors.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import infonce_cosine, l2norm


class AlignmentMap(nn.Module):
    """LayerNorm + linear map from student space to teacher space."""

    def __init__(self, student_dim: int, teacher_dim: int = 4096):
        super().__init__()
        self.norm = nn.LayerNorm(student_dim)
        self.proj = nn.Linear(student_dim, teacher_dim)

    def forward(self, student_pooled: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(student_pooled))


def angular_alignment_loss(
    aligned: torch.Tensor, teacher: torch.Tensor
) -> torch.Tensor:
    """L_align = mean(1 - cos(A(p), t)) over query and document vectors."""
    cos = F.cosine_similarity(aligned, teacher, dim=-1, eps=1e-12)
    return (1.0 - cos).mean()


def relational_alignment_loss(
    aligned: torch.Tensor, teacher: torch.Tensor
) -> torch.Tensor:
    """L_rel = mean over off-diagonal pairs of (cos_s - cos_t)^2."""
    bsz = aligned.shape[0]
    if bsz < 2:
        return aligned.sum() * 0.0
    a = l2norm(aligned)
    t = l2norm(teacher)
    sim_s = a @ a.transpose(0, 1)
    sim_t = t @ t.transpose(0, 1)
    off_diag = ~torch.eye(bsz, device=aligned.device, dtype=torch.bool)
    diff = (sim_s - sim_t)[off_diag]
    return (diff * diff).mean()


def teacher_space_infonce_loss(
    aligned_q: torch.Tensor,
    teacher_d: torch.Tensor,
    tau: float = 0.02,
) -> torch.Tensor:
    """L_tea = InfoNCE between aligned student queries and teacher docs."""
    return infonce_cosine(aligned_q, teacher_d, tau=tau)


def geometric_distillation_loss(
    align: AlignmentMap,
    student_q: torch.Tensor,
    student_d: torch.Tensor,
    teacher_q: torch.Tensor,
    teacher_d: torch.Tensor,
    tau: float = 0.02,
    lambda_align: float = 1.0,
    lambda_rel: float = 0.5,
    lambda_tea: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute the three geometric distillation terms and weighted total."""
    aligned_q = align(student_q)
    aligned_d = align(student_d)

    align_loss = angular_alignment_loss(
        aligned_q, teacher_q
    ) + angular_alignment_loss(aligned_d, teacher_d)
    rel_loss = 0.5 * (
        relational_alignment_loss(aligned_q, teacher_q)
        + relational_alignment_loss(aligned_d, teacher_d)
    )
    tea_loss = teacher_space_infonce_loss(aligned_q, teacher_d, tau=tau)
    total = (
        float(lambda_align) * align_loss
        + float(lambda_rel) * rel_loss
        + float(lambda_tea) * tea_loss
    )
    return {
        "total": total,
        "align": align_loss,
        "rel": rel_loss,
        "tea": tea_loss,
        "aligned_q": aligned_q,
        "aligned_d": aligned_d,
    }
