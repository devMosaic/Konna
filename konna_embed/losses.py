"""Training losses for Kanikonna (DESIGN.md §9.5).

All dense similarity terms use cosine similarity; score outputs are unnormalised
when QAT is enabled, so helper functions re-normalise before comparing.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


def l2norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1, eps=1e-12)


def cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine similarities between rows of a and b -> (N_a, N_b)."""
    return l2norm(a) @ l2norm(b).transpose(0, 1)


def _labels_for(
    bsz: int, device: torch.device, positive_indices: Optional[torch.Tensor]
) -> torch.Tensor:
    if positive_indices is None:
        return torch.arange(bsz, device=device, dtype=torch.long)
    return positive_indices.to(device=device, dtype=torch.long)


def infonce_cosine(
    query: torch.Tensor,
    doc: torch.Tensor,
    tau: float = 0.02,
    false_neg_mask: Optional[torch.Tensor] = None,
    positive_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-batch InfoNCE over cosine similarities with optional FN mask.

    ``doc`` may contain a pool of documents (positives + mined hard negatives);
    ``positive_indices[i]`` selects the positive column for query i (defaults
    to the diagonal).  ``false_neg_mask``: bool (B_q, B_d), True marks a pair
    that should be excluded from the denominator (likely a true positive).
    """
    bsz = query.shape[0]
    logits = cosine_matrix(query, doc) / float(tau)
    labels = _labels_for(bsz, logits.device, positive_indices)
    if false_neg_mask is not None:
        mask = false_neg_mask.to(device=logits.device, dtype=torch.bool).clone()
        mask[torch.arange(bsz, device=logits.device), labels] = False
        logits = logits.masked_fill(mask, -1e9)
    return F.cross_entropy(logits, labels)


def mrl_infonce_loss(
    q_slices: Dict[int, torch.Tensor],
    d_slices: Dict[int, torch.Tensor],
    tau: float = 0.02,
    false_neg_mask: Optional[torch.Tensor] = None,
    positive_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Average InfoNCE over all MRL widths present in both dicts."""
    widths = sorted(set(q_slices.keys()) & set(d_slices.keys()))
    if not widths:
        raise ValueError("no shared MRL widths between query and document slices")
    total = q_slices[widths[0]].new_zeros(())
    for k in widths:
        total = total + infonce_cosine(
            q_slices[k],
            d_slices[k],
            tau=tau,
            false_neg_mask=false_neg_mask,
            positive_indices=positive_indices,
        )
    return total / len(widths)


def qat_consistency_loss(
    quantized_slices: Dict[int, torch.Tensor],
    reference_slices: Dict[int, torch.Tensor],
) -> torch.Tensor:
    """L_QAT = sum_k mean(1 - cos(QAT(x), reference(x))) over MRL widths."""
    widths = sorted(set(quantized_slices.keys()) & set(reference_slices.keys()))
    if not widths:
        raise ValueError("no shared MRL widths for QAT loss")
    total = quantized_slices[widths[0]].new_zeros(())
    for k in widths:
        cos = F.cosine_similarity(
            quantized_slices[k], reference_slices[k], dim=-1, eps=1e-12
        )
        total = total + (1.0 - cos).mean()
    return total / len(widths)


def sparse_infonce_loss(
    sparse_q: torch.Tensor,
    sparse_d: torch.Tensor,
    tau: float = 0.02,
    false_neg_mask: Optional[torch.Tensor] = None,
    positive_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """InfoNCE over dot(sparse_q, sparse_d) with in-batch negatives."""
    bsz = sparse_q.shape[0]
    logits = (sparse_q @ sparse_d.transpose(0, 1)) / float(tau)
    labels = _labels_for(bsz, logits.device, positive_indices)
    if false_neg_mask is not None:
        mask = false_neg_mask.to(device=logits.device, dtype=torch.bool).clone()
        mask[torch.arange(bsz, device=logits.device), labels] = False
        logits = logits.masked_fill(mask, -1e9)
    return F.cross_entropy(logits, labels)


def maxsim_scores(
    query: torch.Tensor,
    doc: torch.Tensor,
    query_mask: Optional[torch.Tensor] = None,
    doc_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """ColBERT MaxSim score matrix (B_q, B_d) for token embeddings.

    ``query``/``doc``: (B, T, C), already L2-normalised per token.  The score
    is the standard MaxSim sum ``sum_t max_j cos(q_t, d_j)`` (DESIGN §7.7).
    Padded query tokens contribute 0; padded doc tokens are masked out.
    Supports ``B_q != B_d`` (e.g. query batch vs positives + hard negatives).
    """
    if query.dim() != 3 or doc.dim() != 3:
        raise ValueError("query and doc must be (B, T, C)")
    bq, tq, _ = query.shape
    bd, td, _ = doc.shape
    if query.shape[-1] != doc.shape[-1]:
        raise ValueError("query and doc token dimensions must match")
    device = query.device
    if query_mask is None:
        query_mask = torch.ones((bq, tq), dtype=torch.bool, device=device)
    else:
        query_mask = query_mask.to(device=device, dtype=torch.bool)
    if doc_mask is None:
        doc_mask = torch.ones((bd, td), dtype=torch.bool, device=device)
    else:
        doc_mask = doc_mask.to(device=device, dtype=torch.bool)

    doc_flat = doc.reshape(bd * td, doc.shape[-1])
    doc_valid = doc_mask.unsqueeze(1).expand(bd, tq, td)  # B_d,T_q,T_d
    rows = []
    for i in range(bq):
        qi = query[i]  # T_q, C
        # (B_d*T_d, T_q) -> (B_d, T_q, T_d)
        sim = torch.matmul(doc_flat, qi.transpose(0, 1))
        sim = sim.reshape(bd, td, tq).transpose(1, 2)
        sim = sim.masked_fill(~doc_valid, float("-inf"))
        best = sim.max(dim=-1).values  # B_d, T_q
        best = torch.where(torch.isfinite(best), best, torch.zeros_like(best))
        qmask_i = query_mask[i].to(query.dtype)
        rows.append((best * qmask_i.unsqueeze(0)).sum(dim=-1))
    return torch.stack(rows, dim=0)


def maxsim_infonce_loss(
    query: torch.Tensor,
    doc: torch.Tensor,
    query_mask: Optional[torch.Tensor] = None,
    doc_mask: Optional[torch.Tensor] = None,
    tau_col: float = 0.05,
    positive_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """InfoNCE over MaxSim scores; positive column defaults to the diagonal."""
    scores = maxsim_scores(query, doc, query_mask, doc_mask)
    logits = scores / float(tau_col)
    labels = _labels_for(
        query.shape[0], logits.device, positive_indices
    )
    return F.cross_entropy(logits, labels)


def self_kd_loss(
    dense_scores: torch.Tensor,
    sparse_scores: torch.Tensor,
    colbert_scores: torch.Tensor,
    fusion_weights: Tuple[float, float, float] = (0.5, 0.2, 0.3),
    temperature: Union[float, Sequence[float]] = 1.0,
) -> torch.Tensor:
    """KL(ensemble || each head) over in-batch document distributions.

    ``temperature`` may be one scalar or a 3-tuple matching the head
    temperatures (``tau``, ``tau_sparse``, ``tau_colbert``) so each head's
    softmax uses the same scale as its InfoNCE loss.
    """
    if isinstance(temperature, (tuple, list)):
        if len(temperature) != 3:
            raise ValueError("temperature sequence must have 3 entries")
        temps = [float(t) for t in temperature]
    elif isinstance(temperature, (int, float)):
        temps = [float(temperature)] * 3
    else:
        raise ValueError("temperature must be a number or a 3-entry sequence")
    if any(t <= 0 for t in temps):
        raise ValueError("temperatures must be positive")
    probs = []
    for scores, temp in zip(
        (dense_scores, sparse_scores, colbert_scores), temps
    ):
        probs.append(F.softmax(scores / temp, dim=-1))
    w0, w1, w2 = fusion_weights
    ensemble = w0 * probs[0] + w1 * probs[1] + w2 * probs[2]
    log_ens = torch.log(ensemble.clamp_min(1e-12))
    total = dense_scores.new_zeros(())
    for p in probs:
        # KL(ensemble || p) = sum ensemble * (log ensemble - log p)
        total = total + (
            ensemble * (log_ens - torch.log(p.clamp_min(1e-12)))
        ).sum(dim=-1).mean()
    return total / 3.0


def koleo_loss(embeddings: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """KoLeo spread-out regularizer (mean form for batch stability)."""
    x = l2norm(embeddings)
    bsz = x.shape[0]
    if bsz < 2:
        return x.sum() * 0.0
    dist = torch.cdist(x, x, p=2)
    eye = torch.eye(bsz, device=x.device, dtype=torch.bool)
    dist = dist.masked_fill(eye, float("inf"))
    min_dist = dist.min(dim=1).values.clamp_min(eps)
    return -torch.log(min_dist).mean()


def ce_margin_loss(
    cos_pos: torch.Tensor,
    cos_neg: torch.Tensor,
    r_pos: Optional[torch.Tensor] = None,
    r_neg: Optional[torch.Tensor] = None,
    margin: float = 0.1,
) -> torch.Tensor:
    """Cross-encoder preference margin (§8.3, §9.5).

    L_CE = max(0, (r⁻ - r⁺) + m - (cos(q,d⁻) - cos(q,d⁺)))
    If reranker logits are not supplied, defaults r⁺=1, r⁻=0 are used.
    """
    if r_pos is None:
        r_pos = torch.ones_like(cos_pos)
    if r_neg is None:
        r_neg = torch.zeros_like(cos_neg)
    loss = F.relu((r_neg - r_pos) + float(margin) - (cos_neg - cos_pos))
    return loss.mean()


def build_false_negative_mask(
    score_matrix: torch.Tensor,
    threshold: float = 0.95,
    extra_margin: float = 0.0,
    positive_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """NV-Retriever style FN mask from a (B_q, B_d) similarity matrix.

    Marks entries with score > ``threshold * positive_score_i + extra_margin``
    as likely false negatives (True = masked out).  Positive positions are
    always kept.  When ``positive_indices`` is None the diagonal is used
    (square batch).
    """
    score_matrix = score_matrix.detach()
    bq, bd = score_matrix.shape
    device = score_matrix.device
    if positive_indices is None:
        positive_indices = torch.arange(bq, device=device, dtype=torch.long)
    else:
        positive_indices = positive_indices.to(device=device, dtype=torch.long)
    rows = torch.arange(bq, device=device, dtype=torch.long)
    positives = score_matrix[rows, positive_indices]
    cutoff = float(threshold) * positives.unsqueeze(1) + float(extra_margin)
    mask = score_matrix > cutoff
    mask[rows, positive_indices] = False
    return mask


def composite_loss(
    q_slices: Dict[int, torch.Tensor],
    d_slices: Dict[int, torch.Tensor],
    *,
    q_qat: Optional[Dict[int, torch.Tensor]] = None,
    d_qat: Optional[Dict[int, torch.Tensor]] = None,
    q_ref: Optional[Dict[int, torch.Tensor]] = None,
    d_ref: Optional[Dict[int, torch.Tensor]] = None,
    use_koleo: bool = True,
    koleo_embeddings: Optional[torch.Tensor] = None,
    sparse_q: Optional[torch.Tensor] = None,
    sparse_d: Optional[torch.Tensor] = None,
    colbert_q: Optional[torch.Tensor] = None,
    colbert_d: Optional[torch.Tensor] = None,
    query_mask: Optional[torch.Tensor] = None,
    doc_mask: Optional[torch.Tensor] = None,
    false_neg_mask: Optional[torch.Tensor] = None,
    positive_indices: Optional[torch.Tensor] = None,
    cos_pos: Optional[torch.Tensor] = None,
    cos_neg: Optional[torch.Tensor] = None,
    r_pos: Optional[torch.Tensor] = None,
    r_neg: Optional[torch.Tensor] = None,
    tau: float = 0.02,
    tau_sparse: float = 0.02,
    tau_col: float = 0.05,
    ce_margin: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """Assemble the §9.5 training objective and return named components."""
    terms: Dict[str, torch.Tensor] = {}
    terms["mrl"] = mrl_infonce_loss(
        q_slices,
        d_slices,
        tau=tau,
        false_neg_mask=false_neg_mask,
        positive_indices=positive_indices,
    )
    total = terms["mrl"]

    if q_qat is not None and d_qat is not None:
        ref_q = q_ref if q_ref is not None else q_slices
        ref_d = d_ref if d_ref is not None else d_slices
        terms["qat"] = qat_consistency_loss(q_qat, ref_q) + qat_consistency_loss(
            d_qat, ref_d
        )
        total = total + 1.0 * terms["qat"]

    if sparse_q is not None and sparse_d is not None:
        terms["sparse"] = sparse_infonce_loss(
            sparse_q,
            sparse_d,
            tau=tau_sparse,
            false_neg_mask=false_neg_mask,
            positive_indices=positive_indices,
        )
        total = total + 0.5 * terms["sparse"]

    if colbert_q is not None and colbert_d is not None:
        terms["colbert"] = maxsim_infonce_loss(
            colbert_q,
            colbert_d,
            query_mask=query_mask,
            doc_mask=doc_mask,
            tau_col=tau_col,
            positive_indices=positive_indices,
        )
        total = total + 0.5 * terms["colbert"]

    if (
        sparse_q is not None
        and sparse_d is not None
        and colbert_q is not None
        and colbert_d is not None
    ):
        shared_widths = sorted(set(q_slices.keys()) & set(d_slices.keys()))
        full_width = shared_widths[-1] if shared_widths else max(q_slices.keys())
        dense_scores = cosine_matrix(
            q_slices[full_width], d_slices[full_width]
        )
        sparse_scores = sparse_q @ sparse_d.transpose(0, 1)
        colbert_scores = maxsim_scores(
            colbert_q, colbert_d, query_mask, doc_mask
        )
        terms["self_kd"] = self_kd_loss(
            dense_scores,
            sparse_scores,
            colbert_scores,
            temperature=(tau, tau_sparse, tau_col),
        )
        total = total + 0.5 * terms["self_kd"]

    if use_koleo:
        if koleo_embeddings is None:
            koleo_width = max(set(q_slices.keys()) & set(d_slices.keys()))
            koleo_embeddings = q_slices[koleo_width]
        terms["koleo"] = koleo_loss(koleo_embeddings)
        total = total + 0.1 * terms["koleo"]

    if cos_pos is not None and cos_neg is not None:
        terms["ce"] = ce_margin_loss(
            cos_pos, cos_neg, r_pos=r_pos, r_neg=r_neg, margin=ce_margin
        )
        total = total + 1.0 * terms["ce"]

    terms["total"] = total
    return terms
