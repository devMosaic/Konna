"""Evaluation metrics and model evaluation helpers (DESIGN.md §12)."""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F


# ----------------------------------------------------------- pure-Python metrics
def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    total = 0.0
    for rank, rel in enumerate(relevances[:k]):
        if rel:
            total += float(rel) / math.log2(rank + 2.0)
    return total


def ndcg_at_k(relevant_ids: Set[int], ranked_ids: Sequence[int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    gains = [1 if doc_id in relevant_ids else 0 for doc_id in ranked_ids[:k]]
    ideal = [1] * min(len(relevant_ids), k)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0


def mrr_at_k(relevant_ids: Set[int], ranked_ids: Sequence[int], k: int) -> float:
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(relevant_ids: Set[int], ranked_ids: Sequence[int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(relevant_ids: Set[int], ranked_ids: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return hits / float(k)


def _rankdata(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for idx in range(i, j + 1):
            ranks[order[idx]] = avg_rank
        i = j + 1
    return ranks


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    return pearson_correlation(_rankdata(xs), _rankdata(ys))


# --------------------------------------------------------------- vector utils
def l2_normalize_rows(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=eps)


@torch.no_grad()
def evaluate_ranking(
    query_vecs: torch.Tensor,
    doc_vecs: torch.Tensor,
    qrels: Sequence[Set[int]],
    *,
    topk: Sequence[int] = (10,),
    precomputed_scores: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute retrieval metrics from query/doc embeddings and per-query qrels."""
    if precomputed_scores is None:
        q = l2_normalize_rows(query_vecs)
        d = l2_normalize_rows(doc_vecs)
        scores = q @ d.transpose(0, 1)
    else:
        scores = precomputed_scores
    if not topk or any(int(k) <= 0 for k in topk):
        raise ValueError("topk must be a non-empty sequence of positive ints")
    topk = tuple(int(k) for k in topk)
    scores = scores.detach().cpu()
    if scores.dim() != 2:
        raise ValueError("precomputed/query-doc scores must be a 2-D matrix")
    if len(qrels) != scores.shape[0]:
        raise ValueError(
            f"qrels length {len(qrels)} != number of queries {scores.shape[0]}"
        )
    max_k = max(topk)
    metrics: Dict[str, float] = {}
    for k in topk:
        metrics[f"nDCG@{k}"] = 0.0
        metrics[f"MRR@{k}"] = 0.0
        metrics[f"Recall@{k}"] = 0.0
        metrics[f"Precision@{k}"] = 0.0
    n_queries = scores.shape[0]
    for i in range(n_queries):
        relevant = qrels[i] if i < len(qrels) else set()
        ranked = torch.argsort(scores[i], descending=True).tolist()[:max_k]
        for k in topk:
            metrics[f"nDCG@{k}"] += ndcg_at_k(relevant, ranked, k)
            metrics[f"MRR@{k}"] += mrr_at_k(relevant, ranked, k)
            metrics[f"Recall@{k}"] += recall_at_k(relevant, ranked, k)
            metrics[f"Precision@{k}"] += precision_at_k(relevant, ranked, k)
    if n_queries > 0:
        for key in metrics:
            metrics[key] /= n_queries
    return metrics


@torch.no_grad()
def encode_dense(
    model,
    tokenizer,
    texts: Sequence[str],
    *,
    task: str,
    batch_size: int = 32,
    max_length: Optional[int] = None,
    qat_mode: str = "none",
    dim: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Encode texts into a (N, dim) float32 CPU tensor of dense slices."""
    from .trainer import resolve_device

    device = resolve_device("auto") if device is None else device
    model.eval()
    model.to(device)
    dim = model.config.mrl_dims[0] if dim is None else int(dim)
    if dim not in model.config.mrl_dims:
        raise ValueError(
            f"dim={dim} is not an MRL width; available: {model.config.mrl_dims}"
        )
    max_length = (
        model.config.max_seq_len if max_length is None else int(max_length)
    )
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    outputs: List[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        if not batch:
            continue
        out = model.embed_texts(
            tokenizer,
            batch,
            task=task,
            device=device,
            qat_mode=qat_mode,
            max_length=max_length,
        )
        outputs.append(out.dense[dim].detach().float().cpu())
    if not outputs:
        return torch.zeros((0, dim))
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def evaluate_model_retrieval(
    model,
    tokenizer,
    queries: Sequence[str],
    corpus: Sequence[str],
    qrels: Sequence[Set[int]],
    *,
    topk: Sequence[int] = (10,),
    batch_size: int = 32,
    dim: Optional[int] = None,
    qat_modes: Sequence[str] = ("none",),
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate retrieval for each QAT output mode (none / int8 / binary)."""
    results: Dict[str, Dict[str, float]] = {}
    for mode in qat_modes:
        q_vecs = encode_dense(
            model,
            tokenizer,
            queries,
            task="query",
            batch_size=batch_size,
            qat_mode=mode,
            dim=dim,
            device=device,
        )
        d_vecs = encode_dense(
            model,
            tokenizer,
            corpus,
            task="document",
            batch_size=batch_size,
            qat_mode=mode,
            dim=dim,
            device=device,
        )
        results[mode] = evaluate_ranking(q_vecs, d_vecs, qrels, topk=topk)
    return results


@torch.no_grad()
def evaluate_model_sts(
    model,
    tokenizer,
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    gold_scores: Sequence[float],
    *,
    batch_size: int = 32,
    dim: Optional[int] = None,
    qat_mode: str = "none",
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    if not (len(texts_a) == len(texts_b) == len(gold_scores)):
        raise ValueError(
            "texts_a, texts_b and gold_scores must have equal length "
            f"(got {len(texts_a)}, {len(texts_b)}, {len(gold_scores)})"
        )
    if not texts_a:
        raise ValueError("evaluate_model_sts requires at least one pair")
    a = encode_dense(
        model,
        tokenizer,
        texts_a,
        task="sts",
        batch_size=batch_size,
        qat_mode=qat_mode,
        dim=dim,
        device=device,
    )
    b = encode_dense(
        model,
        tokenizer,
        texts_b,
        task="sts",
        batch_size=batch_size,
        qat_mode=qat_mode,
        dim=dim,
        device=device,
    )
    a = l2_normalize_rows(a)
    b = l2_normalize_rows(b)
    pred = (a * b).sum(dim=-1).tolist()
    return {
        "spearman": spearman_correlation(pred, list(gold_scores)),
        "pearson": pearson_correlation(pred, list(gold_scores)),
        "count": float(len(gold_scores)),
    }
