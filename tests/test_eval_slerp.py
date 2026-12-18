from __future__ import annotations

import torch

from konna_embed.evaluate import (
    dcg_at_k,
    evaluate_ranking,
    mrr_at_k,
    ndcg_at_k,
    pearson_correlation,
    precision_at_k,
    recall_at_k,
    spearman_correlation,
)
from konna_embed.slerp import merge_state_dicts, slerp_tensor


def test_ranking_metrics_and_evaluate_ranking():
    assert abs(ndcg_at_k({0}, [0, 1], 2) - 1.0) < 1e-6
    assert ndcg_at_k({1}, [0, 1], 2) < 1.0
    assert abs(dcg_at_k([1, 0], 2) - 1.0) < 1e-6
    assert mrr_at_k({2}, [0, 2, 1], 3) == 0.5
    assert recall_at_k({1, 2}, [0, 1], 2) == 0.5
    assert precision_at_k({1}, [1, 2], 2) == 0.5
    assert precision_at_k({1}, [1], 0) == 0.0

    # Query 0 matches doc 0, query 1 matches doc 2.
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d = torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    metrics = evaluate_ranking(q, d, [{0}, {2}], topk=(1, 2))
    assert metrics["nDCG@1"] == 1.0
    assert metrics["MRR@1"] == 1.0
    assert metrics["Recall@2"] == 1.0
    assert metrics["Precision@1"] == 1.0


def test_correlations():
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [2.0, 4.0, 6.0, 8.0]
    assert abs(pearson_correlation(xs, ys) - 1.0) < 1e-6
    # Monotone (but non-linear) transform must give Spearman 1.0.
    assert abs(spearman_correlation(xs, [10.0, 20.0, 30.0, 40.0]) - 1.0) < 1e-6
    assert abs(spearman_correlation(xs, [1.0, 4.0, 9.0, 16.0]) - 1.0) < 1e-6
    # Tied ranks are averaged; [1, 2, 3, 4] vs ranks [1, 3, 2, 4].
    assert abs(spearman_correlation(xs, [10.0, 20.0, 15.0, 40.0]) - 0.8) < 1e-6
    assert abs(spearman_correlation([1.0, 1.0, 2.0], [1.0, 1.0, 3.0]) - 1.0) < 1e-6
    assert pearson_correlation([1.0], [1.0]) == 0.0
    assert pearson_correlation([1.0, 1.0], [1.0, 2.0]) == 0.0


def test_slerp_and_state_dict_merge():
    torch.manual_seed(0)
    a = torch.randn(4, 8)
    b = torch.randn(4, 8)
    mid = slerp_tensor(a, b, t=0.0)
    assert torch.allclose(mid, a, atol=1e-5)
    mid1 = slerp_tensor(a, b, t=1.0)
    assert torch.allclose(mid1, b, atol=1e-5)
    # SLERP of identical vectors is identity
    same = slerp_tensor(a, a, t=0.5)
    assert torch.allclose(same, a, atol=1e-5)
    # Cancellation / orthogonal fallback stays finite
    out = slerp_tensor(a, -a, t=0.5)
    assert torch.isfinite(out).all()

    sd0 = {"w": a.clone(), "n": torch.ones(3)}
    sd1 = {"w": b.clone(), "n": torch.ones(3) * 3.0}
    merged = merge_state_dicts([sd0, sd1], weights=[1.0, 1.0])
    assert merged["w"].shape == a.shape
    assert torch.allclose(merged["n"], torch.ones(3) * 2.0, atol=1e-5)
    # Shorter shape mismatch keeps the first tensor rather than crashing.
    merged2 = merge_state_dicts(
        [sd0, {"w": torch.zeros(2, 2), "n": torch.ones(3)}]
    )
    assert torch.allclose(merged2["w"], sd0["w"])
