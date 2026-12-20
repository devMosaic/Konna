from __future__ import annotations

import torch

from konna_embed.distill import (
    AlignmentMap,
    geometric_distillation_loss,
)
from konna_embed.losses import (
    build_false_negative_mask,
    ce_margin_loss,
    composite_loss,
    infonce_cosine,
    koleo_loss,
    maxsim_infonce_loss,
    maxsim_scores,
    mrl_infonce_loss,
    qat_consistency_loss,
    self_kd_loss,
    sparse_infonce_loss,
)


def test_info_nce_and_false_negative_mask():
    torch.manual_seed(0)
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)
    loss = infonce_cosine(q, d)
    assert loss.dim() == 0 and torch.isfinite(loss)

    # Perfectly matched pairs should give lower loss than shuffled pairs.
    aligned = q.clone()
    assert float(infonce_cosine(q, aligned)) < float(loss)

    scores = q @ q.t()
    mask = build_false_negative_mask(scores, threshold=0.95)
    assert mask.shape == (4, 4)
    assert mask.dtype == torch.bool
    assert not torch.diagonal(mask).any()
    masked_loss = infonce_cosine(q, d, false_neg_mask=mask)
    assert torch.isfinite(masked_loss)


def test_mrl_qat_sparse_colbert_losses():
    torch.manual_seed(0)
    widths = [16, 8, 4]
    q = {k: torch.nn.functional.normalize(torch.randn(3, k), dim=-1) for k in widths}
    d = {k: torch.nn.functional.normalize(torch.randn(3, k), dim=-1) for k in widths}
    loss = mrl_infonce_loss(q, d)
    assert torch.isfinite(loss)

    qat = {k: torch.clamp(torch.round(v * 127), -127, 127) for k, v in q.items()}
    qat_loss = qat_consistency_loss(qat, q)
    assert torch.isfinite(qat_loss)

    sq = torch.nn.functional.normalize(torch.relu(torch.randn(3, 32)), dim=-1)
    sd = torch.nn.functional.normalize(torch.relu(torch.randn(3, 32)), dim=-1)
    assert torch.isfinite(sparse_infonce_loss(sq, sd))

    cq = torch.nn.functional.normalize(torch.randn(3, 5, 6), dim=-1)
    cd = torch.nn.functional.normalize(torch.randn(3, 6, 6), dim=-1)
    q_mask = torch.ones(3, 5, dtype=torch.bool)
    d_mask = torch.ones(3, 6, dtype=torch.bool)
    d_mask[0, -2:] = False
    scores = maxsim_scores(cq, cd, q_mask, d_mask)
    assert scores.shape == (3, 3) and torch.isfinite(scores).all()
    assert torch.isfinite(maxsim_infonce_loss(cq, cd, q_mask, d_mask))


def test_pooled_positive_indices_and_maxsim_sum_semantics():
    torch.manual_seed(0)
    q = torch.randn(2, 8)
    d_pool = torch.randn(4, 8)
    pos = torch.tensor([0, 2])
    base = infonce_cosine(q, d_pool[pos], tau=0.05)
    pooled = infonce_cosine(q, d_pool, tau=0.05, positive_indices=pos)
    assert torch.isfinite(pooled) and torch.isfinite(base)
    # Positive-aware FN mask keeps positive columns unmasked.
    sim = q @ d_pool.t()
    mask = build_false_negative_mask(sim, threshold=0.95, positive_indices=pos)
    assert mask.shape == (2, 4)
    assert not mask[0, 0] and not mask[1, 2]
    assert torch.isfinite(
        infonce_cosine(q, d_pool, false_neg_mask=mask, positive_indices=pos)
    )
    smask = build_false_negative_mask(
        torch.randn(2, 4), threshold=0.95, positive_indices=pos
    )
    assert not smask[0, 0] and not smask[1, 2]
    assert torch.isfinite(
        sparse_infonce_loss(
            torch.relu(q), torch.relu(d_pool), false_neg_mask=smask, positive_indices=pos
        )
    )

    # maxsim supports B_q != B_d and sums (not averages) per valid query token.
    q_tok = torch.nn.functional.normalize(torch.randn(2, 3, 5), dim=-1)
    d_tok = torch.nn.functional.normalize(torch.randn(4, 4, 5), dim=-1)
    qm = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    dm = torch.ones(4, 4, dtype=torch.bool)
    ms = maxsim_scores(q_tok, d_tok, qm, dm)
    assert ms.shape == (2, 4)
    # Manual token-by-token sum check for (0, 0)
    manual_score = (
        float((q_tok[0, 0] @ d_tok[0].t()).max())
        + float((q_tok[0, 1] @ d_tok[0].t()).max())
    )
    assert abs(float(ms[0, 0]) - manual_score) < 1e-5
    loss = maxsim_infonce_loss(
        q_tok, d_tok, query_mask=qm, doc_mask=dm,
        positive_indices=torch.tensor([0, 3]),
    )
    assert torch.isfinite(loss)


def test_self_kd_koleo_ce_margin():
    torch.manual_seed(0)
    s = torch.randn(4, 4)
    # Identical heads at identical temperatures -> ensemble equals each head,
    # so every KL term (and the total) must be exactly zero.
    zero_kd = self_kd_loss(s, s, s)
    assert abs(float(zero_kd)) < 1e-5
    same_temps = self_kd_loss(s, s, s, temperature=(0.02, 0.02, 0.02))
    assert abs(float(same_temps)) < 1e-5
    # Mismatched temperatures sharpen one head's softmax relative to the
    # ensemble, so the KL divergence is positive but still finite/non-negative.
    mixed = self_kd_loss(s, s, s, temperature=(0.02, 0.02, 0.05))
    assert float(mixed) > 0.0 and torch.isfinite(mixed)
    other = self_kd_loss(s, torch.randn(4, 4), torch.randn(4, 4))
    assert float(other) >= 0.0 and torch.isfinite(other)

    emb = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    kl = koleo_loss(emb)
    assert torch.isfinite(kl)
    assert float(koleo_loss(emb[:1])) == 0.0

    cos_pos = torch.tensor([0.8, 0.9])
    cos_neg = torch.tensor([0.7, 0.2])
    r_pos = torch.tensor([2.0, 1.0])
    r_neg = torch.tensor([0.0, 0.0])
    ce = ce_margin_loss(cos_pos, cos_neg, r_pos, r_neg, margin=0.1)
    assert torch.isfinite(ce) and float(ce) >= 0.0


def test_composite_loss_and_distillation():
    torch.manual_seed(0)
    widths = [16, 8]
    q = {
        k: torch.nn.functional.normalize(
            torch.randn(3, k, requires_grad=True), dim=-1
        )
        for k in widths
    }
    d = {k: torch.nn.functional.normalize(torch.randn(3, k), dim=-1) for k in widths}
    qat = {k: torch.clamp(torch.round(v * 127), -127, 127) for k, v in q.items()}
    dqat = {k: torch.clamp(torch.round(v * 127), -127, 127) for k, v in d.items()}
    sq = torch.nn.functional.normalize(torch.relu(torch.randn(3, 32)), dim=-1)
    sd = torch.nn.functional.normalize(torch.relu(torch.randn(3, 32)), dim=-1)
    cq = torch.nn.functional.normalize(torch.randn(3, 4, 6), dim=-1)
    cd = torch.nn.functional.normalize(torch.randn(3, 5, 6), dim=-1)
    terms = composite_loss(
        q,
        d,
        q_qat=qat,
        d_qat=dqat,
        sparse_q=sq,
        sparse_d=sd,
        colbert_q=cq,
        colbert_d=cd,
        cos_pos=torch.tensor([0.8, 0.7, 0.9]),
        cos_neg=torch.tensor([0.4, 0.6, 0.2]),
    )
    assert "total" in terms
    assert all(torch.isfinite(v) for v in terms.values())
    terms["total"].backward()

    align = AlignmentMap(student_dim=8, teacher_dim=12)
    sq8 = torch.randn(3, 8)
    sd8 = torch.randn(3, 8)
    tq = torch.nn.functional.normalize(torch.randn(3, 12), dim=-1)
    td = torch.nn.functional.normalize(torch.randn(3, 12), dim=-1)
    dist = geometric_distillation_loss(align, sq8, sd8, tq, td)
    assert torch.isfinite(dist["total"])
    assert dist["aligned_q"].shape == (3, 12)
    dist["total"].backward()
