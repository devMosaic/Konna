from __future__ import annotations

import random

import torch

from konna_embed.config import get_config
from konna_embed.data import PairRecord
from konna_embed.distill import AlignmentMap
from konna_embed.model import KonnaModel
from konna_embed.tokenizer import ByteBPETokenizer
from konna_embed.trainer import (
    TrainingConfig,
    compute_batch_loss,
    lr_multiplier,
    make_torch_batch,
    resolve_device,
    resolve_stage_flags,
)


def _fixture():
    torch.manual_seed(0)
    cfg = get_config("tiny")
    model = KonnaModel(cfg)
    tok = ByteBPETokenizer.train(
        ["hello world", "second query", "positive document text", "negative passage"],
        vocab_size=cfg.vocab_size,
        min_frequency=1,
    )
    recs = [
        PairRecord(
            query="hello world",
            positive="positive document text",
            negatives=["negative passage"],
            teacher_q=[0.1] * 8,
            teacher_pos=[0.2] * 8,
            teacher_negs=[[0.3] * 8],
            reranker_pos=1.5,
            reranker_negs=[-0.5],
        ),
        PairRecord(
            query="second query",
            positive="positive document text",
            negatives=["negative passage"],
            teacher_q=[0.4] * 8,
            teacher_pos=[0.5] * 8,
            teacher_negs=[[0.6] * 8],
            reranker_pos=1.0,
            reranker_negs=[0.2],
        ),
    ]
    return cfg, model, tok, recs


def test_stage_flags_and_lr_schedule():
    f1 = resolve_stage_flags(TrainingConfig.for_stage("s1"))
    assert f1.use_distill and not f1.use_sparse and not f1.use_qat and not f1.use_weight_qat
    f2 = resolve_stage_flags(TrainingConfig.for_stage("s2"))
    assert f2.use_sparse and f2.use_colbert and f2.use_self_kd and not f2.use_qat
    f3 = resolve_stage_flags(TrainingConfig.for_stage("s3"))
    assert f3.use_qat and f3.use_weight_qat and f3.qat_mode == "int8"

    cfg = TrainingConfig.for_stage("s1", lr=2e-4, min_lr=1e-5, warmup_steps=10, total_steps=110)
    assert cfg.resolved_lr() == 2e-4
    assert cfg.resolved_num_hard_negatives() == 0
    assert lr_multiplier(0, 10, 110) == 0.1
    assert lr_multiplier(10, 10, 110) == 1.0
    end = lr_multiplier(110, 10, 110, min_ratio=0.05)
    assert end == 0.05
    assert resolve_device("cpu").type == "cpu"


def test_make_batch_hard_negatives_and_partial_teachers():
    cfg, model, tok, recs = _fixture()
    tcfg = TrainingConfig.for_stage(
        "s2",
        batch_size=2,
        num_hard_negatives=1,
        teacher_dim=8,
        hash_buckets=cfg.hash_buckets,
        hash_seed=cfg.hash_seed,
    )
    batch = make_torch_batch(
        tok,
        recs,
        tcfg,
        torch.device("cpu"),
        rng=random.Random(0),
        hash_buckets=cfg.hash_buckets,
        hash_seed=cfg.hash_seed,
    )
    assert batch["num_docs"] == 4
    assert batch["positive_indices"].tolist() == [0, 2]
    assert batch["teacher_q"] is not None
    assert batch["teacher_doc"] is not None
    assert batch["teacher_q_pos"].shape == (2, 8)
    assert len(batch["ce_pairs"]) == 2

    # Missing negative teacher vectors still allows positive-pair distillation.
    recs2 = [dict(r.__dict__) for r in recs]
    for r in recs2:
        r["teacher_negs"] = []
    recs2 = [PairRecord(**r) for r in recs2]
    batch2 = make_torch_batch(
        tok,
        recs2,
        tcfg,
        torch.device("cpu"),
        rng=random.Random(0),
        hash_buckets=cfg.hash_buckets,
        hash_seed=cfg.hash_seed,
    )
    assert batch2["teacher_q_pos"] is not None
    assert batch2["teacher_doc"] is None


def test_compute_batch_loss_stages_backward():
    cfg, model, tok, recs = _fixture()
    device = torch.device("cpu")
    for stage in ("s1", "s2", "s3"):
        model.zero_grad(set_to_none=True)
        if stage == "s3":
            model.set_weight_qat_mode("int8")
        else:
            model.set_weight_qat_mode("none")
        tcfg = TrainingConfig.for_stage(
            stage,
            batch_size=2,
            num_hard_negatives=1 if stage != "s1" else 0,
            teacher_dim=8,
            require_teachers=True,
            hash_buckets=cfg.hash_buckets,
            hash_seed=cfg.hash_seed,
            max_length=32,
        )
        flags = resolve_stage_flags(tcfg)
        align = AlignmentMap(cfg.d_model, 8) if flags.use_distill else None
        loss, stats = compute_batch_loss(
            model, align, tok, recs, tcfg, flags, device, rng=random.Random(1)
        )
        assert torch.isfinite(loss)
        assert stats["total"] > 0.0
        loss.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in list(model.parameters())
            + (list(align.parameters()) if align is not None else [])
        )
