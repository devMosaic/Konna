from __future__ import annotations

import torch

from konna_embed.config import get_config
from konna_embed.model import BidirectionalGLA, KonnaModel
from konna_embed.qat import pack_binary, unpack_binary
from konna_embed.tokenizer import ByteBPETokenizer


def make_model():
    torch.manual_seed(0)
    cfg = get_config("tiny")
    model = KonnaModel(cfg)
    model.eval()
    return cfg, model


def test_parameter_budget_counts():
    bloom = KonnaModel(get_config("bloom"))
    breakdown = bloom.parameter_breakdown()
    assert breakdown["total"] == 22_911_892
    assert breakdown["other"] == 0
    assert breakdown["embedding"] == 24_576 * 640
    assert breakdown["sparse_head"] == 131_072 + 640
    del bloom

    seed = KonnaModel(get_config("seed"))
    assert seed.parameter_breakdown()["total"] == 5_837_198
    assert seed.parameter_breakdown()["other"] == 0


def test_forward_shapes_masks_and_heads():
    cfg, model = make_model()
    bsz, seq = 2, 9
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq))
    attention_mask = torch.ones(bsz, seq, dtype=torch.long)
    attention_mask[0, -2:] = 0
    pool_mask = attention_mask.clone()
    pool_mask[:, 0] = 0  # pretend position 0 is a task token
    hash_feats = torch.randn(bsz, cfg.hash_buckets) * 0.05

    out = model(
        input_ids,
        attention_mask=attention_mask,
        pool_mask=pool_mask,
        hash_feats=hash_feats,
    )
    assert out.hidden.shape == (bsz, seq, cfg.d_model)
    assert out.pooled.shape == (bsz, cfg.d_model)
    assert out.colbert.shape == (bsz, seq, cfg.colbert_dim)
    assert out.sparse is not None and out.sparse.shape == (bsz, cfg.hash_buckets)
    assert set(out.dense.keys()) == set(cfg.mrl_dims)
    assert set(out.dense_float.keys()) == set(cfg.mrl_dims)

    for k in cfg.mrl_dims:
        assert out.dense_float[k].shape == (bsz, k)
        norms = out.dense_float[k].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        assert torch.isfinite(out.dense[k]).all()
    # padded ColBERT tokens are zeroed
    assert torch.allclose(out.colbert[0, -2:], torch.zeros_like(out.colbert[0, -2:]))
    assert torch.isfinite(out.pooled).all()
    assert torch.isfinite(out.sparse).all()


def test_qat_modes_and_binary_packing():
    cfg, model = make_model()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 7))
    hash_feats = torch.randn(2, cfg.hash_buckets)

    out_int8 = model(input_ids, hash_feats=hash_feats, qat_mode="int8")
    out_bin = model(input_ids, hash_feats=hash_feats, qat_mode="binary")
    full = cfg.d_model
    v8 = out_int8.dense[full]
    vb = out_bin.dense[full]
    assert v8.shape == (2, full)
    assert torch.allclose(v8, torch.round(v8), atol=1e-3)
    assert float(v8.abs().max()) <= 127.0
    assert set(vb.unique().tolist()).issubset({-1.0, 1.0})

    packed = pack_binary(vb)
    assert packed.shape == (2, (full + 7) // 8)
    assert packed.dtype == torch.uint8
    unpacked = unpack_binary(packed, full)
    assert torch.equal(unpacked.to(torch.float32), vb)


def test_backward_from_heads_and_text_path(tmp_path):
    cfg, model = make_model()
    tokenizer = ByteBPETokenizer.train(
        ["hello kanikonna world", "tiny embedding test"],
        vocab_size=cfg.vocab_size,
        min_frequency=1,
    )
    out = model.embed_texts(tokenizer, ["hello kanikonna", "tiny test"], task="query")
    loss = (
        sum(v.pow(2).mean() for v in out.dense_float.values())
        + out.pooled.pow(2).mean()
        + out.sparse.pow(2).mean()
        + out.colbert.pow(2).mean()
    )
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert any(float(g.abs().sum()) > 0 for g in grads)

    # save/load tokenizer still works for text path
    path = tmp_path / "tok.json"
    tokenizer.save(path)
    loaded = ByteBPETokenizer.load(path)
    out2 = model.embed_texts(loaded, ["hello kanikonna"], task="document")
    assert torch.isfinite(out2.pooled).all()


def test_max_seq_len_guard():
    cfg, model = make_model()
    too_long = torch.zeros((1, cfg.max_seq_len + 1), dtype=torch.long)
    try:
        model(too_long)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_chunked_scan_matches_naive_scan():
    torch.manual_seed(0)
    cfg = get_config("tiny")
    gla = BidirectionalGLA(cfg)
    gla.scan_chunk_size = 4
    bsz, heads, seq, dim = 2, cfg.n_heads, 9, cfg.head_dim
    q = torch.randn(bsz, heads, seq, dim)
    k = torch.randn(bsz, heads, seq, dim)
    v = torch.randn(bsz, heads, seq, dim)
    beta = torch.sigmoid(torch.randn(bsz, heads, seq)) * 0.5
    gamma = torch.full((heads,), 0.9, requires_grad=True)
    fast = gla._scan(q, k, v, beta, gamma)
    slow = gla._scan_naive(q, k, v, beta, gamma.detach())
    assert fast.shape == slow.shape
    assert torch.allclose(fast, slow, atol=1e-5, rtol=1e-4)
    # gradients flow through the chunked scan
    loss = fast.pow(2).mean()
    loss.backward()
    assert gamma.grad is not None and torch.isfinite(gamma.grad).all()


def test_weight_qat_modes_and_ste():
    from konna_embed.qat import (
        quantize_vector_int8_ste,
        quantize_weight_int4_group128_ste,
        quantize_weight_int8_ste,
    )

    model = KonnaModel(get_config("tiny"))
    for mode in ("int8", "int4_group128", "none"):
        model.set_weight_qat_mode(mode)
        input_ids = torch.randint(0, 512, (2, 6))
        out = model(input_ids)
        assert torch.isfinite(out.pooled).all()
        if mode == "int4_group128":
            # Blob 6 (ColBERT projection) is always INT8 in `.konna`.
            assert model.embed.weight_qat_mode == "int4_group128"
            assert model.colbert_head.proj.weight_qat_mode == "int8"
        elif mode == "int8":
            assert model.colbert_head.proj.weight_qat_mode == "int8"
    assert model.embed.weight_qat_mode == "none"
    assert model.colbert_head.proj.weight_qat_mode == "none"

    w = torch.randn(4, 20, requires_grad=True)
    q8 = quantize_weight_int8_ste(w)
    assert q8.shape == w.shape
    q8.pow(2).mean().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()

    w2 = torch.randn(3, 130, requires_grad=True)
    q4 = quantize_weight_int4_group128_ste(w2)
    assert q4.shape == w2.shape
    # Dequantized values stay on the 8-level per-group grid
    q4.pow(2).mean().backward()
    assert w2.grad is not None and torch.isfinite(w2.grad).all()

    v = torch.randn(17, requires_grad=True)
    qv = quantize_vector_int8_ste(v)
    assert qv.shape == v.shape
    qv.pow(2).mean().backward()
    assert v.grad is not None

    # Zero rows/groups must not divide by a float16-underflowed zero scale.
    zero = torch.zeros(3, 8)
    assert torch.isfinite(quantize_weight_int8_ste(zero)).all()
    assert torch.equal(quantize_weight_int8_ste(zero), zero)
    assert torch.isfinite(quantize_weight_int4_group128_ste(zero)).all()
    zv = torch.zeros(10)
    assert torch.equal(quantize_vector_int8_ste(zv), zv)
