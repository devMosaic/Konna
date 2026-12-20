from __future__ import annotations

import struct

import pytest
import torch

from konna_embed.config import KonnaConfig, get_config
from konna_embed.format import (
    ALIGNMENT,
    FLAG_BINARY_VEC,
    FLAG_INT4_GROUP128,
    FLAG_INT8_WEIGHTS,
    HEADER_SIZE,
    MAGIC,
    KonnaHeader,
    blob_layout,
    decode_matrix,
    encode_matrix,
    load_konna,
    matrix_payload_size,
    read_konna_header,
    write_konna,
)
from konna_embed.model import KonnaModel
from konna_embed.qat import quantize_weight_ste
from konna_embed.tokenizer import ByteBPETokenizer


def _tiny_fixture():
    torch.manual_seed(0)
    cfg = get_config("tiny")
    model = KonnaModel(cfg)
    model.eval()
    tokenizer = ByteBPETokenizer.train(
        ["kanikonna tiny export test", "hello world second document"],
        vocab_size=cfg.vocab_size,
        min_frequency=1,
    )
    return cfg, model, tokenizer


def test_matrix_quant_roundtrip_int8_and_int4():
    torch.manual_seed(0)
    w = torch.randn(5, 260)
    for dtype in ("int8", "int4_group128"):
        payload = encode_matrix(w, dtype)
        assert len(payload) == matrix_payload_size(5, 260, dtype)
        deq, end = decode_matrix(payload, 0, 5, 260, dtype)
        assert end == len(payload)
        assert deq.shape == w.shape
        assert torch.isfinite(deq).all()
        max_err = float((deq - w).abs().max())
        if dtype == "int8":
            assert max_err < 0.05
        else:
            assert max_err < 0.65
    # odd column count exercises INT4 group padding
    w_small = torch.randn(2, 7)
    payload = encode_matrix(w_small, "int4_group128")
    deq, _ = decode_matrix(payload, 0, 2, 7, "int4_group128")
    assert deq.shape == (2, 7) and torch.isfinite(deq).all()
    # All-zero rows/groups must encode/decode as finite zeros.
    for dtype in ("int8", "int4_group128"):
        zeros = torch.zeros(2, 130)
        payload = encode_matrix(zeros, dtype)
        deq, end = decode_matrix(payload, 0, 2, 130, dtype)
        assert end == len(payload)
        assert torch.isfinite(deq).all()
        assert torch.equal(deq, zeros)


def test_header_pack_unpack_and_validation():
    cfg = get_config("bloom")
    header = KonnaHeader.from_config(cfg, file_size=12345)
    raw = header.pack()
    assert len(raw) == HEADER_SIZE == 96
    assert raw[:4] == MAGIC
    unpacked = KonnaHeader.unpack(raw)
    assert unpacked.file_size == 12345
    assert unpacked.vocab_size == cfg.vocab_size
    assert unpacked.d_model == cfg.d_model
    assert unpacked.n_loop == cfg.n_loop
    assert unpacked.mrl_levels == cfg.mrl_dims
    assert unpacked.weight_dtype == cfg.weight_dtype
    assert unpacked.dwconv_kernel == cfg.dwconv_kernel
    assert abs(unpacked.rmsnorm_eps - cfg.rmsnorm_eps) < 1e-6
    with pytest.raises(ValueError):
        KonnaHeader.unpack(b"BAD!" + raw[4:])

    # Conflicting flags must not pack or unpack.
    bad_conflict = KonnaHeader.from_config(cfg)
    bad_conflict.flags = FLAG_INT8_WEIGHTS | FLAG_INT4_GROUP128 | FLAG_BINARY_VEC
    with pytest.raises(ValueError):
        bad_conflict.pack()
    flags_conflict = bytearray(raw)
    struct.pack_into("<I", flags_conflict, 8, FLAG_INT8_WEIGHTS | FLAG_INT4_GROUP128)
    with pytest.raises(ValueError):
        KonnaHeader.unpack(bytes(flags_conflict))
    bad_dtype_flag = KonnaHeader.from_config(cfg)
    bad_dtype_flag.flags = FLAG_INT4_GROUP128
    with pytest.raises(ValueError):
        bad_dtype_flag.pack()
    # Even dwconv kernel / invalid eps are rejected.
    bad_conv = KonnaHeader.from_config(cfg)
    bad_conv.dwconv_kernel = 6
    with pytest.raises(ValueError):
        bad_conv.pack()
    bad_eps = KonnaHeader.from_config(cfg)
    bad_eps.rmsnorm_eps = float("nan")
    with pytest.raises(ValueError):
        bad_eps.pack()


def test_write_load_konna_roundtrip_tiny(tmp_path):
    cfg, model, tokenizer = _tiny_fixture()
    out = tmp_path / "tiny.konna"
    header = write_konna(out, model.state_dict(), cfg, tokenizer)
    assert header.file_size == out.stat().st_size
    assert header.file_size > HEADER_SIZE

    read_header = read_konna_header(out)
    assert read_header.file_size == header.file_size
    assert read_header.weight_dtype == "int8"

    loaded = load_konna(out)
    assert set(loaded.state_dict.keys()) == set(model.state_dict().keys())
    for key, tensor in model.state_dict().items():
        got = loaded.state_dict[key]
        assert tuple(got.shape) == tuple(tensor.shape), key
        assert torch.isfinite(got.float()).all(), key
    # blob offsets are 16-byte aligned
    assert all(offset % ALIGNMENT == 0 for offset in loaded.blob_offsets)
    assert loaded.header.file_size == out.stat().st_size
    assert len(loaded.blob_offsets) == 10

    # Tokenizer survives with the same encoding behavior.
    texts = ["kanikonna tiny export test", "café — 日本語"]
    assert tokenizer.encode("kanikonna", task="query") == loaded.tokenizer.encode(
        "kanikonna", task="query"
    )
    a = tokenizer.encode_batch(texts, task="document", max_length=32)
    b = loaded.tokenizer.encode_batch(texts, task="document", max_length=32)
    assert a == b

    # Reconstructed model runs and matches a weight-QAT original closely.
    model.set_weight_qat_mode(cfg.weight_dtype)
    model.dense_head.alpha.data.copy_(loaded.alpha)
    rebuilt = KonnaModel(loaded.config)
    rebuilt.load_state_dict(loaded.state_dict)
    rebuilt.eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 8))
    hash_feats = torch.randn(2, cfg.hash_buckets) * 0.05
    with torch.no_grad():
        o1 = model(input_ids, hash_feats=hash_feats)
        o2 = rebuilt(input_ids, hash_feats=hash_feats)
    for k in cfg.mrl_dims:
        assert torch.allclose(o1.dense[k], o2.dense[k], atol=1e-5, rtol=1e-4)
    assert o1.sparse is not None and o2.sparse is not None
    assert torch.allclose(o1.sparse, o2.sparse, atol=1e-5, rtol=1e-4)
    assert torch.allclose(o1.colbert, o2.colbert, atol=1e-5, rtol=1e-4)


def test_write_load_konna_int4_tiny(tmp_path):
    cfg, model, tokenizer = _tiny_fixture()
    out = tmp_path / "tiny-int4.konna"
    header = write_konna(
        out, model.state_dict(), cfg, tokenizer, weight_dtype="int4_group128"
    )
    assert header.weight_dtype == "int4_group128"
    assert header.flags & 2
    loaded = load_konna(out)
    assert loaded.header.weight_dtype == "int4_group128"
    assert set(loaded.state_dict.keys()) == set(model.state_dict().keys())
    for tensor in loaded.state_dict.values():
        assert torch.isfinite(tensor.float()).all()

    # Weight-QAT parity for Gold: backbone/embedding INT4, ColBERT INT8.
    model.set_weight_qat_mode("int4_group128")
    model.dense_head.alpha.data.copy_(loaded.alpha)
    rebuilt = KonnaModel(loaded.config)
    rebuilt.load_state_dict(loaded.state_dict)
    rebuilt.eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 8))
    hash_feats = torch.randn(2, cfg.hash_buckets) * 0.05
    with torch.no_grad():
        o1 = model(input_ids, hash_feats=hash_feats)
        o2 = rebuilt(input_ids, hash_feats=hash_feats)
    for k in cfg.mrl_dims:
        assert torch.allclose(o1.dense[k], o2.dense[k], atol=1e-5, rtol=1e-4)
    assert torch.allclose(o1.sparse, o2.sparse, atol=1e-5, rtol=1e-4)
    assert torch.allclose(o1.colbert, o2.colbert, atol=1e-5, rtol=1e-4)


def test_blob_layout_matches_written_sizes(tmp_path):
    cfg, model, tokenizer = _tiny_fixture()
    out = tmp_path / "layout.konna"
    header = write_konna(out, model.state_dict(), cfg, tokenizer)
    sizes = blob_layout(cfg, tokenizer)
    loaded = load_konna(out)
    assert loaded.blob_sizes == sizes
    data = out.read_bytes()
    offsets = loaded.blob_offsets
    for idx, (off, size) in enumerate(zip(offsets, sizes)):
        assert off % 16 == 0
        if idx > 0:
            prev_end = offsets[idx - 1] + sizes[idx - 1]
            assert off >= prev_end
            assert off - prev_end < 16
    # header layout: magic@0, version@4, flags@8, pad@12, file_size@16
    assert data[:4] == MAGIC
    assert struct.unpack_from("<I", data, 4)[0] == 1
    assert struct.unpack_from("<I", data, 12)[0] == 0
    (file_size,) = struct.unpack_from("<Q", data, 16)
    assert file_size == len(data)
    assert header.file_size == len(data)


def test_truncated_file_rejected(tmp_path):
    cfg, model, tokenizer = _tiny_fixture()
    out = tmp_path / "trunc.konna"
    write_konna(out, model.state_dict(), cfg, tokenizer)
    data = out.read_bytes()
    bad = tmp_path / "bad.konna"
    bad.write_bytes(data[:-5])
    with pytest.raises(ValueError):
        load_konna(bad)


def test_config_eps_survives_header_roundtrip():
    raw_cfg = KonnaConfig(rmsnorm_eps=1e-6).validate()
    for cfg in (get_config("bloom"), raw_cfg):
        header = KonnaHeader.from_config(cfg)
        unpacked = KonnaHeader.unpack(header.pack())
        assert unpacked.rmsnorm_eps == cfg.rmsnorm_eps
        assert unpacked.to_konna_config().rmsnorm_eps == cfg.rmsnorm_eps


def test_weight_qat_matches_export_decode_exactly():
    torch.manual_seed(0)
    w = torch.randn(5, 260)
    w[1] = 0.0  # zero row exercises the float16 scale floor
    for dtype in ("int8", "int4_group128"):
        payload = encode_matrix(w, dtype)
        decoded, end = decode_matrix(payload, 0, 5, 260, dtype)
        assert end == len(payload)
        qat = quantize_weight_ste(w, dtype)
        assert torch.equal(qat, decoded)
