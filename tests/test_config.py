from __future__ import annotations

import pytest

from konna_embed.config import TIER_CONFIGS, get_config


def test_tier_configs_validate():
    for name, cfg in TIER_CONFIGS.items():
        cfg.validate()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.head_dim % 2 == 0
        assert cfg.mrl_dims == tuple(sorted(cfg.mrl_dims, reverse=True))


def test_tier_shape_contract():
    seed = get_config("seed")
    bloom = get_config("bloom")
    gold = get_config("gold")
    assert seed.d_model == 384 and seed.n_loop == 8 and seed.vocab_size == 8192
    assert seed.ffn_dim == 1536
    assert bloom.d_model == 640 and bloom.n_loop == 12
    assert bloom.n_heads == 8 and bloom.head_dim == 80
    assert bloom.vocab_size == 24576 and bloom.ffn_dim == 2560
    assert bloom.mrl_dims == (640, 320, 160, 80, 32)
    assert gold.d_model == bloom.d_model and gold.weight_dtype == "int4_group128"


def test_config_overrides_and_validation_errors():
    cfg = get_config("tiny", d_model=64, n_heads=4, mrl_dims=(64, 32))
    assert cfg.head_dim == 16
    assert cfg.mrl_dims == (64, 32)

    with pytest.raises(ValueError):
        get_config("tiny", d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        get_config("tiny", hash_buckets=100)
    with pytest.raises(ValueError):
        get_config("tiny", mrl_dims=(16, 32))
    with pytest.raises(KeyError):
        get_config("does-not-exist")
