from __future__ import annotations

import math

import pytest

from konna_embed.sparse import char_ngram_hashes, fnv1a32


def test_fnv1a32_deterministic_and_seeded():
    assert fnv1a32(b"hello", 0) == fnv1a32(b"hello", 0)
    assert fnv1a32(b"hello", 0) != fnv1a32(b"hello", 1)
    assert 0 <= fnv1a32(b"\xff\x00abc", 123) <= 0xFFFFFFFF


def test_hash_features_bounds_sign_and_determinism():
    buckets = 1024
    feats = char_ngram_hashes("kanikonna konna-embed", buckets, hash_seed=7)
    assert feats
    for bucket, value in feats.items():
        assert 0 <= bucket < buckets
        assert value != 0.0
        assert math.isfinite(value)
    again = char_ngram_hashes("kanikonna konna-embed", buckets, hash_seed=7)
    assert feats == again
    other = char_ngram_hashes("different text", buckets, hash_seed=7)
    assert feats != other


def test_hash_features_empty_text():
    feats = char_ngram_hashes("", 128, hash_seed=0)
    # Boundary markers yield a few boundary 3/4-grams only.
    assert all(0 <= b < 128 for b in feats)


def test_hash_buckets_power_of_two():
    with pytest.raises(ValueError):
        char_ngram_hashes("hello", 100)
