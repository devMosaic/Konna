"""Signed FNV-1a char 3/4/5-gram hashing for the sparse lexical head (§7.3).

The feature extractor itself is pure Python.  The optional dense-tensor helper
imports torch lazily so the tokenizer/hash path works without PyTorch.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

BOUNDARY = "\x02"
_FNV_OFFSET = 2166136261
_FNV_PRIME = 16777619
_MASK32 = 0xFFFFFFFF


def fnv1a32(data: bytes, seed: int = 0) -> int:
    """32-bit FNV-1a with the seed mixed into the offset basis."""
    h = (_FNV_OFFSET ^ (int(seed) & _MASK32)) & _MASK32
    for byte in data:
        h ^= byte
        h = (h * _FNV_PRIME) & _MASK32
    return h


def _marked_text(text: str) -> str:
    norm = unicodedata.normalize("NFC", text)
    words = norm.split()
    if not words:
        return BOUNDARY + BOUNDARY
    return BOUNDARY + BOUNDARY.join(words) + BOUNDARY


def char_ngram_counts(
    text: str, ngram_range: Tuple[int, int, int] = (3, 4, 5)
) -> Counter:
    marked = _marked_text(text)
    counts: Counter = Counter()
    for n in ngram_range:
        if len(marked) < n:
            continue
        for i in range(len(marked) - n + 1):
            counts[marked[i : i + n]] += 1
    return counts


def char_ngram_hashes(
    text: str,
    hash_buckets: int = 131072,
    hash_seed: int = 0x4B4F4E4E,
    ngram_range: Tuple[int, int, int] = (3, 4, 5),
) -> Dict[int, float]:
    """Return ``{bucket: signed_tf}`` for all char 3/4/5-grams of ``text``.

    Bucket = low 17 bits (``hash_buckets - 1`` mask); sign = bit 31.
    Each n-gram occurrence contributes ``sign * 1.0`` (signed term frequency);
    the pure-Python trainer and any future runtime use this same rule.
    """
    if hash_buckets <= 0 or (hash_buckets & (hash_buckets - 1)) != 0:
        raise ValueError("hash_buckets must be a power of two")
    bucket_mask = hash_buckets - 1
    acc: Dict[int, float] = {}
    for gram, count in char_ngram_counts(text, ngram_range).items():
        h = fnv1a32(gram.encode("utf-8"), hash_seed)
        bucket = h & bucket_mask
        sign = -1.0 if (h & 0x80000000) else 1.0
        acc[bucket] = acc.get(bucket, 0.0) + sign * float(count)
    return {bucket: value for bucket, value in acc.items() if value != 0.0}


def hash_features_dense(
    texts: Sequence[str],
    hash_buckets: int = 131072,
    hash_seed: int = 0x4B4F4E4E,
    device: Optional[object] = None,
    dtype: Optional[object] = None,
):
    """Build a dense ``(B, hash_buckets)`` torch tensor of hash features."""
    import torch  # lazy: keep the non-torch path import-free

    if dtype is None:
        dtype = torch.float32
    out = torch.zeros((len(texts), hash_buckets), dtype=dtype, device=device)
    for row, text in enumerate(texts):
        features = char_ngram_hashes(text, hash_buckets, hash_seed)
        if not features:
            continue
        indices = list(features.keys())
        values = [features[i] for i in indices]
        idx_t = torch.tensor(indices, dtype=torch.long, device=device)
        val_t = torch.tensor(values, dtype=dtype, device=device)
        out[row].index_add_(0, idx_t, val_t)
    return out
