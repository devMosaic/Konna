from __future__ import annotations

import unicodedata

import pytest

from konna_embed.config import BYTE_OFFSET, FIRST_MERGE_ID, PAD_ID, TASK_TOKEN_IDS
from konna_embed.tokenizer import ByteBPETokenizer

CORPUS = [
    "kanikonna is a golden shower tree",
    "konna embed produces tiny embeddings",
    "the quick brown fox jumps over the lazy dog",
    "hello world, hello kanikonna!",
]


def make_tokenizer():
    return ByteBPETokenizer.train(CORPUS + CORPUS, vocab_size=340, min_frequency=1)


def test_token_layout_and_merges():
    tok = make_tokenizer()
    assert tok.vocab_size == 340
    assert tok.n_merges > 0
    assert tok.n_merges <= 340 - FIRST_MERGE_ID
    assert tok.byte_offset == BYTE_OFFSET == 10
    assert tok.task_token_id("query") == 4
    assert tok.task_token_id("document") == 5
    assert tok.task_token_id("code") == 9
    with pytest.raises(KeyError):
        tok.task_token_id("nope")
    assert TASK_TOKEN_IDS["sts"] == 8


def test_roundtrip_unicode_and_nfc():
    tok = make_tokenizer()
    samples = [
        "hello world",
        "Kanikonna — konna-embed v1",
        "café naïve résumé",
        "日本語と絵文字 🌸🚀",
        "",
        "   leading and trailing   ",
    ]
    for text in samples:
        ids = tok.encode(text)
        assert tok.decode(ids) == ByteBPETokenizer.normalize(text)

    decomposed = unicodedata.normalize("NFD", "café")
    ids = tok.encode(decomposed)
    assert tok.decode(ids) == unicodedata.normalize("NFC", decomposed)


def test_byte_fallback_covers_all_bytes():
    tok = make_tokenizer()
    # Construct a string containing many rare bytes via utf-8 characters.
    text = "".join(chr(c) for c in range(0x20, 0x7F))
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    # Every token id is within range.
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_task_token_prepend_and_batch_masks():
    tok = make_tokenizer()
    ids = tok.encode("hello world", task="query")
    assert ids[0] == TASK_TOKEN_IDS["query"]
    assert tok.decode(ids) == "hello world"

    input_ids, attn, pool = tok.encode_batch(
        ["hello", "hello world"], task="query", max_length=16
    )
    assert len(input_ids) == 2
    assert len({len(r) for r in input_ids}) == 1
    assert all(row[0] == TASK_TOKEN_IDS["query"] for row in input_ids)
    for row_ids, row_attn, row_pool in zip(input_ids, attn, pool):
        assert row_pool[0] == 0  # task token excluded from pooling
        assert row_attn[0] == 1
        for idx, token_id in enumerate(row_ids):
            if token_id == PAD_ID:
                assert row_attn[idx] == 0
                assert row_pool[idx] == 0
            elif idx > 0:
                assert row_pool[idx] == 1


def test_batch_truncation_keeps_task_token():
    tok = make_tokenizer()
    ids, attn, pool = tok.encode_batch(["hello world hello world"], task="query", max_length=3)
    assert len(ids[0]) == 3
    assert ids[0][0] == TASK_TOKEN_IDS["query"]
    assert attn == [[1, 1, 1]]
    assert pool == [[0, 1, 1]]


def test_save_load_roundtrip(tmp_path):
    tok = make_tokenizer()
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = ByteBPETokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.n_merges == tok.n_merges
    text = "kanikonna tiny embeddings"
    assert loaded.encode(text, task="document") == tok.encode(text, task="document")
    assert loaded.decode(loaded.encode(text)) == text

    # Corrupt merge tables are rejected with clear ValueErrors.
    bad = tok.to_dict()
    bad["merges"][0][2] += 1
    with pytest.raises(ValueError):
        ByteBPETokenizer.from_dict(bad)
    dup = tok.to_dict()
    first_left, first_right, _ = dup["merges"][0]
    dup["merges"].append([first_left, first_right, FIRST_MERGE_ID + len(dup["merges"])])
    dup["n_merges"] = len(dup["merges"])
    with pytest.raises(ValueError):
        ByteBPETokenizer.from_dict(dup)
    too_many = tok.to_dict()
    too_many["vocab_size"] = FIRST_MERGE_ID
    with pytest.raises(ValueError):
        ByteBPETokenizer.from_dict(too_many)
