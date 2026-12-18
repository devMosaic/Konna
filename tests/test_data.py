from __future__ import annotations

import json
import random

import pytest

from konna_embed.config import get_config
from konna_embed.data import (
    MinHasher,
    PairRecord,
    deduplicate_records,
    encode_texts,
    filter_contamination,
    filter_negatives_by_scores,
    filter_record_false_negatives,
    load_records,
    make_stratified_batches,
    normalize_for_dedup,
    save_records,
)
from konna_embed.tokenizer import ByteBPETokenizer


def test_license_filter_and_save_load(tmp_path):
    rows = [
        {"id": "1", "query": "q1", "positive": "p1", "license": "MIT"},
        {"id": "2", "query": "q2", "positive": "p2", "license": "CC-BY-NC-4.0"},
        {"id": "3", "query": "q3", "positive": "p3", "license": "apache-2.0"},
        {"id": "4", "query": "q4", "positive": "p4", "license": ""},
        {"id": "5", "query": "", "positive": "p5", "license": "MIT"},
    ]
    src = tmp_path / "d.jsonl"
    with src.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    recs = load_records(src, filter_licenses=True)
    assert [r.example_id for r in recs] == ["1", "3"]
    all_recs = load_records(src, filter_licenses=False)
    assert len(all_recs) == 4
    assert load_records(src, filter_licenses=False, max_records=0) == []
    assert load_records(src, filter_licenses=False, max_records=-3) == []
    assert len(load_records(src, filter_licenses=False, max_records=2)) == 2
    out = tmp_path / "out.jsonl"
    save_records(recs, out)
    again = load_records(out, filter_licenses=False)
    assert [r.query for r in again] == ["q1", "q3"]


def test_dedup_and_contamination():
    a = PairRecord(query="Hello  World", positive="Doc A")
    b = PairRecord(query="hello world", positive="doc a")
    c = PairRecord(query="other", positive="doc b")
    recs = deduplicate_records([a, b, c])
    assert len(recs) == 2
    assert normalize_for_dedup("  Hello\tWorld ") == "hello world"

    eval_texts = ["the quick brown fox jumps over the lazy dog"]
    kept = filter_contamination(
        [
            PairRecord(
                query="The quick brown fox jumps over the lazy dog.",
                positive="unrelated",
            ),
            PairRecord(query="totally different", positive="nothing alike here"),
        ],
        eval_texts,
        threshold=0.5,
    )
    assert len(kept) == 1
    assert kept[0].query == "totally different"
    # Near-duplicate check (same shingle count, one token changed -> Jaccard 4/6)
    near = filter_contamination(
        [PairRecord(query="the quick brown fox jumps over the lazy cat", positive="x")],
        eval_texts,
        threshold=0.35,
        num_hashes=64,
    )
    assert near == []
    hasher = MinHasher(num_hashes=16)
    sig1 = hasher.signature("a b c d e f g h")
    assert hasher.estimate_jaccard(sig1, sig1) == 1.0
    assert hasher.estimate_jaccard(sig1, hasher.signature("a b c d e f g h")) == 1.0
    # Short texts (< shingle_size tokens) must also hash without error.
    short_sig = hasher.signature("tiny query")
    assert len(short_sig) == 16
    assert hasher.signature("") == tuple(0 for _ in range(16))
    assert filter_contamination(
        [PairRecord(query="tiny query", positive="tiny doc")],
        ["tiny query"],
    ) == []


def test_false_negative_filter_alignment():
    negs = ["easy neg", "false neg", "hard neg"]
    scores = [0.2, 0.98, 0.6]
    kept_negs, kept_scores = filter_negatives_by_scores(
        negs, scores, positive_score=0.9, threshold=0.95
    )
    cutoff = 0.95 * 0.9
    assert kept_negs == ["easy neg", "hard neg"]
    assert kept_scores == [0.2, 0.6]
    assert all(s <= cutoff for s in kept_scores)

    rec = PairRecord(
        query="q",
        positive="p",
        negatives=negs,
        neg_scores=scores,
        pos_score=0.9,
        teacher_negs=[[1.0], [2.0], [3.0]],
        reranker_negs=[0.1, 0.2, 0.3],
    )
    filtered = filter_record_false_negatives([rec])[0]
    assert filtered.negatives == ["easy neg", "hard neg"]
    assert filtered.teacher_negs == [[1.0], [3.0]]
    assert filtered.reranker_negs == [0.1, 0.3]

    # Short optional teacher/reranker lists stay positionally aligned with
    # the kept negatives (missing entries become None rather than shifting).
    partial = PairRecord(
        query="q",
        positive="p",
        negatives=negs,
        neg_scores=scores,
        pos_score=0.9,
        teacher_negs=[[1.0]],
        reranker_negs=[0.1],
    )
    kept_partial = filter_record_false_negatives([partial])[0]
    assert kept_partial.negatives == ["easy neg", "hard neg"]
    assert kept_partial.teacher_negs == [[1.0], None]
    assert kept_partial.reranker_negs == [0.1, None]


def test_stratified_batches_mix_strata():
    recs = []
    for i in range(30):
        domain = ["web", "news", "code"][i % 3]
        language = ["en", "fr"][i % 2]
        recs.append(
            PairRecord(
                query=f"q{i}", positive=f"p{i}", domain=domain, language=language
            )
        )
    batches = make_stratified_batches(recs, 6, seed=3, epoch=1)
    assert sum(len(b) for b in batches) == 30
    assert all(len(b) == 6 for b in batches[:-1])
    for batch in batches[:4]:
        assert len({r.domain for r in batch}) >= 2
        assert len({r.language for r in batch}) == 2


def test_encode_texts_shapes_and_task_mask():
    cfg = get_config("tiny")
    tok = ByteBPETokenizer.train(
        ["hello world", "another document"], vocab_size=cfg.vocab_size, min_frequency=1
    )
    enc = encode_texts(
        ["hello", "another document"],
        tok,
        task="query",
        max_length=16,
        hash_buckets=cfg.hash_buckets,
        hash_seed=cfg.hash_seed,
    )
    assert len(enc["input_ids"]) == 2
    assert enc["pool_mask"][0][0] == 0
    assert enc["hash_feats"] and isinstance(enc["hash_feats"][0], dict)


def test_random_sampling_reproducible():
    recs = [
        PairRecord(query=f"q{i}", positive=f"p{i}", negatives=[f"n{i}"])
        for i in range(5)
    ]
    b1 = make_stratified_batches(recs, 2, seed=7, epoch=0)
    b2 = make_stratified_batches(recs, 2, seed=7, epoch=0)
    assert [[r.query for r in b] for b in b1] == [[r.query for r in b] for b in b2]
