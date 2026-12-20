"""Data pipeline for Kanikonna training (DESIGN.md §9.1–§9.3, §10).

Pure-Python (no torch/numpy) so cleaning, deduplication, license filtering and
batch construction can run anywhere.  The trainer converts the tokenized batch
dicts to tensors.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from .config import TASK_TOKENS
from .sparse import char_ngram_hashes
from .tokenizer import ByteBPETokenizer

# ---------------------------------------------------------------------------
# License policy (DESIGN.md §10: permissive / cleared only)
# ---------------------------------------------------------------------------
ALLOWED_LICENSES = {
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc0-1.0",
    "public-domain",
    "enterprise-cleared",
}
DISALLOWED_LICENSES = {
    "cc-by-nc-4.0",
    "cc-by-nc-sa-4.0",
    "cc-by-nd-4.0",
    "cc-by-nc-nd-4.0",
    "gpl-2.0",
    "gpl-3.0",
    "agpl-3.0",
    "proprietary",
}

_WS_RE = re.compile(r"\s+")


@dataclass
class PairRecord:
    """One query/positive/hard-negatives training example."""

    query: str
    positive: str
    negatives: List[str] = field(default_factory=list)
    source: str = ""
    language: str = "en"
    domain: str = "web"
    task: str = "retrieval"
    license: str = ""
    example_id: str = ""
    # Optional cached teacher vectors and cross-encoder logits (S1/S2)
    teacher_q: Optional[List[float]] = None
    teacher_pos: Optional[List[float]] = None
    teacher_negs: List[Optional[List[float]]] = field(default_factory=list)
    reranker_pos: Optional[float] = None
    reranker_negs: List[Optional[float]] = field(default_factory=list)
    # Optional per-negative teacher similarity for positive-aware filtering
    neg_scores: List[float] = field(default_factory=list)
    pos_score: Optional[float] = None

    def stratum(self, keys: Sequence[str] = ("domain", "language", "task")) -> Tuple[str, ...]:
        return tuple(str(getattr(self, k, "")) for k in keys)


# --------------------------------------------------------------------------- I/O
def _record_from_dict(obj: Dict[str, Any]) -> PairRecord:
    positives = obj.get("positive", obj.get("document", obj.get("pos", "")))
    negatives = obj.get("negatives", obj.get("neg", [])) or []
    if isinstance(negatives, str):
        negatives = [negatives]
    return PairRecord(
        query=str(obj.get("query", obj.get("q", ""))),
        positive=str(positives),
        negatives=[str(x) for x in negatives],
        source=str(obj.get("source", "")),
        language=str(obj.get("language", obj.get("lang", "en"))),
        domain=str(obj.get("domain", "web")),
        task=str(obj.get("task", "retrieval")),
        license=str(obj.get("license", "")),
        example_id=str(obj.get("id", obj.get("example_id", ""))),
        teacher_q=obj.get("teacher_q", obj.get("teacher_query")),
        teacher_pos=obj.get("teacher_pos", obj.get("teacher_positive")),
        teacher_negs=obj.get("teacher_negs", obj.get("teacher_negatives", [])) or [],
        reranker_pos=obj.get("reranker_pos", obj.get("r_pos")),
        reranker_negs=obj.get("reranker_negs", obj.get("r_neg", [])) or [],
        neg_scores=[float(x) for x in (obj.get("neg_scores", []) or [])],
        pos_score=obj.get("pos_score"),
    )


def iter_jsonl(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc


def load_records(
    path: Union[str, Path],
    *,
    filter_licenses: bool = True,
    allowed_licenses: Optional[Iterable[str]] = None,
    max_records: Optional[int] = None,
) -> List[PairRecord]:
    if max_records is not None and int(max_records) <= 0:
        return []
    allowed = (
        set(ALLOWED_LICENSES)
        if allowed_licenses is None
        else {x.lower() for x in allowed_licenses}
    )
    records: List[PairRecord] = []
    for obj in iter_jsonl(path):
        rec = _record_from_dict(obj)
        if filter_licenses:
            lic = rec.license.strip().lower()
            if lic in DISALLOWED_LICENSES:
                continue
            if lic not in allowed:
                continue
        if not rec.query or not rec.positive:
            continue
        records.append(rec)
        if max_records is not None and len(records) >= max_records:
            break
    return records


def save_records(records: Iterable[PairRecord], path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            obj: Dict[str, Any] = {
                "id": r.example_id,
                "query": r.query,
                "positive": r.positive,
                "negatives": r.negatives,
                "source": r.source,
                "language": r.language,
                "domain": r.domain,
                "task": r.task,
                "license": r.license,
            }
            if r.teacher_q is not None:
                obj["teacher_q"] = r.teacher_q
            if r.teacher_pos is not None:
                obj["teacher_pos"] = r.teacher_pos
            if r.teacher_negs:
                obj["teacher_negs"] = r.teacher_negs
            if r.reranker_pos is not None:
                obj["reranker_pos"] = r.reranker_pos
            if r.reranker_negs:
                obj["reranker_negs"] = r.reranker_negs
            if r.neg_scores:
                obj["neg_scores"] = r.neg_scores
            if r.pos_score is not None:
                obj["pos_score"] = r.pos_score
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------- dedup
def normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return _WS_RE.sub(" ", text).strip()


def text_fingerprint(text: str) -> str:
    return hashlib.sha1(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def pair_fingerprint(query: str, positive: str) -> str:
    payload = normalize_for_dedup(query) + "\x00" + normalize_for_dedup(positive)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def deduplicate_records(
    records: Iterable[PairRecord],
    seen: Optional[set] = None,
) -> List[PairRecord]:
    seen = set() if seen is None else seen
    out: List[PairRecord] = []
    for rec in records:
        key = pair_fingerprint(rec.query, rec.positive)
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


class MinHasher:
    """Small deterministic MinHash for near-duplicate/eval contamination checks."""

    _PRIME = (1 << 61) - 1

    def __init__(self, num_hashes: int = 32, shingle_size: int = 5, seed: int = 17):
        if int(num_hashes) <= 0:
            raise ValueError("num_hashes must be positive")
        if int(shingle_size) <= 0:
            raise ValueError("shingle_size must be positive")
        self.num_hashes = int(num_hashes)
        self.shingle_size = int(shingle_size)
        rng = random.Random(seed)
        self._a = [rng.randrange(1, self._PRIME) for _ in range(self.num_hashes)]
        self._b = [rng.randrange(0, self._PRIME) for _ in range(self.num_hashes)]

    @staticmethod
    def _token_hash(shingle: str) -> int:
        digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % MinHasher._PRIME

    def signature(self, text: str) -> Tuple[int, ...]:
        tokens = normalize_for_dedup(text).split()
        if not tokens:
            return tuple(0 for _ in range(self.num_hashes))
        size = self.shingle_size
        if len(tokens) < size:
            shingles = [" ".join(tokens)]
        else:
            shingles = [" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)]
        hashes = {self._token_hash(s) for s in shingles}
        return tuple(
            min((a * h + b) % self._PRIME for h in hashes)
            for a, b in zip(self._a, self._b)
        )

    @staticmethod
    def estimate_jaccard(sig_a: Tuple[int, ...], sig_b: Tuple[int, ...]) -> float:
        if not sig_a or len(sig_a) != len(sig_b):
            return 0.0
        matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
        return matches / len(sig_a)


def filter_contamination(
    records: Iterable[PairRecord],
    eval_texts: Iterable[str],
    *,
    threshold: float = 0.8,
    num_hashes: int = 32,
    shingle_size: int = 5,
) -> List[PairRecord]:
    """Drop records whose query or positive exactly/nearly matches eval text."""
    eval_texts = list(eval_texts)
    if not eval_texts:
        return list(records)
    exact = {normalize_for_dedup(t) for t in eval_texts}
    hasher = MinHasher(num_hashes=num_hashes, shingle_size=shingle_size)
    eval_sigs = [hasher.signature(t) for t in eval_texts]
    out: List[PairRecord] = []
    for rec in records:
        contaminated = False
        for text in (rec.query, rec.positive):
            if normalize_for_dedup(text) in exact:
                contaminated = True
                break
            sig = hasher.signature(text)
            if any(hasher.estimate_jaccard(sig, es) >= threshold for es in eval_sigs):
                contaminated = True
                break
        if not contaminated:
            out.append(rec)
    return out


# ------------------------------------------------------ false-negative filter
def filter_negatives_by_scores(
    negatives: Sequence[str],
    neg_scores: Sequence[float],
    positive_score: float,
    threshold: float = 0.95,
    extra_margin: float = 0.0,
) -> Tuple[List[str], List[float]]:
    """NV-Retriever positive-aware FN filter.

    Drops a negative if ``cos(q, d-) > threshold * cos(q, d+) + extra_margin``.
    """
    if len(negatives) != len(neg_scores):
        raise ValueError("negatives and neg_scores must align")
    cutoff = threshold * float(positive_score) + float(extra_margin)
    kept_neg: List[str] = []
    kept_scores: List[float] = []
    for neg, score in zip(negatives, neg_scores):
        if float(score) <= cutoff:
            kept_neg.append(neg)
            kept_scores.append(float(score))
    return kept_neg, kept_scores


def filter_record_false_negatives(
    records: Iterable[PairRecord],
    threshold: float = 0.95,
    extra_margin: float = 0.0,
) -> List[PairRecord]:
    """Apply positive-aware filtering to records that carry `neg_scores`."""
    out: List[PairRecord] = []
    for rec in records:
        if rec.pos_score is not None and rec.neg_scores:
            if len(rec.negatives) != len(rec.neg_scores):
                raise ValueError(
                    "PairRecord negatives and neg_scores must have equal length"
                )
            cutoff = threshold * float(rec.pos_score) + float(extra_margin)
            kept_idx = [
                i for i, score in enumerate(rec.neg_scores)
                if float(score) <= cutoff
            ]
            neg_kept = [rec.negatives[i] for i in kept_idx]
            scores_kept = [float(rec.neg_scores[i]) for i in kept_idx]
            # Preserve positional alignment with the kept negatives even if
            # the optional teacher/reranker lists were shorter.
            teacher_negs = [
                rec.teacher_negs[i] if i < len(rec.teacher_negs) else None
                for i in kept_idx
            ]
            reranker_negs = [
                rec.reranker_negs[i] if i < len(rec.reranker_negs) else None
                for i in kept_idx
            ]
            rec = PairRecord(
                **{
                    **rec.__dict__,
                    "negatives": neg_kept,
                    "neg_scores": scores_kept,
                    "teacher_negs": teacher_negs,
                    "reranker_negs": reranker_negs,
                }
            )
        out.append(rec)
    return out


# ----------------------------------------------------------- stratified batching
def make_stratified_batches(
    records: Sequence[PairRecord],
    batch_size: int,
    *,
    seed: int = 0,
    epoch: int = 0,
    keys: Sequence[str] = ("domain", "language", "task"),
    shuffle: bool = True,
    drop_last: bool = False,
) -> List[List[PairRecord]]:
    """Deal records round-robin across strata so every batch mixes sources."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rng = random.Random(int(seed) + 1000003 * int(epoch))
    groups: Dict[Tuple[str, ...], List[PairRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.stratum(keys)].append(rec)
    pools: Dict[Tuple[str, ...], List[PairRecord]] = {}
    for key, group in groups.items():
        if shuffle:
            rng.shuffle(group)
        pools[key] = list(group)
    strata = list(pools.keys())
    if shuffle:
        rng.shuffle(strata)

    batches: List[List[PairRecord]] = []
    batch: List[PairRecord] = []
    active = [s for s in strata if pools[s]]
    while active:
        next_active: List[Tuple[str, ...]] = []
        for stratum in active:
            pool = pools[stratum]
            if not pool:
                continue
            batch.append(pool.pop())
            if len(batch) >= batch_size:
                batches.append(batch)
                batch = []
            if pool:
                next_active.append(stratum)
        active = next_active
    if batch and not drop_last:
        batches.append(batch)
    return batches


class StratifiedBatchSampler:
    """Iterable yielding stratified batches for a requested number of epochs."""

    def __init__(
        self,
        records: Sequence[PairRecord],
        batch_size: int,
        *,
        seed: int = 0,
        epochs: int = 1,
        keys: Sequence[str] = ("domain", "language", "task"),
        shuffle: bool = True,
        drop_last: bool = False,
    ):
        self.records = list(records)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.keys = tuple(keys)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

    def batches_for_epoch(self, epoch: int) -> List[List[PairRecord]]:
        return make_stratified_batches(
            self.records,
            self.batch_size,
            seed=self.seed,
            epoch=epoch,
            keys=self.keys,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
        )

    def __iter__(self) -> Iterator[List[PairRecord]]:
        for epoch in range(self.epochs):
            yield from self.batches_for_epoch(epoch)

    def __len__(self) -> int:
        if not self.records:
            return 0
        if self.drop_last:
            per_epoch = len(self.records) // self.batch_size
        else:
            per_epoch = (len(self.records) + self.batch_size - 1) // self.batch_size
        return per_epoch * self.epochs


# ------------------------------------------------------------------ collation
def task_tokens_for_sides(task: str) -> Tuple[str, str]:
    """Map a PairRecord task name to the (query-side, document-side) tasks.

    Retrieval uses the ``query`` / ``document`` task tokens; symmetric tasks
    (STS, classification, clustering) and code use their own learned token on
    both sides.  Unknown names fall back to query/document.
    """
    t = (task or "retrieval").strip().lower()
    if t in ("sts", "similarity", "semantic_similarity"):
        return ("sts", "sts")
    if t in ("classification", "classify"):
        return ("classification", "classification")
    if t in ("clustering", "cluster"):
        return ("clustering", "clustering")
    if t in ("code", "code_retrieval", "code_search"):
        return ("code", "code")
    if t in ("query", "retrieval", "document", "web", ""):
        return ("query", "document")
    if t in TASK_TOKENS:
        return (t, t)
    return ("query", "document")


def encode_texts(
    texts: Sequence[str],
    tokenizer: ByteBPETokenizer,
    *,
    task: Optional[str] = None,
    tasks: Optional[Sequence[Optional[str]]] = None,
    max_length: int,
    hash_buckets: int = 131072,
    hash_seed: int = 0x4B4F4E4E,
) -> Dict[str, Any]:
    """Tokenize texts and precompute hash-feature dictionaries.

    Provide either one ``task`` for the whole batch or a per-item ``tasks``
    list (None means no task token for that item).  Returns Python lists/dicts
    ready for the trainer's tensor builder or pure Python inspection/tests.
    """
    if tasks is not None and task is not None:
        raise ValueError("pass either task or tasks, not both")
    if tasks is None:
        tasks = [task] * len(texts)
    if len(tasks) != len(texts):
        raise ValueError("tasks must align with texts")
    input_ids, attention_mask, pool_mask = tokenizer.encode_batch_tasks(
        texts, list(tasks), max_length=max_length
    )
    sparse_feats = [
        char_ngram_hashes(text, hash_buckets, hash_seed) for text in texts
    ]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pool_mask": pool_mask,
        "hash_feats": sparse_feats,
    }


def select_hard_negatives(
    record: PairRecord, k: int, rng: Optional[random.Random] = None
) -> List[str]:
    if k <= 0 or not record.negatives:
        return []
    if len(record.negatives) <= k:
        return list(record.negatives)
    if rng is None:
        return list(record.negatives[:k])
    return rng.sample(record.negatives, k)


def task_is_valid(task: str) -> bool:
    return task in TASK_TOKENS
