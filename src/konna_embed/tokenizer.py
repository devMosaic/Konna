"""Byte-level BPE tokenizer for Kanikonna (DESIGN.md §7.2, §11.4).

Token id layout:
    0..3   <pad>, <bos>, <eos>, <unk>
    4..9   learned task tokens: query, document, clustering, classification, sts, code
    10..265 raw byte tokens (byte value 0..255 -> 10 + byte)
    266+   BPE merges, assigned consecutively in merge-rank order

Byte fallback is total: any UTF-8 string can be encoded.  Pretokenization splits
on whitespace runs + non-whitespace runs; merges never cross chunk boundaries.
"""
from __future__ import annotations

import heapq
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .config import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    FIRST_MERGE_ID,
    NUM_SPECIAL_TOKENS,
    PAD_ID,
    TASK_TOKEN_IDS,
    TASK_TOKENS,
    UNK_ID,
)

_PRETOKEN_RE = re.compile(r"\s*\S+|\s+", re.UNICODE)
_SPECIAL_IDS = set(range(NUM_SPECIAL_TOKENS))


class ByteBPETokenizer:
    """GPT-2-style byte BPE with raw byte tokens and byte fallback."""

    def __init__(self, vocab_size: int = 24576, hash_seed: int = 0x4B4F4E4E):
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError(
                f"vocab_size must be >= {FIRST_MERGE_ID} "
                "(specials + 256 byte tokens)"
            )
        self.vocab_size = int(vocab_size)
        self.hash_seed = int(hash_seed)
        # rank -> (left_id, right_id, new_id)
        self.merges: List[Tuple[int, int, int]] = []
        # (left_id, right_id) -> (rank, new_id)
        self._pair_to_merge: Dict[Tuple[int, int], Tuple[int, int]] = {}
        # token id -> raw bytes (for byte ids and merged ids)
        self._id_to_bytes: Dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }

    # ------------------------------------------------------------------ props
    @property
    def n_merges(self) -> int:
        return len(self.merges)

    @property
    def byte_offset(self) -> int:
        return BYTE_OFFSET

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    def task_token_id(self, task: str) -> int:
        key = task.lower()
        if key not in TASK_TOKEN_IDS:
            raise KeyError(f"unknown task '{task}'; expected one of {TASK_TOKENS}")
        return TASK_TOKEN_IDS[key]

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def normalize(text: str) -> str:
        """NFC normalization only; case and whitespace are preserved."""
        return unicodedata.normalize("NFC", text)

    @classmethod
    def _chunks(cls, text: str) -> List[str]:
        norm = cls.normalize(text)
        if not norm:
            return []
        return _PRETOKEN_RE.findall(norm)

    def _bpe_chunk(self, chunk_bytes: bytes) -> List[int]:
        ids = [BYTE_OFFSET + b for b in chunk_bytes]
        if len(ids) < 2 or not self._pair_to_merge:
            return ids
        while len(ids) >= 2:
            best_pair: Optional[Tuple[int, int]] = None
            best_rank = None
            best_new_id = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                found = self._pair_to_merge.get(pair)
                if found is None:
                    continue
                rank, new_id = found
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_pair = pair
                    best_new_id = new_id
            if best_pair is None:
                break
            a, b = best_pair
            new_id = best_new_id
            out: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text: str, task: Optional[str] = None) -> List[int]:
        """Encode text into token ids.

        If ``task`` is given, its learned task token id is prepended (and still
        returned in the id list; use ``encode_batch`` to obtain pool masks that
        exclude it).
        """
        ids: List[int] = []
        if task is not None:
            ids.append(self.task_token_id(task))
        for chunk in self._chunks(text):
            ids.extend(self._bpe_chunk(chunk.encode("utf-8")))
        return ids

    def decode_bytes(self, ids: Iterable[int], skip_special_tokens: bool = True) -> bytes:
        parts: List[bytes] = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in _SPECIAL_IDS:
                # Specials have no byte representation; skipped in either mode.
                continue
            token_bytes = self._id_to_bytes.get(token_id)
            if token_bytes is None:
                # Unknown id from a truncated/foreign sequence: use U+FFFD.
                parts.append("\ufffd".encode("utf-8"))
            else:
                parts.append(token_bytes)
        return b"".join(parts)

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        raw = self.decode_bytes(ids, skip_special_tokens=skip_special_tokens)
        return raw.decode("utf-8", errors="replace")

    def encode_batch_tasks(
        self,
        texts: Sequence[str],
        tasks: Sequence[Optional[str]],
        max_length: Optional[int] = None,
    ) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
        """Encode a batch where each text may carry a different (or no) task."""
        texts = list(texts)
        tasks = list(tasks)
        if len(texts) != len(tasks):
            raise ValueError("texts and tasks must have equal length")
        if max_length is not None and max_length <= 0:
            raise ValueError("max_length must be positive when provided")
        all_ids: List[List[int]] = []
        row_task_ids: List[Optional[int]] = []
        for text, task in zip(texts, tasks):
            task_id = self.task_token_id(task) if task is not None else None
            ids = self.encode(text, task=task)
            if max_length is not None:
                ids = ids[:max_length]
            all_ids.append(ids)
            row_task_ids.append(task_id)

        max_len = max((len(x) for x in all_ids), default=0)
        if max_len == 0:
            return [[] for _ in texts], [[] for _ in texts], [[] for _ in texts]

        input_ids: List[List[int]] = []
        attention_mask: List[List[int]] = []
        pool_mask: List[List[int]] = []
        for ids, task_id in zip(all_ids, row_task_ids):
            pad = max_len - len(ids)
            input_ids.append(ids + [PAD_ID] * pad)
            attn = [1] * len(ids) + [0] * pad
            attention_mask.append(attn)
            pool = list(attn)
            if task_id is not None and len(pool) > 0 and ids and ids[0] == task_id:
                pool[0] = 0
            pool_mask.append(pool)
        return input_ids, attention_mask, pool_mask

    def encode_batch(
        self,
        texts: Sequence[str],
        task: Optional[str] = None,
        max_length: Optional[int] = None,
    ) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
        """Encode a batch into padded ids, attention-mask and pool-mask.

        The task token (if any) is at position 0 and is masked out of pooling
        (pool_mask=0) while still attending to the content tokens.
        Returns ``(input_ids, attention_mask, pool_mask)`` as nested lists.
        """
        if max_length is not None and max_length <= 0:
            raise ValueError("max_length must be positive when provided")
        if task is not None:
            self.task_token_id(task)  # validate even when texts is empty
        texts = list(texts)
        return self.encode_batch_tasks(texts, [task] * len(texts), max_length)

    # -------------------------------------------------------------- training
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 24576,
        hash_seed: int = 0x4B4F4E4E,
        min_frequency: int = 2,
        verbose: bool = False,
    ) -> "ByteBPETokenizer":
        """Learn byte-BPE merges on ``texts`` up to ``vocab_size`` total ids."""
        tokenizer = cls(vocab_size=vocab_size, hash_seed=hash_seed)
        max_merges = tokenizer.vocab_size - FIRST_MERGE_ID

        # Count pretokenized chunks (as UTF-8 byte strings).
        chunk_counts: Counter = Counter()
        for text in texts:
            for chunk in cls._chunks(text):
                chunk_counts[chunk.encode("utf-8")] += 1

        chunks = list(chunk_counts.keys())
        frequencies = [chunk_counts[c] for c in chunks]
        chunk_ids: List[List[int]] = [
            [BYTE_OFFSET + b for b in chunk] for chunk in chunks
        ]

        # Incremental pair statistics: each merge only touches chunks that
        # contain the chosen pair, so training scales with the affected
        # occurrences instead of rescanning the whole corpus every merge.
        pair_counts: Dict[Tuple[int, int], int] = {}
        pair_chunks: Dict[Tuple[int, int], set] = {}
        for idx, (ids, freq) in enumerate(zip(chunk_ids, frequencies)):
            if len(ids) < 2:
                continue
            for a, b in zip(ids, ids[1:]):
                pair = (a, b)
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                chunks_with_pair = pair_chunks.get(pair)
                if chunks_with_pair is None:
                    pair_chunks[pair] = {idx}
                else:
                    chunks_with_pair.add(idx)

        # Max-heap via (-count, a, b); deterministic tie-break is smallest pair.
        heap: List[Tuple[int, int, int]] = [
            (-count, pair[0], pair[1])
            for pair, count in pair_counts.items()
            if count > 0
        ]
        heapq.heapify(heap)

        for step in range(max_merges):
            while heap:
                neg_count, a, b = heap[0]
                current = pair_counts.get((a, b), 0)
                if current > 0 and current == -neg_count:
                    break
                heapq.heappop(heap)
            if not heap:
                break
            neg_count, a, b = heapq.heappop(heap)
            best_pair = (a, b)
            best_count = -neg_count
            if best_count < min_frequency:
                break

            new_id = FIRST_MERGE_ID + step
            tokenizer.merges.append((a, b, new_id))
            tokenizer._pair_to_merge[best_pair] = (step, new_id)
            tokenizer._id_to_bytes[new_id] = (
                tokenizer._id_to_bytes[a] + tokenizer._id_to_bytes[b]
            )

            affected = list(pair_chunks.get(best_pair, ()))
            touched: set = set()
            for idx in affected:
                ids = chunk_ids[idx]
                freq = frequencies[idx]
                # Remove this chunk's old pair contributions.
                for p_a, p_b in zip(ids, ids[1:]):
                    pair = (p_a, p_b)
                    touched.add(pair)
                    new_count = pair_counts.get(pair, 0) - freq
                    if new_count > 0:
                        pair_counts[pair] = new_count
                    else:
                        pair_counts.pop(pair, None)
                    members = pair_chunks.get(pair)
                    if members is not None:
                        members.discard(idx)
                        if not members:
                            pair_chunks.pop(pair, None)

                # Apply the merge left-to-right across the whole chunk.
                out: List[int] = []
                i = 0
                n = len(ids)
                while i < n:
                    if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(ids[i])
                        i += 1
                chunk_ids[idx] = out

                # Add the chunk's new pair contributions.
                for p_a, p_b in zip(out, out[1:]):
                    pair = (p_a, p_b)
                    touched.add(pair)
                    pair_counts[pair] = pair_counts.get(pair, 0) + freq
                    members = pair_chunks.get(pair)
                    if members is None:
                        pair_chunks[pair] = {idx}
                    else:
                        members.add(idx)

            for pair in touched:
                count = pair_counts.get(pair, 0)
                if count > 0:
                    heapq.heappush(heap, (-count, pair[0], pair[1]))

            if verbose and (step + 1) % 500 == 0:
                print(f"[bpe] {step + 1}/{max_merges} merges, last count={best_count}")

        return tokenizer

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "konna-byte-bpe",
            "version": 1,
            "vocab_size": self.vocab_size,
            "hash_seed": self.hash_seed,
            "n_merges": len(self.merges),
            "merges": [list(m) for m in self.merges],
        }

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ByteBPETokenizer":
        if data.get("format") != "konna-byte-bpe":
            raise ValueError("not a konna byte-BPE tokenizer file")
        tok = cls(
            vocab_size=int(data["vocab_size"]),
            hash_seed=int(data.get("hash_seed", 0x4B4F4E4E)),
        )
        merges = data.get("merges", [])
        if not isinstance(merges, list):
            raise ValueError("tokenizer merges must be a list")
        if len(merges) > tok.vocab_size - FIRST_MERGE_ID:
            raise ValueError(
                f"tokenizer has {len(merges)} merges but vocab_size "
                f"{tok.vocab_size} allows at most "
                f"{tok.vocab_size - FIRST_MERGE_ID}"
            )
        if "n_merges" in data and int(data["n_merges"]) != len(merges):
            raise ValueError(
                f"tokenizer n_merges={data['n_merges']} != {len(merges)} entries"
            )
        for rank, entry in enumerate(merges):
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                raise ValueError(f"invalid merge entry at rank {rank}: {entry!r}")
            a, b, new_id = int(entry[0]), int(entry[1]), int(entry[2])
            expected_id = FIRST_MERGE_ID + rank
            if new_id != expected_id:
                raise ValueError(
                    f"merge rank {rank} has id {new_id}; expected {expected_id}"
                )
            if a not in tok._id_to_bytes or b not in tok._id_to_bytes:
                raise ValueError(
                    f"merge rank {rank} references unknown token pair {(a, b)}"
                )
            if not (0 <= a < new_id and 0 <= b < new_id):
                raise ValueError(
                    f"merge rank {rank} references non-earlier ids {(a, b)}"
                )
            if (a, b) in tok._pair_to_merge:
                raise ValueError(
                    f"duplicate merge pair {(a, b)} at rank {rank}"
                )
            if new_id >= tok.vocab_size:
                raise ValueError(
                    f"merge id {new_id} exceeds vocab_size {tok.vocab_size}"
                )
            tok.merges.append((a, b, new_id))
            tok._pair_to_merge[(a, b)] = (rank, new_id)
            tok._id_to_bytes[new_id] = (
                tok._id_to_bytes[a] + tok._id_to_bytes[b]
            )
        return tok

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ByteBPETokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
