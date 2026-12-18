#!/usr/bin/env python3
"""Offline teacher scoring pipeline (DESIGN.md §8, §9.2).

Runs on a GPU machine with `sentence-transformers` installed; this script is
not imported by the core package and is never part of production inference.

It annotates each JSONL record with:
  * `teacher_q` / `teacher_pos` / `teacher_negs` vectors (if --keep-vectors)
  * `pos_score` / `neg_scores` cosine similarities from the teacher
  * `reranker_pos` / `reranker_negs` logits (if --reranker-model is given)
  * drops/marks false negatives via the 0.95 * positive filter
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from konna_embed.data import _record_from_dict, iter_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model-id", required=True, help="teacher embedding model HF id")
    p.add_argument("--reranker-model", default=None, help="optional cross-encoder HF id")
    p.add_argument("--query-prompt", default="Instruct: Retrieve relevant passages\nQuery: ")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--keep-vectors", action="store_true")
    p.add_argument("--filter-false-negatives", action="store_true")
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--max-records", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
    except ImportError as exc:  # pragma: no cover - GPU environment only
        raise SystemExit(
            "Install sentence-transformers (and torch) on the GPU machine: "
            "pip install sentence-transformers\n" + str(exc)
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    embedder = SentenceTransformer(args.model_id, device=device)
    reranker = (
        CrossEncoder(args.reranker_model, device=device)
        if args.reranker_model
        else None
    )

    import json

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.max_records is not None and args.max_records < 0:
        raise SystemExit("--max-records must be non-negative")
    if not (0.0 <= args.threshold <= 1.0):
        raise SystemExit("--threshold must be in [0, 1]")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as out:
        if args.max_records == 0:
            print(f"[score_teachers] done: 0 records -> {args.output}")
            return
        for raw in iter_jsonl(args.input):
            rec = _record_from_dict(raw)
            if not rec.query or not rec.positive:
                continue
            negs = rec.negatives
            texts = [rec.positive] + negs
            # Embed query + docs in one batched call for this record; records
            # are streamed so memory stays bounded for large corpora.
            q_text = args.query_prompt + rec.query
            q_vec = embedder.encode(
                [q_text],
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=False,
            )[0]
            d_vecs = embedder.encode(
                texts,
                batch_size=args.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=False,
            )
            pos_score = float(q_vec @ d_vecs[0])
            neg_scores = [float(q_vec @ dv) for dv in d_vecs[1:]]

            kept_negs = negs
            kept_neg_scores = neg_scores
            kept_neg_vecs = list(d_vecs[1:]) if args.keep_vectors else []
            if args.filter_false_negatives:
                cutoff = args.threshold * pos_score
                kept_idx = [i for i, s in enumerate(neg_scores) if s <= cutoff]
                kept_negs = [negs[i] for i in kept_idx]
                kept_neg_scores = [neg_scores[i] for i in kept_idx]
                kept_neg_vecs = [d_vecs[i + 1] for i in kept_idx]

            obj = dict(raw)
            obj["query"] = rec.query
            obj["positive"] = rec.positive
            obj["negatives"] = kept_negs
            obj["pos_score"] = pos_score
            obj["neg_scores"] = kept_neg_scores
            if args.keep_vectors:
                obj["teacher_q"] = q_vec.tolist()
                obj["teacher_pos"] = d_vecs[0].tolist()
                obj["teacher_negs"] = [v.tolist() for v in kept_neg_vecs]
            else:
                for stale in (
                    "teacher_q",
                    "teacher_pos",
                    "teacher_negs",
                    "teacher_query",
                    "teacher_positive",
                    "teacher_negatives",
                ):
                    obj.pop(stale, None)
            if reranker is not None:
                pairs = [(rec.query, rec.positive)] + [
                    (rec.query, n) for n in kept_negs
                ]
                logits = reranker.predict(pairs, batch_size=args.batch_size)
                if not isinstance(logits, (list, tuple)):
                    if hasattr(logits, "tolist"):
                        logits = logits.tolist()
                    else:
                        logits = [logits]
                obj["reranker_pos"] = float(logits[0])
                obj["reranker_negs"] = [float(x) for x in logits[1:]]
            else:
                obj.pop("reranker_pos", None)
                obj.pop("reranker_negs", None)
                obj.pop("r_pos", None)
                obj.pop("r_neg", None)
            out.write(json.dumps(obj, ensure_ascii=False) + "\n")
            count += 1
            if args.max_records is not None and count >= args.max_records:
                break
            if count % 1000 == 0:
                print(f"[score_teachers] wrote {count} records", flush=True)
    print(f"[score_teachers] done: {count} records -> {args.output}")


if __name__ == "__main__":
    main()
