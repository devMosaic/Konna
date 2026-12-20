#!/usr/bin/env python3
"""Evaluate a checkpoint on a JSONL retrieval set (nDCG/MRR/Recall at k)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from konna_embed.config import KonnaConfig  # noqa: E402
from konna_embed.data import iter_jsonl  # noqa: E402
from konna_embed.evaluate import (  # noqa: E402
    encode_dense,
    evaluate_model_retrieval,
    evaluate_ranking,
)
from konna_embed.model import KonnaModel  # noqa: E402
from konna_embed.tokenizer import ByteBPETokenizer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument(
        "--dataset",
        required=True,
        help="JSONL with fields query, corpus (list[str]) or passages, qrels [list[int]]",
    )
    p.add_argument("--topk", default="1,5,10")
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--qat-modes", default="none,int8,binary")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--weight-qat",
        choices=["none", "int8", "int4_group128"],
        default="none",
        help="weight fake-quant mode for checking deployed integer weights",
    )
    p.add_argument(
        "--corpus-mode",
        choices=["per-record", "global"],
        default="per-record",
        help=(
            "per-record treats each line's passages as that query's corpus "
            "(qrels index into them); global pools all passages across lines"
        ),
    )
    args = p.parse_args()

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    topk = tuple(int(x) for x in args.topk.split(",") if x.strip())
    if not topk or any(k <= 0 for k in topk):
        raise SystemExit("--topk must be a non-empty list of positive ints")
    modes = [m.strip() for m in args.qat_modes.split(",") if m.strip()]
    if not modes or any(m not in ("none", "int8", "binary") for m in modes):
        raise SystemExit("--qat-modes must be none,int8,binary")
    if args.dim is not None and args.dim <= 0:
        raise SystemExit("--dim must be positive when provided")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = KonnaConfig.from_dict(ckpt["konna_config"])
    model = KonnaModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.set_weight_qat_mode(args.weight_qat)
    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    if tokenizer.n_merges > cfg.n_merges:
        raise SystemExit(
            f"tokenizer has {tokenizer.n_merges} merges; model vocab allows "
            f"{cfg.n_merges}"
        )

    records = []
    for obj in iter_jsonl(args.dataset):
        if "query" not in obj or "qrels" not in obj:
            continue
        passages = obj.get("corpus", obj.get("passages", []))
        if not passages:
            continue
        local_qrels = {int(i) for i in obj["qrels"]}
        if any(i < 0 or i >= len(passages) for i in local_qrels):
            raise SystemExit(
                f"qrels index out of range for query {obj['query']!r} "
                f"(passage count {len(passages)})"
            )
        records.append(
            (str(obj["query"]), [str(x) for x in passages], local_qrels)
        )

    if not records:
        raise SystemExit("no evaluation records found")

    device = None if args.device == "auto" else torch.device(args.device)

    if args.corpus_mode == "global":
        queries: List[str] = []
        corpus: List[str] = []
        qrels: List[Set[int]] = []
        for query, passages, local_qrels in records:
            offset = len(corpus)
            queries.append(query)
            corpus.extend(passages)
            qrels.append({offset + i for i in local_qrels})
        results = evaluate_model_retrieval(
            model,
            tokenizer,
            queries,
            corpus,
            qrels,
            topk=topk,
            batch_size=args.batch_size,
            dim=args.dim,
            qat_modes=modes,
            device=device,
        )
    else:
        # Each JSONL line carries the candidate corpus for its own query, so
        # passages from other lines must not act as distractors.  Encode all
        # queries and passages in batches, then score each record separately.
        queries = [query for query, _passages, _qrels in records]
        all_passages: List[str] = []
        spans: List[Tuple[int, int]] = []
        for _query, passages, _qrels in records:
            start = len(all_passages)
            all_passages.extend(passages)
            spans.append((start, len(all_passages)))
        n = len(records)
        results = {}
        for mode in modes:
            q_vecs = encode_dense(
                model,
                tokenizer,
                queries,
                task="query",
                batch_size=args.batch_size,
                qat_mode=mode,
                dim=args.dim,
                device=device,
            )
            d_vecs = encode_dense(
                model,
                tokenizer,
                all_passages,
                task="document",
                batch_size=args.batch_size,
                qat_mode=mode,
                dim=args.dim,
                device=device,
            )
            bucket: Dict[str, float] = {}
            for idx, (_query, _passages, local_qrels) in enumerate(records):
                start, end = spans[idx]
                res = evaluate_ranking(
                    q_vecs[idx : idx + 1],
                    d_vecs[start:end],
                    [local_qrels],
                    topk=topk,
                )
                for key, value in res.items():
                    bucket[key] = bucket.get(key, 0.0) + float(value)
            results[mode] = {
                key: value / n for key, value in bucket.items()
            }
        results["_summary"] = {"queries": float(n)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
