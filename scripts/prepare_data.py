#!/usr/bin/env python3
"""Offline data cleaning: license filter → dedup → contamination guard → FN filter.

This is pure Python (no torch).  Teacher scoring is a separate step
(scripts/score_teachers.py) that annotates records with `pos_score`,
`neg_scores`, teacher vectors and reranker logits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from konna_embed.data import (  # noqa: E402
    deduplicate_records,
    filter_contamination,
    filter_record_false_negatives,
    load_records,
    save_records,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--no-license-filter", action="store_true")
    p.add_argument("--eval-texts", default=None, help="file with one eval text per line")
    p.add_argument("--contamination-threshold", type=float, default=0.8)
    p.add_argument("--no-dedup", action="store_true")
    p.add_argument("--filter-negatives", action="store_true")
    p.add_argument("--neg-threshold", type=float, default=0.95)
    p.add_argument("--max-records", type=int, default=None)
    p.add_argument("--stats", action="store_true")
    args = p.parse_args()

    if args.max_records is not None and args.max_records < 0:
        raise SystemExit("--max-records must be non-negative")
    if not (0.0 <= args.contamination_threshold <= 1.0):
        raise SystemExit("--contamination-threshold must be in [0, 1]")
    if not (0.0 <= args.neg_threshold <= 1.0):
        raise SystemExit("--neg-threshold must be in [0, 1]")

    records = []
    raw_count = 0
    for path in args.input:
        remaining = (
            None
            if args.max_records is None
            else max(0, args.max_records - raw_count)
        )
        if remaining == 0:
            break
        recs = load_records(
            path,
            filter_licenses=not args.no_license_filter,
            max_records=remaining,
        )
        raw_count += len(recs)
        records.extend(recs)
        if args.max_records is not None and raw_count >= args.max_records:
            break

    if not args.no_dedup:
        records = deduplicate_records(records)
    if args.eval_texts:
        with open(args.eval_texts, "r", encoding="utf-8") as f:
            eval_texts = [line.strip() for line in f if line.strip()]
        records = filter_contamination(
            records,
            eval_texts,
            threshold=args.contamination_threshold,
        )
    if args.filter_negatives:
        records = filter_record_false_negatives(
            records, threshold=args.neg_threshold
        )

    save_records(records, args.output)
    if args.stats:
        print(f"loaded={raw_count} kept={len(records)} out={args.output}")


if __name__ == "__main__":
    main()
