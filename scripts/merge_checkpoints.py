#!/usr/bin/env python3
"""SLERP merge two or more checkpoints (DESIGN.md §9.6)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from konna_embed.slerp import merge_checkpoints  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--weights",
        default=None,
        help="comma-separated merge weights (default equal; pairwise t=0.5)",
    )
    args = p.parse_args()
    weights = (
        [float(x) for x in args.weights.split(",")]
        if args.weights
        else None
    )
    if weights is not None and len(weights) != len(args.checkpoints):
        raise SystemExit("--weights count must match checkpoint count")
    if weights is not None and (
        any(not (w == w) or w < 0 for w in weights) or sum(weights) <= 0
    ):
        raise SystemExit("--weights must be finite, non-negative and sum > 0")
    merge_checkpoints(args.checkpoints, args.out, weights=weights)
    print(f"merged {len(args.checkpoints)} checkpoints -> {args.out}")


if __name__ == "__main__":
    main()
