#!/usr/bin/env python3
"""Export a Kanikonna checkpoint to the `.konna` binary container.

Usage:
    python scripts/export_konna.py \
        --checkpoint checkpoints/s3/last.pt \
        --tokenizer tokenizer.json \
        --out konna-embed-v1-bloom.konna

The export quantises weights with the exact same float16-rounded scale rule
used by training-time weight QAT, so `scripts/parity_test.py` can verify
bit-tight agreement against a model with weight QAT enabled.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from konna_embed.config import KonnaConfig  # noqa: E402
from konna_embed.format import (  # noqa: E402
    blob_layout,
    inspect_konna,
    write_konna,
)
from konna_embed.tokenizer import ByteBPETokenizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--weight-dtype",
        default=None,
        choices=["int8", "int4_group128"],
        help="override checkpoint config weight_dtype",
    )
    p.add_argument(
        "--fusion-weights",
        default="0.5,0.2,0.3",
        help="dense,sparse,colbert fusion weights",
    )
    args = p.parse_args()
    return args


def main() -> None:
    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = KonnaConfig.from_dict(payload["konna_config"])
    state_dict = payload["model"]
    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    if tokenizer.n_merges > cfg.n_merges:
        raise SystemExit(
            f"tokenizer has {tokenizer.n_merges} merges; model vocab allows "
            f"{cfg.n_merges}"
        )
    fusion = tuple(float(x) for x in args.fusion_weights.split(","))
    if len(fusion) != 3:
        raise SystemExit("--fusion-weights must have 3 comma-separated floats")
    if any(x != x or x in (float("inf"), float("-inf")) for x in fusion):
        raise SystemExit("--fusion-weights must be finite")
    if sum(fusion) <= 0:
        raise SystemExit("--fusion-weights must have a positive sum")

    header = write_konna(
        args.out,
        state_dict,
        cfg,
        tokenizer,
        alpha=state_dict.get("dense_head.alpha"),
        fusion_weights=fusion,
        weight_dtype=args.weight_dtype,
    )
    info = inspect_konna(args.out)
    sizes = blob_layout(cfg, tokenizer, weight_dtype=header.weight_dtype)
    summary = {
        "path": str(args.out),
        "file_size": header.file_size,
        "size_mb": round(header.file_size / (1024.0 * 1024.0), 3),
        "weight_dtype": header.weight_dtype,
        "flags": header.flags,
        "vocab_size": header.vocab_size,
        "d_model": header.d_model,
        "n_loop": header.n_loop,
        "hash_buckets": header.hash_buckets,
        "n_merges": len(tokenizer.merges),
        "blob_payload_sizes": sizes,
        "inspect_ok": bool(info["file_size"] == header.file_size),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
