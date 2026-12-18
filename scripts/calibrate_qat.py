#!/usr/bin/env python3
"""Calibrate per-dimension QAT alpha on a held-out corpus (DESIGN.md §9.7)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from konna_embed.calibrate import (  # noqa: E402
    calibrate_model_alpha,
    evaluate_quantization_retention,
)
from konna_embed.config import KonnaConfig  # noqa: E402
from konna_embed.model import KonnaModel  # noqa: E402
from konna_embed.tokenizer import ByteBPETokenizer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--texts", required=True, help="calibration text file, one per line")
    p.add_argument("--out", required=True, help="output calibrated checkpoint")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--task", default="query")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-texts", type=int, default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument(
        "--weight-qat",
        choices=["auto", "none", "int8", "int4_group128"],
        default="auto",
        help="weight fake-quant mode to calibrate against (auto = checkpoint dtype)",
    )
    args = p.parse_args()

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.max_texts is not None and args.max_texts < 0:
        raise SystemExit("--max-texts must be non-negative")
    if args.max_length is not None and args.max_length <= 0:
        raise SystemExit("--max-length must be positive")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = KonnaConfig.from_dict(ckpt["konna_config"])
    model = KonnaModel(cfg)
    model.load_state_dict(ckpt["model"])
    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    if tokenizer.n_merges > cfg.n_merges:
        raise SystemExit(
            f"tokenizer has {tokenizer.n_merges} merges; model vocab allows "
            f"{cfg.n_merges}"
        )
    weight_qat = cfg.weight_dtype if args.weight_qat == "auto" else args.weight_qat
    model.set_weight_qat_mode(weight_qat)
    with open(args.texts, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]
    if args.max_texts is not None:
        texts = texts[: args.max_texts]
    if not texts:
        raise SystemExit("no calibration texts found")
    device = None
    if args.device != "auto":
        device = torch.device(args.device)
    before = evaluate_quantization_retention(
        model,
        tokenizer,
        texts,
        task=args.task,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )
    calibrate_model_alpha(
        model,
        tokenizer,
        texts,
        task=args.task,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )
    after = evaluate_quantization_retention(
        model,
        tokenizer,
        texts,
        task=args.task,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )
    print("before:", json.dumps(before))
    print("after: ", json.dumps(after))
    ckpt["model"] = model.state_dict()
    ckpt["qat_alpha"] = model.dense_head.alpha.detach().cpu().tolist()
    torch.save(ckpt, args.out)
    print(f"saved calibrated checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
