#!/usr/bin/env python3
"""Train a Kanikonna student (stage S1, S2 or S3).

Example (on a GPU machine):
    python scripts/train_student.py \
        --stage s1 --tier bloom --tokenizer tokenizer.json \
        --data train.jsonl --output-dir checkpoints/s1 \
        --batch-size 16 --grad-accum 8 --total-steps 100000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from konna_embed.config import KonnaConfig, get_config  # noqa: E402
from konna_embed.data import load_records  # noqa: E402
from konna_embed.model import KonnaModel  # noqa: E402
from konna_embed.tokenizer import ByteBPETokenizer  # noqa: E402
from konna_embed.distill import AlignmentMap  # noqa: E402
from konna_embed.trainer import (  # noqa: E402
    TrainingConfig,
    load_checkpoint,
    set_seed,
    train,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=["s1", "s2", "s3"])
    p.add_argument(
        "--tier",
        default="bloom",
        choices=["tiny", "seed", "bloom", "gold"],
        help="preset model tier (tiny is useful for CPU smoke runs)",
    )
    p.add_argument("--config-json", default=None, help="optional KonnaConfig JSON")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", required=True, nargs="+", help="training JSONL file(s)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", default=None, help="checkpoint .pt to resume")
    p.add_argument("--init-from", default=None, help="checkpoint .pt to initialize weights")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--total-steps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--num-hard-negatives", type=int, default=None)
    p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--tau-sparse", type=float, default=0.02)
    p.add_argument("--tau-colbert", type=float, default=0.05)
    p.add_argument("--ce-margin", type=float, default=0.1)
    p.add_argument("--teacher-dim", type=int, default=4096)
    p.add_argument("--use-distill", choices=["0", "1"], default="1")
    p.add_argument("--require-teachers", action="store_true")
    p.add_argument(
        "--weight-qat",
        choices=["0", "1"],
        default="1",
        help="enable weight fake-quant in S3 (default: on)",
    )
    p.add_argument("--loop-steps", type=int, default=None)
    p.add_argument("--bf16", choices=["0", "1"], default="1")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--device",
        default="auto",
        help="training device: auto, cpu, cuda or mps (default: auto)",
    )
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--save-on-last", choices=["0", "1"], default="1")
    p.add_argument("--no-license-filter", action="store_true")
    p.add_argument("--max-records", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume and args.init_from:
        raise SystemExit("use either --resume or --init-from, not both")
    if args.max_records is not None and args.max_records < 0:
        raise SystemExit("--max-records must be non-negative")
    # Seed before constructing the model/alignment map so runs are reproducible.
    set_seed(args.seed)

    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    if args.resume:
        import torch

        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = KonnaConfig.from_dict(ckpt["konna_config"])
    elif args.config_json:
        with open(args.config_json, "r", encoding="utf-8") as f:
            cfg = KonnaConfig.from_dict(json.load(f))
    else:
        cfg = get_config(args.tier)

    if tokenizer.n_merges > cfg.n_merges:
        raise SystemExit(
            f"tokenizer has {tokenizer.n_merges} merges; model vocab allows "
            f"{cfg.n_merges}"
        )

    records = []
    for path in args.data:
        remaining = (
            None
            if args.max_records is None
            else max(0, args.max_records - len(records))
        )
        if remaining == 0:
            break
        records.extend(
            load_records(
                path,
                filter_licenses=not args.no_license_filter,
                max_records=remaining,
            )
        )
    if not records:
        raise SystemExit("no training records loaded")

    model = KonnaModel(cfg)
    tcfg = TrainingConfig.for_stage(
        args.stage,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        total_steps=args.total_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        num_hard_negatives=args.num_hard_negatives,
        tau=args.tau,
        tau_sparse=args.tau_sparse,
        tau_colbert=args.tau_colbert,
        ce_margin=args.ce_margin,
        teacher_dim=args.teacher_dim,
        use_distill=args.use_distill == "1",
        require_teachers=args.require_teachers,
        loop_steps=args.loop_steps,
        bf16=args.bf16 == "1",
        grad_clip=args.grad_clip,
        seed=args.seed,
        device=args.device,
        log_every=args.log_every,
        save_every=args.save_every,
        output_dir=args.output_dir,
        hash_buckets=cfg.hash_buckets,
        hash_seed=cfg.hash_seed,
        # Default (1) follows the stage: weight QAT is on only in S3;
        # explicitly 0 disables it everywhere.
        enable_weight_qat=None if args.weight_qat == "1" else False,
        save_on_last=args.save_on_last == "1",
    )

    align_map = None
    if tcfg.use_distill and not args.resume:
        align_map = AlignmentMap(cfg.d_model, args.teacher_dim)
        if args.init_from:
            load_checkpoint(
                args.init_from,
                model,
                align_map,
                None,
                map_location="cpu",
            )
        # else: align_map stays freshly initialised for S1 from scratch.
    elif args.init_from and not args.resume:
        load_checkpoint(args.init_from, model, None, None, map_location="cpu")
    # With --resume, train() constructs the alignment map and restores both
    # model and align_map from the resumed checkpoint.

    # persist config/tokenizer language metadata alongside checkpoints
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "konna_config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    with (out_dir / "training_config.json").open("w", encoding="utf-8") as f:
        json.dump(tcfg.to_dict(), f, indent=2)

    summary = train(
        model,
        tokenizer,
        records,
        tcfg,
        align_map=align_map,
        resume_from=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
