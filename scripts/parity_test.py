#!/usr/bin/env python3
"""PyTorch-fake-quant vs exported `.konna` parity harness (DESIGN.md §11.10).

There is intentionally no C runtime in this repository yet.  The harness
checks that a `.konna` file round-trips to the exact weights used by a model
with weight QAT enabled, that the embedded tokenizer produces the same token
ids, and that dense/sparse/ColBERT outputs agree across float / INT8 / binary
QAT output modes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from konna_embed.config import KonnaConfig  # noqa: E402
from konna_embed.format import model_from_konna  # noqa: E402
from konna_embed.model import KonnaModel  # noqa: E402
from konna_embed.tokenizer import ByteBPETokenizer  # noqa: E402


def default_parity_texts(n: int = 128) -> List[str]:
    words = [
        "kanikonna",
        "golden shower tree",
        "embedding",
        "retrieval",
        "query",
        "document",
        "negation is not omission",
        "2026-12-18",
        "café naïve résumé",
        "日本語のテスト",
        "SQL SELECT * FROM passages WHERE id = 42;",
        "کوییرى بازىرى",
        "hybrid sparse colbert dense MRL QAT",
        "a/b/c/d/e/f/g",
        "10% of 1,000 is 100",
    ]
    out: List[str] = []
    for i in range(n):
        a = words[i % len(words)]
        b = words[(i * 7 + 3) % len(words)]
        c = words[(i * 13 + 5) % len(words)]
        out.append(f"{a} {b} {c} #{i}")
    return out


def run_parity(
    checkpoint_path: Path,
    tokenizer_path: Path,
    konna_path: Path,
    texts: Sequence[str],
    *,
    modes: Sequence[str] = ("none", "int8", "binary"),
    atol: float = 1e-5,
) -> Dict[str, Any]:
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    cfg = KonnaConfig.from_dict(payload["konna_config"])
    orig = KonnaModel(cfg)
    orig.load_state_dict(payload["model"])
    orig.eval()
    orig_tok = ByteBPETokenizer.load(tokenizer_path)
    if orig_tok.n_merges > cfg.n_merges:
        raise ValueError("tokenizer merge count exceeds checkpoint vocab budget")

    loaded_model, loaded_tok, loaded = model_from_konna(konna_path)
    if (
        loaded.header.d_model != cfg.d_model
        or loaded.header.vocab_size != cfg.vocab_size
        or loaded.header.n_loop != cfg.n_loop
        or loaded.header.ffn_dim != cfg.ffn_dim
        or loaded.header.hash_buckets != cfg.hash_buckets
        or loaded.header.colbert_dim != cfg.colbert_dim
        or loaded.header.mrl_levels
        != tuple(cfg.mrl_dims) + (0,) * (5 - len(cfg.mrl_dims))
    ):
        raise ValueError("checkpoint and .konna header architecture differ")
    orig.set_weight_qat_mode(loaded.header.weight_dtype)

    # Tokenizer parity
    tok_mismatches = 0
    for task in ("query", "document"):
        a = orig_tok.encode_batch(list(texts), task=task, max_length=cfg.max_seq_len)
        b = loaded_tok.encode_batch(list(texts), task=task, max_length=cfg.max_seq_len)
        if a != b:
            tok_mismatches += 1
    # Alpha is stored float16; measure its storage error, then align the
    # original model so downstream output comparisons isolate weight/format parity.
    alpha_max_abs = float(
        (orig.dense_head.alpha.detach().cpu().float() - loaded.alpha.float())
        .abs()
        .max()
    )
    orig.dense_head.alpha.data.copy_(loaded.alpha.to(orig.dense_head.alpha.device))

    report: Dict[str, Any] = {
        "konna_path": str(konna_path),
        "texts": len(texts),
        "tokenizer_mismatched_tasks": tok_mismatches,
        "alpha_max_abs_fp16_error": alpha_max_abs,
        "modes": {},
    }
    max_overall = 0.0
    device = torch.device("cpu")

    with torch.no_grad():
        for mode in modes:
            o = orig.embed_texts(orig_tok, list(texts), task="query", device=device, qat_mode=mode)
            r = loaded_model.embed_texts(
                loaded_tok, list(texts), task="query", device=device, qat_mode=mode
            )
            mode_report: Dict[str, Any] = {}
            for key in sorted(o.dense.keys()):
                diff = float((o.dense[key].float() - r.dense[key].float()).abs().max())
                mode_report[f"dense_{key}_max_abs"] = diff
                max_overall = max(max_overall, diff)
            if o.sparse is not None and r.sparse is not None:
                diff = float((o.sparse.float() - r.sparse.float()).abs().max())
                mode_report["sparse_max_abs"] = diff
                max_overall = max(max_overall, diff)
            elif (o.sparse is None) != (r.sparse is None):
                mode_report["sparse_max_abs"] = float("inf")
                max_overall = float("inf")
            diff = float((o.colbert.float() - r.colbert.float()).abs().max())
            mode_report["colbert_max_abs"] = diff
            max_overall = max(max_overall, diff)
            report["modes"][mode] = mode_report

    report["max_abs_diff"] = max_overall
    report["atol"] = atol
    report["passed"] = bool(
        tok_mismatches == 0 and max_overall <= atol
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--konna", required=True)
    p.add_argument("--texts", default=None, help="optional text file, one per line")
    p.add_argument("--num-texts", type=int, default=128)
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--modes", default="none,int8,binary")
    args = p.parse_args()

    if args.texts:
        with open(args.texts, "r", encoding="utf-8") as f:
            texts = [line.rstrip("\n") for line in f if line.strip()]
    else:
        texts = default_parity_texts(args.num_texts)
    if args.num_texts and args.texts:
        texts = texts[: args.num_texts]
    if not texts:
        raise SystemExit("no parity texts")
    if args.num_texts <= 0:
        raise SystemExit("--num-texts must be positive")
    if args.atol < 0:
        raise SystemExit("--atol must be non-negative")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes:
        raise SystemExit("--modes must not be empty")
    valid_modes = {"none", "int8", "binary"}
    unknown = [m for m in modes if m not in valid_modes]
    if unknown:
        raise SystemExit(f"unknown --modes entries: {unknown}")
    report = run_parity(
        Path(args.checkpoint),
        Path(args.tokenizer),
        Path(args.konna),
        texts,
        modes=modes,
        atol=args.atol,
    )
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
