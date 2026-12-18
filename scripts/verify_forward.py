#!/usr/bin/env python3
"""Phase-1 smoke check: build tiers, run tiny forward + backward, check QAT."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from konna_embed.config import get_config  # noqa: E402
from konna_embed.model import KonnaModel  # noqa: E402
from konna_embed.tokenizer import ByteBPETokenizer  # noqa: E402


def main() -> None:
    print("== tier parameter counts ==")
    for tier in ("seed", "bloom", "gold"):
        cfg = get_config(tier)
        model = KonnaModel(cfg)
        breakdown = model.parameter_breakdown()
        total = breakdown["total"]
        print(
            f"{tier:5s}: params={total:,}  approx_int8={total / 1e6:.2f} MB  "
            f"breakdown={breakdown}"
        )
        del model

    print("\n== tiny forward / backward ==")
    torch.manual_seed(0)
    cfg = get_config("tiny")
    model = KonnaModel(cfg)
    tokenizer = ByteBPETokenizer.train(
        [
            "kanikonna is a golden shower tree",
            "konna embed produces tiny embeddings",
            "hello world, this is a tokenizer smoke test",
        ],
        vocab_size=cfg.vocab_size,
        min_frequency=1,
    )
    out = model.embed_texts(
        tokenizer,
        ["kanikonna embedding test", "second document"],
        task="query",
    )
    print("hidden:", tuple(out.hidden.shape))
    print("pooled:", tuple(out.pooled.shape))
    print("dense widths:", sorted(out.dense_float.keys()))
    for k, v in sorted(out.dense_float.items()):
        norms = v.norm(dim=-1)
        print(f"  dense[{k}] shape={tuple(v.shape)} norm~{float(norms.mean()):.4f}")
    print("sparse:", tuple(out.sparse.shape))
    print("colbert:", tuple(out.colbert.shape))

    # QAT output invariants
    full_dim = cfg.mrl_dims[0]
    q_int8 = model.embed_texts(
        tokenizer, ["kanikonna embedding test"], task="query", qat_mode="int8"
    ).dense
    q_bin = model.embed_texts(
        tokenizer, ["kanikonna embedding test"], task="query", qat_mode="binary"
    ).dense
    print(
        "qat int8 min/max:",
        float(q_int8[full_dim].min()),
        float(q_int8[full_dim].max()),
    )
    print(
        "qat binary unique:",
        sorted(set(q_bin[full_dim].flatten().tolist()))[:4],
    )

    loss = (
        sum(v.pow(2).mean() for v in out.dense_float.values())
        + out.pooled.pow(2).mean()
        + out.colbert.pow(2).mean()
        + out.sparse.pow(2).mean()
    )
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
    print(f"loss={float(loss):.4f} grad_norm={float(grad_norm):.4f}")
    assert torch.isfinite(loss)
    assert float(grad_norm) > 0.0
    print("\nOK: Phase-1 prototype forward/backward verified")


if __name__ == "__main__":
    main()
