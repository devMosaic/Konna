#!/usr/bin/env python3
"""Train a Kanikonna byte-BPE tokenizer on plain text files.

Usage:
    python scripts/train_tokenizer.py corpus.txt --out tokenizer.json --vocab-size 24576
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from konna_embed.tokenizer import ByteBPETokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="UTF-8 text files to train on")
    parser.add_argument("--out", required=True, help="output tokenizer JSON path")
    parser.add_argument("--vocab-size", type=int, default=24576)
    parser.add_argument("--hash-seed", type=lambda x: int(x, 0), default=0x4B4F4E4E)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    def lines():
        for path in args.inputs:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if line:
                        yield line

    tok = ByteBPETokenizer.train(
        lines(),
        vocab_size=args.vocab_size,
        hash_seed=args.hash_seed,
        min_frequency=args.min_frequency,
        verbose=args.verbose,
    )
    tok.save(args.out)
    print(f"saved {args.out}: vocab_size={tok.vocab_size} merges={tok.n_merges}")
    sample = "Kanikonna — konna-embed v1"
    ids = tok.encode(sample, task="query")
    assert tok.decode(ids) == ByteBPETokenizer.normalize(sample)
    print(f"sample tokens={len(ids)} roundtrip=ok")


if __name__ == "__main__":
    main()
