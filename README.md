# Kanikonna (`konna-embed`)

Tiny, dependency-free, bidirectional hybrid embedding model family. The canonical design
lives in [`DESIGN.md`](DESIGN.md); raw R&D evidence lives in [`Reference/`](Reference/);
implementation decisions, resolved format details, static verification and GPU run
instructions live in [`NOTES.md`](NOTES.md).

**Status:** Coding complete for the Python training/export/parity pipeline and the
canonical `.konna` writer/reader. No C inference runtime (`libkonna` / CLI / C kernels) is
included in this phase. Code was written and statically audited in a VM without Python or
PyTorch; run `scripts/verify_forward.py` and `pytest` on the GPU machine first (commands in
`NOTES.md`).

## What is included

| Path | What it contains |
|---|---|
| `src/konna_embed/config.py` | Seed / Bloom / Gold / Tiny tier configs + validation |
| `src/konna_embed/tokenizer.py` | Byte-level BPE tokenizer (NFC, byte fallback, task tokens, incremental trainer, save/load validation) |
| `src/konna_embed/sparse.py` | FNV-1a signed char 3/4/5-gram hashing for the sparse head |
| `src/konna_embed/model.py` | Looped shared block, bidirectional Gated Linear Attention (chunked FP32 scan), DWConv7, SwiGLU, MRL/QAT dense head, sparse + ColBERT heads, weight-QAT modules |
| `src/konna_embed/qat.py` | STE INT8/binary output quantisation, binary packing, INT8/INT4-group128 weight QAT |
| `src/konna_embed/losses.py` | MRL InfoNCE, positive-aware FN mask, QAT consistency, sparse/ColBERT losses, self-KD, KoLeo, CE margin |
| `src/konna_embed/distill.py` | Geometric distillation alignment map + loss terms |
| `src/konna_embed/data.py` | License filter, JSONL I/O, dedup, MinHash contamination guard, FN filter, stratified batch sampler, mixed-task encoding |
| `src/konna_embed/trainer.py` | S1–S3 training loop, checkpoint/resume, mixed-task batches, weight QAT in S3 |
| `src/konna_embed/slerp.py` | SLERP tensor/checkpoint merging |
| `src/konna_embed/calibrate.py` | Per-dimension INT8 alpha calibration + quantisation retention eval |
| `src/konna_embed/evaluate.py` | Ranking metrics (nDCG/MRR/Recall/Precision), Spearman/Pearson, dense encoding, retrieval/STS eval |
| `src/konna_embed/format.py` | `.konna` header/blobs writer, reader, loader, INT8/INT4 quantisation, `model_from_konna` |
| `scripts/` | End-to-end CLIs: tokenizer, data prep, teacher scoring, train S1–S3, merge, calibrate, eval, verify, export, parity |
| `tests/` | Config, tokenizer, sparse, model/scan/QAT, losses, data, trainer utils, format, eval/SLERP |
| `NOTES.md` | Phase log, format deviations, intermediate schemas, GPU pipeline commands, static verification |

## Quick check (on the GPU machine)

```bash
pip install -e ".[dev]"     # or PYTHONPATH=src with torch>=2.1, pytest, ruff, mypy
python scripts/verify_forward.py
pytest -q                   # add -m "not slow" to skip the end-to-end pipeline test
ruff check src scripts tests
mypy
```

## Resolved design points

- **Tokenizer IDs:** `0 pad, 1 bos, 2 eos, 3 unk`, task tokens `4..9`
  (`query, document, clustering, classification, sts, code`), raw byte tokens
  `10..265`, then merges from `266` up to `vocab_size - 1`.
- **Sparse head:** the 131,072 learned bucket weights start at 0 and act as a residual
  scale (`1 + weight`) on signed-TF hashed n-gram features. Learned `W_lex ∈ R^d`
  produces a non-negative scalar gate added to active buckets before ReLU + L2.
- **Attention:** GLA forward/backward scans share projections; per-head decay
  `γ = sigmoid(raw)` initialised at 0.95; RoPE θ=1e6 on Q/K before both scans. Half
  precision scans accumulate FP32. Chunked scan matches the naive reference implementation.
- **QAT output:** MRL slices are L2-normalised first, then STE `tanh(z/α)` INT8
  (`±127`) or binary (`±1`) quantisers produce unnormalised vectors; score with cosine or
  Hamming only. Weight QAT uses f16-rounded scales matching export.
- **`.konna` format:** 96-byte header (natural alignment, `file_size` at offset 16) + ten
  16-byte-aligned blobs. Blob 6 (ColBERT projection) and sparse blobs are always INT8 even
  for Gold/INT4. Merge table stores `uint32 n_merges` + `(u32 left, u32 right)` pairs. See
  `NOTES.md` and `src/konna_embed/format.py` for the full contract.
- **Stages:** S0 skipped; S1 distillation + MRL InfoNCE; S2 adds sparse/ColBERT/self-KD/
  KoLeo/CE; S3 adds QAT (output + weight by default). SLERP merge and alpha calibration
  complete the recipe before export and parity checks.
