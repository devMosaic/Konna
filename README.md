# Kanikonna (`konna-embed`)

A tiny, dependency-free, bidirectional hybrid embedding model family. Kanikonna
combines dense Matryoshka (MRL) embeddings, a hashed sparse lexical head, and a
compact ColBERT-style token head in one looped transformer block.

The architecture and binary format specification live in [`DESIGN.md`](DESIGN.md).
Implementation notes, resolved format details, and full GPU pipeline commands live in
[`NOTES.md`](NOTES.md). Research inputs are in [`Reference/`](Reference/).

## Highlights

- **Efficient backbone:** one shared block looped with per-step gates, bidirectional
  gated linear attention with a chunked FP32 scan, depthwise Conv1d, and SwiGLU.
- **Byte-level tokenizer:** byte-level BPE with NFC normalization, total byte fallback,
  learned task tokens, and validated save/load.
- **Hybrid retrieval:** MRL dense embeddings, signed FNV-1a character n-gram sparse
  head, and ColBERT MaxSim token embeddings.
- **Quantization-aware training:** STE `tanh` INT8 and binary output quantizers, INT8
  and INT4 group-128 weight quantization, and float16 scale parity with export.
- **Portable format:** canonical `.konna` container with header validation, embedded
  tokenizer, merge table, QAT alpha, and fusion weights.
- **Complete Python pipeline:** data cleaning, distillation, three training stages,
  SLERP merging, alpha calibration, evaluation, export, and parity checks.

## Project layout

The package uses a flat layout at the repository root.

```text
konna_embed/
  __init__.py        package exports and version
  config.py          Seed / Bloom / Gold / Tiny configs and validation
  tokenizer.py       byte-level BPE tokenizer
  sparse.py          signed character n-gram hashing
  model.py           model, GLA scan, heads, weight-QAT modules
  qat.py             STE output quantizers and weight QAT
  losses.py          MRL InfoNCE, QAT, sparse, ColBERT, self-KD, KoLeo, CE loss
  distill.py         geometric distillation
  data.py            license filter, dedup, contamination guard, batching
  trainer.py         S1-S3 training loop and checkpoints
  slerp.py           SLERP checkpoint merging
  calibrate.py       per-dimension INT8 alpha calibration
  evaluate.py        ranking and STS metrics
  format.py          `.konna` reader and writer
scripts/             command-line pipeline
tests/               unit and end-to-end tests
DESIGN.md            architecture and format specification
NOTES.md             implementation notes and pipeline commands
Reference/           reference models and research inputs
```

## Requirements and installation

Python 3.9 or newer is required. The core package has no runtime dependencies.
Training, export, and parity checks need PyTorch 2.1 or newer.

```bash
git clone https://github.com/devMosaic/Konna.git
cd Konna
pip install -e ".[dev]"     # torch, pytest, ruff, mypy
```

Use `pip install -e ".[train]"` when only PyTorch is needed. You can also run the
package directly from the repository root without installing it.

## Quick start

```python
from konna_embed.config import get_config
from konna_embed.model import KonnaModel
from konna_embed.tokenizer import ByteBPETokenizer

cfg = get_config("tiny")
model = KonnaModel(cfg)
tokenizer = ByteBPETokenizer.train(
    ["konna embed produces tiny embeddings"],
    vocab_size=cfg.vocab_size,
    min_frequency=1,
)
out = model.embed_texts(tokenizer, ["konna embed"], task="query")
print(out.dense[cfg.mrl_dims[0]].shape)  # (1, 32)
```

## CPU training

Training, calibration, and evaluation run on CPU without a GPU. `--device auto`
picks CUDA or MPS when available and falls back to CPU otherwise. Pass
`--device cpu` to force CPU. BF16 autocast is used only on CUDA and MPS; it is
disabled automatically on CPU.

For a quick CPU run, use the tiny tier:

```bash
python scripts/train_student.py --stage s1 --tier tiny \
  --tokenizer work/tokenizer.json --data work/train.jsonl \
  --output-dir checkpoints/cpu-s1 --device cpu \
  --batch-size 2 --max-length 64 --epochs 1 --total-steps 10
```

`calibrate_qat.py` and `evaluate_model.py` also accept `--device cpu`.

## Verification

Run these commands from the repository root:

```bash
python scripts/verify_forward.py
pytest -q
pytest -q -m "not slow"    # skip the end-to-end tiny pipeline test
ruff check konna_embed scripts tests
mypy
```

`pytest` includes a slow end-to-end test that runs tokenizer training, data prep,
S1-S3 training, merging, calibration, evaluation, export, and parity through the real
scripts.

## Model tiers

| Tier  | d_model | n_loop | n_heads | ffn_dim | vocab_size | weight_dtype   | Parameters |
|-------|--------:|-------:|--------:|--------:|-----------:|----------------|-----------:|
| Seed  | 384     | 8      | 6       | 1536    | 8192       | `int8`         | 5,836,942  |
| Bloom | 640     | 12     | 8       | 2560    | 24576      | `int8`         | 22,911,892 |
| Gold  | 640     | 12     | 8       | 2560    | 24576      | `int4_group128`| 22,911,892 |
| Tiny  | 32      | 2      | 2       | 64      | 512        | `int8`         | test/smoke |

Gold uses the same architecture as Bloom with Int4 group-128 weights for the
embedding and block matrices. The ColBERT projection stays Int8 in all tiers.

## Pipeline overview

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `scripts/train_tokenizer.py` | Train a byte-BPE tokenizer on plain text. |
| 2 | `scripts/prepare_data.py` | License filter, deduplication, contamination guard, negative filter. |
| 3 | `scripts/score_teachers.py` | Offline teacher vectors and reranker logits. |
| 4 | `scripts/train_student.py --stage s1\|s2\|s3` | Train stages S1-S3. |
| 5 | `scripts/merge_checkpoints.py` | SLERP merge of checkpoints. |
| 6 | `scripts/calibrate_qat.py` | Per-dimension alpha calibration. |
| 7 | `scripts/evaluate_model.py` | Retrieval evaluation (per-record or global corpus). |
| 8 | `scripts/export_konna.py` | Export a checkpoint to `.konna`. |
| 9 | `scripts/parity_test.py` | Compare a weight-QAT checkpoint with a `.konna` file. |

Stage S1 uses geometric distillation and MRL InfoNCE. Stage S2 adds sparse, ColBERT,
self-KD, KoLeo, and cross-encoder margin losses. Stage S3 adds output and weight QAT.
See [`NOTES.md`](NOTES.md) for complete commands, schemas, and checkpoint details.

## `.konna` format

A `.konna` file contains a 96-byte little-endian header followed by ten 16-byte-aligned
blobs in a fixed order. The header stores model dimensions, MRL levels, task token count,
hash seed, weight dtype, and fusion metadata. Weight and vector scales are rounded
through float16, so training-time fake quantization matches export decoding bit-tightly.
See [`konna_embed/format.py`](konna_embed/format.py) and
[`NOTES.md`](NOTES.md) for the full contract.

## Status

The Python training, export, and parity pipeline and the canonical `.konna` writer and
reader are implemented and tested. The C inference runtime (`libkonna`, CLI, and C
kernels) is not included in this phase.

## License

Apache-2.0.
