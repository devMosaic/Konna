# Kanikonna implementation notes

This file records what was implemented, the resolved design/format decisions,
static verification done in the coding environment, and the exact GPU pipeline
to run.  Keep it updated as training results arrive.

## Scope and environment

- Coding environment: Arch Linux ARM under proot, **no Python/PyTorch and no C
  compiler installed** (and no packages were installed). All code is written to
  be run later on a GPU machine.
- **C inference runtime is intentionally out of scope** (`libkonna`, CLI, C
  kernels). This repo contains the PyTorch training/export/parity pipeline and
  the canonical Python `.konna` reader/writer only.
- Static verification is documented at the bottom. Nothing here has executed
  `torch` yet; run `pytest` / `scripts/verify_forward.py` first on the GPU box.

## Phases completed

1. **Core package** (`konna_embed/`)
   - `config.py` — Seed/Bloom/Gold/Tiny tiers, validation, JSON (de)serialisation.
   - `tokenizer.py` — byte-level BPE (NFC, byte fallback, task tokens,
     incremental heap-based trainer, save/load with merge-table validation).
   - `sparse.py` — FNV-1a signed char 3/4/5-gram hashing; dense tensor helper.
   - `model.py` — looped shared block, bidirectional Gated Linear Attention
     (chunked FP32 scan + naive reference scan), DWConv7, SwiGLU, MRL dense head,
     sparse head with learned bucket residual + `W_lex` gate, ColBERT head,
     weight QAT modules (`QATLinear`, `QATEmbedding`, `QATConv1d`).
   - `qat.py` — STE output quantisers (INT8/binary), binary bit packing, weight
     fake-quant (INT8 per-row, INT4 group-128 with f16-rounded scales).
   - `losses.py` — MRL InfoNCE, positive-aware FN masking, QAT consistency,
     sparse InfoNCE, MaxSim (supports `B_q != B_d`, sums over query tokens),
     self-KD with per-head temperatures, KoLeo, CE margin, composite loss.
   - `distill.py` — `AlignmentMap` (LayerNorm + linear) and geometric
     distillation terms (align / relational / teacher-space InfoNCE).
   - `data.py` — license filter, streaming JSONL, exact dedup, MinHash near-dup
     contamination filter, positive-aware FN filter preserving positional
     teacher/reranker alignment, stratified batch sampler, mixed-task encoding.
   - `trainer.py` — S1–S3 loop, BF16 autocast probe, gradient accumulation,
     cosine LR with floor, checkpoint save/resume (model + align map + optimizer),
     mixed-task batches, weight QAT only in S3 by default.
   - `slerp.py` — tensor SLERP, weighted iterative state-dict merge, checkpoint
     merge with config/key checks.
   - `calibrate.py` — per-dimension INT8 `alpha` grid calibration and
     FP-vs-INT8/binary retention evaluation.
   - `evaluate.py` — nDCG/MRR/Recall/Precision, Spearman/Pearson, dense
     encoding and model retrieval/STS evaluation.
   - `format.py` — `.konna` header (pack/unpack/validation), matrix/vector
     INT8 and INT4-group128 encoding with f16 scales, 10 aligned blobs,
     writer/reader/loader, `model_from_konna` for parity/eval.
2. **Pipeline scripts** (`scripts/`) — tokenizer training, data prep, teacher
   scoring, student training, checkpoint merging, QAT calibration, evaluation,
   forward smoke test, `.konna` export, and checkpoint-vs-file parity harness.
3. **Tests** (`tests/`) — config, tokenizer, sparse hashing, model/scan/QAT,
   losses, data, trainer utilities, format roundtrip/header, eval/SLERP.
4. **Static audit passes** — multiple rounds covering shape/mask math, loss
   masking, format alignment, tokenizer validation, script CLI/API consistency
   and edge cases; see static verification below.

## Resolved design / format decisions (deviations from DESIGN.md where underspecified)

- **Header layout (96 bytes, little-endian, natural C alignment):**
  `magic "NEMB" (4s), version, flags, 4 bytes padding, file_size (u64),
  vocab_size, d_model, n_loop, n_heads, ffn_dim, max_seq, hash_buckets,
  colbert_dim, rope_theta (f32), attn_decay_init (f32), n_task_tokens (u32),
  hash_seed (u32), mrl_levels[5] (u32), weight_dtype (u8), reserved[3]`.
  - `file_size` is at byte offset **16** (not 24).
  - `reserved[0] = dwconv_kernel`; `reserved[1:3] = float16 rmsnorm_eps`;
    `KonnaConfig.validate()` rounds `rmsnorm_eps` to the nearest float16 value
    so training and the exported header use the exact same epsilon (the
    default 1e-6 becomes 1.0132789611816406e-06);
    legacy zero eps/dwconv fallback to defaults, but invalid even dwconv or
    conflicting dtype flags are rejected.
  - `flags`: bit 0 `FLAG_INT8_WEIGHTS`, bit 1 `FLAG_INT4_GROUP128`, bit 2
    `FLAG_BINARY_VEC`. Weight dtype and weight flag must agree; unknown flags
    rejected.
  - `mrl_levels` are positive strictly-descending widths followed by zero
    padding to 5 entries.
- **Blobs (16-byte aligned, fixed order 1..10):**
  1. Embedding, tier weight dtype (INT8 per-row or INT4 group-128).
  2. Fixed-order block matrices: `qkv_beta (4d,d)`, `o_proj (d,d)`,
     `dwconv (d,k)`, `w_gate_up (2*ffn,d)`, `w_down (d,ffn)`, followed by FP32
     `norm1.weight`, `norm2.weight`, `decay_raw`.
  3. `step_gates` FP32 `(n_loop,)`.
  4/5. Sparse `bucket_weights (hash_buckets)` and `w_lex (d_model)`: always
     INT8 data + one trailing float16 per-vector scale (even for Gold/INT4).
  6. **ColBERT projection is always INT8 per-row + float16 row scales**,
     independent of backbone dtype. Weight QAT forces
     `colbert_head.proj.weight_qat_mode = "int8"` whenever enabled, so Gold
     INT4 training matches export exactly.
  7. QAT `alpha` float16 `(d_model,)`.
  8. `uint32 n_merges` followed by `(uint32 left, uint32 right)` pairs in rank
     order; new merge id is `266 + rank`. (DESIGN.md's uint8-rank sketch did not
     fit >255 merges.)
  9. `uint32 n_special` followed by special/task token ids
     `[pad, bos, eos, unk] + task tokens[:n_task_tokens]`.
  10. Three float32 fusion weights `(dense, sparse, colbert)`.
- **Quantisation scale parity:** all weight/vector scales are rounded through
  float16 before use and clamped to `FP16_SCALE_FLOOR = 2**-24`, so zero/tiny
  rows never divide by zero and training fake-quant dequantised weights match
  export decode bit-tightly. STE quantisers keep the soft branch parenthesised
  as `hard + (soft - soft.detach())` so the forward value is exactly the hard
  quantised value and no rounding drift leaks into parity checks.
- **GLA scan:** chunked formulation (`scan_chunk_size = 64`) evaluates the
  within-chunk recurrence with a causal decay matmul and propagates chunk state
  with `gamma^L`; FP32 accumulation for FP16/BF16. `_scan_naive` retained for
  parity tests. Padding is masked before DWConv to prevent pad leakage.
- **Tokenizer:** task tokens prepended and excluded from mean pooling via
  `pool_mask`; mixed-task batches use `encode_batch_tasks` /
  `encode_texts(..., tasks=...)`. Merge trainer uses incremental pair
  statistics + heap (deterministic tie-break).
- **Training stages:** S0 skipped; S1 = distillation + MRL InfoNCE; S2 = adds
  sparse/ColBERT/self-KD/KoLeo/CE; S3 = S2 + output QAT + weight QAT (by
  default). Stage flags are overridable for ablations. `trainer.compute_batch_loss`
  builds the loss through `losses.composite_loss` so there is one loss path;
  S3 QAT consistency covers queries and the full document pool (positives +
  hard negatives), matching DESIGN §9.5.
- **Evaluation script default:** `--corpus-mode per-record` (each JSONL line's
  passages are that query's candidate corpus). `global` pools all passages and
  offsets qrels accordingly.

## Intermediate artifacts (JSON/JSONL schema)

- **Raw / cleaned training JSONL** (`data.py`): one object per line with
  `id, query, positive, negatives[], source, language, domain, task, license`
  and optional `teacher_q`, `teacher_pos`, `teacher_negs[]`, `pos_score`,
  `neg_scores[]`, `reranker_pos`, `reranker_negs[]`. `task` values map via
  `task_tokens_for_sides` (`retrieval`, `sts`, `classification`, `clustering`,
  `code`).
- **Tokenizer JSON**: `{"format":"konna-byte-bpe","version":1,"vocab_size":N,
  "hash_seed":...,"n_merges":M,"merges":[[left,right,new_id],...]}`.
- **Teacher scoring**: pass a cleaned JSONL through `score_teachers.py`; it
  writes the same schema plus `pos_score`, `neg_scores`, optional
  `teacher_q/teacher_pos/teacher_negs` (if `--keep-vectors`, needed for S1
  distillation) and reranker logits (if `--reranker-model`). With
  `--filter-false-negatives` it filters negatives using the teacher positive
  threshold before writing.
- **Checkpoints** (`.pt`, dict payload): `step, epoch, next_batch, model
  (state_dict), konna_config, training_config, step_gates`, optional
  `align_map` (S1/S2/S3 distillation), optional `optimizer`. `last.pt` and
  `checkpoint-<step>.pt` are written by the trainer.
- **Merged checkpoint**: `model, konna_config, step, epoch, next_batch=0,
  merged_from`, optional `align_map` if all inputs had one.
- **Calibrated checkpoint**: same checkpoint schema with updated
  `model.dense_head.alpha`, plus `qat_alpha` list.
- **`.konna`**: see format decisions above; validate with
  `inspect_konna`/`read_konna_header` or `scripts/parity_test.py`.

## GPU machine setup (packages installed there, not in this VM)

```bash
# Python >= 3.9; install pip deps with approval on the GPU host
pip install "torch>=2.1" pytest
pip install -e .            # or set PYTHONPATH=src
# only for scripts/score_teachers.py:
pip install sentence-transformers

# quick sanity
python scripts/verify_forward.py
pytest -q
```

CPU training is also supported. Training, calibration, and evaluation accept
`--device cpu`; `--device auto` (the default) falls back to CPU when no GPU is
available. BF16 autocast is disabled on CPU, and the `tiny` tier can be used
for fast local runs.

## Full training pipeline

Run from the repo root (install with `pip install -e ".[dev]"`, or run the
scripts directly from the root). Use `--device cpu` for CPU runs, CUDA/MPS for
full training. Adjust paths, batch sizes/steps and teacher model ids. All
scripts write human-readable intermediate artifacts as described above.

```bash
# 0. Smoke check + unit tests
python scripts/verify_forward.py
pytest -q

# 1. Train tokenizer on a plain-text corpus (or reuse a published tokenizer file)
python scripts/train_tokenizer.py corpus.txt \
  --out work/tokenizer.json --vocab-size 24576

# 2. Clean raw data: license filter, dedup, optional eval contamination + FN filter
python scripts/prepare_data.py \
  --input raw/train-*.jsonl \
  --output work/train_clean.jsonl \
  --eval-texts work/eval_texts.txt \
  --filter-negatives --stats

# 3. Offline teacher scoring (GPU; run once per teacher ensemble / corpus)
python scripts/score_teachers.py \
  --input work/train_clean.jsonl \
  --output work/train_scored.jsonl \
  --model-id <teacher-hf-id> \
  --reranker-model <cross-encoder-hf-id> \
  --query-prompt "Instruct: Retrieve relevant passages\nQuery: " \
  --keep-vectors \
  --batch-size 64

# 4a. Stage S1 — geometric distillation + MRL InfoNCE
python scripts/train_student.py \
  --stage s1 --tier bloom \
  --tokenizer work/tokenizer.json \
  --data work/train_scored.jsonl \
  --output-dir checkpoints/s1 \
  --batch-size 16 --grad-accum 8 --epochs 10 --total-steps 100000 \
  --max-length 256 --teacher-dim 4096 \
  --num-hard-negatives 0 --lr 2e-4 --min-lr 1e-4 \
  --require-teachers

# 4b. Stage S2 — add hard negatives, cross-encoder margin, sparse/ColBERT/self-KD/KoLeo
python scripts/train_student.py \
  --stage s2 --tier bloom \
  --tokenizer work/tokenizer.json \
  --data work/train_scored.jsonl \
  --output-dir checkpoints/s2 \
  --init-from checkpoints/s1/last.pt \
  --batch-size 16 --grad-accum 8 --epochs 5 --total-steps 60000 \
  --max-length 256 --teacher-dim 4096 \
  --num-hard-negatives 1 --lr 5e-5 --min-lr 1e-5 \
  --require-teachers

# 4c. Stage S3 — output QAT + weight QAT polishing (S3 merges checkpoints);
# for Gold use --tier gold (weight_dtype=int4_group128); --weight-qat 1 is default
python scripts/train_student.py \
  --stage s3 --tier bloom \
  --tokenizer work/tokenizer.json \
  --data work/train_scored.jsonl \
  --output-dir checkpoints/s3 \
  --init-from checkpoints/s2/last.pt \
  --batch-size 16 --grad-accum 8 --epochs 2 --total-steps 10000 \
  --max-length 256 --teacher-dim 4096 \
  --num-hard-negatives 1 --lr 1e-5 --min-lr 1e-5 \
  --require-teachers

# Optional: merge 3–5 checkpoints from the same stage/config with SLERP
python scripts/merge_checkpoints.py \
  checkpoints/s3/checkpoint-*.pt checkpoints/s3/last.pt \
  --out checkpoints/s3/merged.pt

# 5. Calibrate per-dimension QAT alpha on held-out query texts
python scripts/calibrate_qat.py \
  --checkpoint checkpoints/s3/merged.pt \
  --tokenizer work/tokenizer.json \
  --texts work/calibration_texts.txt \
  --out checkpoints/s3/calibrated.pt \
  --batch-size 32 --max-length 256 --weight-qat auto

# 6. Evaluate retrieval (per-record JSONL: query, passages/corpus, qrels)
python scripts/evaluate_model.py \
  --checkpoint checkpoints/s3/calibrated.pt \
  --tokenizer work/tokenizer.json \
  --dataset work/eval_retrieval.jsonl \
  --topk 1,5,10 --qat-modes none,int8,binary \
  --weight-qat int8          # use int4_group128 for Gold
# For global pooled-corpus JSONL use --corpus-mode global.

# 7. Export production `.konna` container
python scripts/export_konna.py \
  --checkpoint checkpoints/s3/calibrated.pt \
  --tokenizer work/tokenizer.json \
  --out dist/konna-embed-v1-bloom.konna \
  --fusion-weights 0.5,0.2,0.3
# Gold: config weight_dtype is already int4_group128; blob 6 remains INT8.

# 8. Parity harness: checkpoint (weight QAT) vs `.konna` file
python scripts/parity_test.py \
  --checkpoint checkpoints/s3/calibrated.pt \
  --tokenizer work/tokenizer.json \
  --konna dist/konna-embed-v1-bloom.konna \
  --texts work/parity_texts.txt --atol 1e-5
```

Notes for the GPU operator:
- `score_teachers.py` uses the HF query prompt for the query embedding only;
  passages are embedded without the prompt. `--threshold` (default 0.95) is
  validated to `[0, 1]`; `--max-records 0` writes an empty file safely.
- S1 needs `--keep-vectors` during teacher scoring so `teacher_q/pos/negs`
  exist; `--require-teachers` fails fast if any batch lacks them.
- If resuming, pass the same `--stage` and `--output-dir`; `--resume` restores
  model, alignment map and optimizer. Do not combine `--resume` with
  `--init-from`.
- For Seed/Gold, use `--tier seed` / `--tier gold` (or write a `--config-json`
  from `KonnaConfig.to_dict()`); tokenizer merge count must fit `vocab_size`.
- Expected parameter counts (verified statically): Bloom `22,911,892`, Seed
  `5,836,942`. Bloom INT8 target ~23 MB, Gold INT4 ~12 MB depending on tokenizer
  merge count.

## Static verification performed (no Python/PyTorch in VM)

- Verified header struct `<4sIIIQIIIIIIIIffII5IB3s` is 96 bytes: magic@0,
  version@4, flags@8, pad@12, `file_size` u64@16, dims, f32s, ids, 5 MRL levels,
  dtype byte, 3 reserved bytes; test asserts these byte offsets.
- Verified Bloom/Seed parameter budget breakdown analytically (all parameters
  accounted for, `other == 0`).
- Verified chunked GLA recurrence algebraically matches the naive scan
  (within-chunk `gamma^(i-j)`, cross-chunk `gamma^(i+1) * state`, chunk-end
  `gamma^(L-1-j)` summary and `gamma^L` carry).
- Verified mask handling: padded embeddings zeroed before loop block, masked
  k/v/beta in both scans, zeroed DWConv input, masked pooling and zeroed padded
  ColBERT tokens.
- Verified weight QAT ↔ export scale/rounding parity for INT8, INT4 group-128
  (including padding/odd cols), sparse vectors and ColBERT (always INT8).
- Verified header validation rejects unknown/conflicting flags, non-zero
  padding, even/zero dwconv, non-finite/out-of-range eps/rope/decay, invalid
  MRL ordering, out-of-range task token counts; tokenizer loader rejects
  non-contiguous/duplicate/corrupt merge tables and over-budget vocabularies.
- Verified all scripts' imports/CLI arguments/function signatures against package
  APIs statically, including resume/init-from handling, zero `max_records` and
  validation guards.
- Checks intentionally deferred to GPU: executing `pytest`, smoke forward,
  full training/export/parity runs.

## Known limitations / follow-ups

- `self_kd_loss` now uses the head temperatures `(tau, tau_sparse,
  tau_colbert)`; dense/sparse are cosine/dot in [-1,1] while ColBERT MaxSim is a
  sum over query tokens, so keep its temperature tuned (`tau_colbert` default
  0.05).
- Checkpoints do not yet persist Python's `random.Random` state across resume;
  epoch/batch determinism is preserved via `StratifiedBatchSampler`, while
  hard-negative sampling RNG restarts from `seed` on resume.
- SLERP is iterative pairwise for 3+ checkpoints (not an exact spherical
  barycentre); scalar/1-D tensors are interpolated as one vector.
- No C runtime / Android integration yet (explicitly out of scope for this
  coding phase).
