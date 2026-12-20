# Kanikonna — Master Design & Reference Document

> **Purpose of this file.** This is the single source of truth for the Kanikonna project. It is written to be **self-contained**: it includes the distilled evidence from the `Reference/` R&D kit, the full architecture specification, the complete training and distillation recipes, the production inference-package specification, evaluation protocol, and risk register. A future agent should be able to read only this file and continue the work without re-ingesting the raw model files.
>
> **Status:** Design complete, not yet implemented.
> **Last updated:** 2026-12-08.

---

## Table of contents

0. [How to use this document](#0-how-to-use-this-document)
1. [Source-material index (what is in `Reference/`)](#1-source-material-index)
2. [Evidence base: the 16 model families](#2-evidence-base-the-16-model-families)
3. [Architecture evolution (2013–2026)](#3-architecture-evolution-20132026)
4. [The 8 failure modes (anti-goals)](#4-the-8-failure-modes-anti-goals)
5. [The blueprint's winning ingredients](#5-the-blueprints-winning-ingredients)
6. [Thesis, scope, and target metrics](#6-thesis-scope-and-target-metrics)
7. [Kanikonna — full architecture specification](#7-kanikonna--full-architecture-specification)
8. [Distillation design](#8-distillation-design)
9. [Training recipe — complete](#9-training-recipe--complete)
10. [Dataset manifest](#10-dataset-manifest)
11. [Production inference package — complete specification](#11-production-inference-package--complete-specification)
12. [Evaluation protocol and ablations](#12-evaluation-protocol-and-ablations)
13. [Roadmap and milestones](#13-roadmap-and-milestones)
14. [Risk register (extended)](#14-risk-register-extended)
15. [Open decisions](#15-open-decisions)
16. [Glossary](#16-glossary)
17. [Naming and versioning policy (final)](#17-naming-and-versioning-policy-final)

---

## 0. How to use this document

- **§1–§5** are the *evidence*: condensed facts extracted from the kit. Do not re-read `Reference/` unless a specific raw detail (e.g. an exact upstream README table) is needed.
- **§6–§9** are the *design*: what to build and how to train it.
- **§10–§11** are the *implementation contracts*: data list and the binary/API spec for the dependency-free runtime.
- **§12–§15** are *process*: how to evaluate, the schedule, risks, and undecided choices.

**Naming convention in this project:**
- Teacher = any large pretrained model that provides supervision.
- Student = Kanikonna (the 23 MB model we train).
- `.konna` = the proprietary quantized weight/tokenizer file consumed by `libkonna`.
- "Seed" / "Bloom" / "Gold" = the three size tiers of the student (§7.11).

---

## 1. Source-material index

The kit was unzipped from `open_source_embedding_models_rd_kit_2026.zip` into `/root/Konna/Reference/` (244 files). Structure:

| Path | Content | Use |
|---|---|---|
| `Reference/architecture_evolution_and_blueprint.md` | 2026 R&D synthesis. Part I evolution 2013–2026; Part II 8 failure modes; Part III `NextEmbed-v1` blueprint. | The "why" and north star. §3–§5 below are condensed from it. |
| `Reference/models_comparison.csv` / `.json` | Side-by-side table: params, backbone, attention, pooling, context, dim, MRL, retrieval modes, license, MTEB/RTEB scores, VRAM, vector storage. | Decision matrix. §2 condensed from it. |
| `Reference/models/<family>/<family>.md` | Curated R&D deep-dive (60–82 lines): config numbers, forward pass, pooling/projection, training recipe, prompt format, benchmarks, flaws. | Per-model evidence. §2 condensed from these. |
| `Reference/models/<family>/README.md` | Upstream Hugging Face model card (sometimes huge, e.g. E5-Mistral ~7k lines), plus per-variant READMEs. | Raw source only; rarely needed. |
| `Reference/models/<family>/config.json`, `modules.json`, `tokenizer_config.json`, etc. | Raw artifacts. | Only for exact config lookups not captured in §2. |

**16 families tracked:** all-minilm-l6-v2, bge-en-v1.5, bge-m3, e5-mistral-7b-instruct, embeddinggemma, granite-embedding-r2, gritlm-7b, harrier-oss-v1, jina-embeddings-v4-v5, nemotron-3-embed-8b, nomic-embed-text-v1.5, nv-embed-v2, octen-embedding-8b, pplx-embed-v1-4b, qwen3-embedding, snowflake-arctic-embed-m-v2.0.

---

## 2. Evidence base: the 16 model families

Compact evidence table. "Lesson" is what Kanikonna takes from each.

| # | Family | Size / arch | Attention | Pooling | Context | Scores | Flaws → Lesson |
|---|---|---|---|---|---|---|---|
| 1 | **all-MiniLM-L6-v2** (2021, Apache-2.0) | 22.7M `BertModel`, 6L/384d/12h | bidirectional, 30.5k uncased WP | mean + L2 | 128 trained / 256 hard cap | MTEB-En-v2 #150, Ret .4292; RTEB #85 | Truncation, no hard neg, English-only → **baseline paradigm only**. |
| 2 | **BGE-en-v1.5** (2023, MIT) | base 109.5M (12L/768d) / large 335.1M (24L/1024d) `BertModel` | bidirectional 512 abs | **CLS** + L2 | 512 | En-v1 base 63.55 / large 64.23 | RetroMAE + contrastive + mined hard neg; κ recalib 0.01→0.02 fixes anisotropy. 512 cap, uncased, no MRL → **RetroMAE-style pretrain + hard neg; but retire vanilla BERT**. |
| 3 | **BGE-M3** (2024, MIT) | ~568M `XLMRobertaModel`, 24L/1024d/16h, 250k SP vocab | bidirectional full, no RoPE | dense CLS / sparse `W_lex`(1024×1)+ReLU / ColBERT `W_col`(1024×1024) | 8192 learned | Multi-v2 59.56; RTEB 58.93; hybrid much stronger | Fusion 0.4 dense + 0.2 sparse + 0.4 colbert; self-KD over modes; 250k vocab ≈45% params, 1024-d/token late interaction heavy, no MRL → **tri-modal head + self-KD, but compact heads and tiny vocab**. |
| 4 | **E5-Mistral-7B-Instruct** (2023, MIT) | 7.11B `MistralModel`, 32L/4096d, GQA 32:8, 14,336 SwiGLU | causal, 4k SWA, trained 4096 | last-token `</s>` + L2 | 32k configured / 4k effective | MTEB-En-v1 SOTA 66.63 at release; RTEB 59.87 | Skipped weak pretrain; 500k GPT-4 synthetic + 1.3M public; LoRA r=16, τ=.02, batch 2048; mandatory `Instruct:\nQuery:` → **synthetic data + LoRA efficient; causal/last-token/instructions are liabilities**. |
| 5 | **EmbeddingGemma** (v1 2025 gated / v2 Oct 2026 Apache-2.0) | v1 303M `Gemma3TextModel` bidir 24L/768d; v2 744M total = 270M text (512→768 proj) + 170M vision + 300M audio, Gemma-4 bidir, 262k vocab | bidir, local 4Q/2KV + global 1KV (5:1) | mean (incl. soft tokens) + L2; MRL 768/512/256/128 | 2048 (v1) / 8192 (v2) | v1 En-v2 69.67, Multi 61.14, Code 68.76; v2 card 68.46 / leaderboard 67.53 | Encoder-decoder bidirectional warm start; **geometric distillation from Gemini**; **KoLeo**; checkpoint soup; structured prefixes; **v2 must not run float16** → **geometric distillation + KoLeo + merge; BF16-safe**. |
| 6 | **Granite-Embedding-R2** (2025/26, Apache-2.0) | small 47.7M (12L/384d/1536 GeGLU), english 149M (22L/768d/1152 GeGLU) `ModernBertModel`, 50,368 vocab | bidir alternating local(128)/global(every 3rd), RoPE, no bias, FlashAttn-2 unpadding | CLS, **no Normalize module → must pass `normalize_embeddings=True`** | 8192 | english En-v2 62.8, BEIR 53.1, CoIR 55.3, LongEmbed 67.8, ~144 docs/s H100; small 61.1, ~199 docs/s | 100% enterprise-cleared data, zero MS-MARCO; 4-stage ret-pretrain→contrastive+hard-neg→KD→merge → **ModernBERT-style efficiency + provenance; no-normalize footgun to avoid**. |
| 7 | **GritLM-7B** (2024, Apache-2.0) | 7.24B `MistralForCausalLM` + custom code, 32L/4096d | dual-mode `is_causal`: False=embed (bidir), True=generate | instruction-excluded mean + L2 | 32k / 4k SWA | En-v2 67.07, Multi 60.92, RTEB 67.24 | GRIT loss λ_Rep·InfoNCE + λ_Gen·NTP; full fine-tune; embed/gen serving mismatch, forked code → **unified loss idea, but avoid weight fork and serving impedance**. |
| 8 | **harrier-oss-v1** (Mar 2026, MIT, 94 langs) | 270M Gemma3 (18L/640d/MQA4:1/512 SWA), 0.6B Qwen3 (28L/1024d/GQA16:8), 27B Gemma3 (62L/5376d/GQA32:16) | causal (Gemma SWA + global 5:1) | last-token + L2; no MRL | 32k eval | 27B Multi-v2 **74.27 (#1)**; 0.6B Multi-v2 69.01 (#10), En Ret 58.45 | Heterogeneous backbones; **cross-architecture distillation** from 27B; 27B = 54 GB bf16, 21.5 GB/1M FP32 vectors; no shared space → **distill across sizes; do not copy heterogeneous/no-shared-space flaw**. |
| 9 | **Jina v4/v5** (2025/26, **CC BY-NC**) | v4 3.75B Qwen2.5-VL VLM (2048d); v5-small 596M Qwen3-0.6B-Base; v5-nano 212M EuroBERT-210m bidir | v4 M-RoPE 32k/128k; v5 small causal, nano bidir | v4 mean + ColPali multi-vector; v5 small last-token, nano mean; MRL | 32k/128k | v5-small En-v2 71.7 (card), v4 RTEB 71.05 | **Task-specific LoRA adapters** (retrieval/matching/clustering/classification/code) — different tasks = different vector spaces, cannot mix in one index; v5 distilled from Qwen3-4B + binary robustness → **task adaptation useful, but must keep one shared space**. |
| 10 | **Nemotron-3-Embed-8B** (Jul 2026, OpenMDW-1.1) | 7.95B `Ministral3Model`, 34L/4096d, GQA32:8, 14,336 SwiGLU, 131k vocab, RoPE 1M | **full bidirectional**, no SWA | **mean** + L2, MRL by prefix | 32k configured (262k pos) | **RTEB 78.46 (#1 open, #2 overall)**; 15.9 GB bf16 | Ministral-3-8B converted to bidir; 50M+ samples, 34 langs; simple mean beats latent head; 3.5-Embed freezes text tower for text-space compatibility → **clean bidirectional conversion + mean pool + shared space; retrieval-specialized weakness is our chance on general MTEB**. |
| 11 | **Nomic-Embed-Text-v1.5** (2024, Apache-2.0) | 136.7M `NomicBertModel` remote code, 12L/768d/3072 SwiGLU, 30,528 vocab | bidir FlashAttn, Dynamic-NTK RoPE base 1000, trained 2048→8192 | mean, **no Normalize**; non-standard MRL: LayerNorm *before* slice then re-L2 | 8192 (extrapolated) | En-v1 62.28@768 → 56.10@64 (~98% at 3× smaller) | Fully open data/code; **Matryoshka loss**; mandatory prefixes `search_query:`/`search_document:`/`clustering:`/`classification:` → **MRL yes, but standard slice→L2; avoid NTK extrapolation and prefix dependence**. |
| 12 | **NV-Embed-v2** (2024, **CC BY-NC**) | 7.85B = 7.11B bidir Mistral + ~740M Latent Attention (512×4096 latents), 4k SWA | bidirectional (no causal mask), eager attn | Latent Attention → instruction-masked mean + L2 | 32k / 4k SWA | En-v2 69.81, Multi 56.29, RTEB 62.03 | 2-stage contrastive; **positive-aware hard-neg mining filtering false neg >95% of positive score**; LoRA backbone + full latent head; right-padding required → **FN-aware mining yes; drop the latent head (NVIDIA itself did)**. |
| 13 | **Octen-Embedding-8B** (Dec 2025/Jan 2026, Apache-2.0) | 7.57B `Qwen3Model`, identical to Qwen3-8B, LoRA merged | causal | last-token + L2; inherits Qwen3 MRL | 32k | RTEB 80.45 at launch (#1 then; Oct #3 overall, #2 open); Private 81.57 > Public 79.53 | Vertical-domain LoRA (legal/finance/healthcare/code/SQL) + regularizer; doc prefix `"- "` workaround for EOS artifact → **vertical post-training works; avoid causal and the `"- "` quirk by fixing tokenizer**. |
| 14 | **pplx-embed-v1-4b** (Feb 2026, MIT) | 4.02B `PPLXQwen3Model` custom, 36L/2560d, RoPE 1M, `mask_token` artifact | **bidirectional** (`is_causal=False`) via masked-diffusion adaptation | mean → **FlexibleQuantizer STE·tanh: INT8 or binary**; outputs **unnormalized** → cosine/Hamming | 32k | Multi-v2 Retrieval nDCG@10 **69.66 INT8** vs FP32 Qwen3-4B 69.60 → 4× less storage | **Masked-diffusion continued pretraining teaches bidirectionality without unmasking shock; native QAT in forward pass; zero instructions** → **core of our design**. |
| 15 | **Qwen3-Embedding** (Jun 2025, Apache-2.0) | 0.6B/4B/8B `Qwen3ForCausalLM`, 151k vocab, RoPE 1M, QK-Norm + SwiGLU | causal GQA | last-token (include_prompt) + L2, MRL 32→d | 32k eval (40,960 pos) | 8B En-v2 75.22 / Multi 70.58 / RTEB 75.47; 0.6B En 70.70 (Ret 61.83) | 3-stage: ~150M synthetic weak pairs (Qwen3-32B persona prompting) → ~7M curated + 12M filtered synthetic SFT with **improved InfoNCE** (adds q-q, d-d, in-batch-d negatives masked by false-neg margin s+0.1) → **SLERP merge**; English instructions even for non-English → **best open default; avoid causal/dense-only/instruction overhead**. |
| 16 | **Snowflake-Arctic-Embed-m-v2.0** (Nov 2024, Apache-2.0) | 305M `GteModel` custom, 12L/768d/3072 gated MLP, 250,048 XLM-R vocab, RoPE 160k | bidir FlashAttn unpadding | CLS + L2, MRL 768/256, INT8-friendly | 8192 | MTEB-v2 Retrieval(10) 58.4, Table IR 80.75, LongEmbed 55.4, CoIR 52.2 | **Source-stratified batching** + balanced EN/multilingual mix + curriculum + positive-aware hard neg + Matryoshka; query prefix `query:` → **batching and retrieval-focused data yes; 250k vocab = 63% params, so tiny vocab instead**. |

### 2.1 Decision matrix distilled from the comparison CSV

- Best open RTEB: Nemotron-3-Embed-8B 78.46 (Octen 80.45 at launch, later #3).
- Best MTEB-Multi overall: harrier-27b 74.27 (#1) — impractical (54 GB).
- Best Apache-2.0 default: Qwen3-Embedding-8B / 4B.
- Best sub-1B: Qwen3-0.6B (Eng retrieval 0.6183), harrier-0.6b (Multi 69.01).
- Best modern small encoder: Granite-Embedding-R2, Snowflake Arctic-m-v2, EmbeddingGemma.
- Best storage-efficient: pplx-embed-v1 (native INT8/binary).
- **None of them is simultaneously tiny (<30 MB), bidirectional, MRL, QAT, and hybrid — that gap is Kanikonna.**

---

## 3. Architecture evolution (2013–2026)

- **Era 1 — static vectors & early Siamese (2013–2022).** Word2Vec/GloVe/FastText (bag-of-words, no polysemy/order) → BERT/Sentence-BERT (`all-MiniLM-L6-v2`): Siamese `BertModel`, mean pooling + L2, `MultipleNegativesRankingLoss` over 1.17B pairs, ~10 ms CPU ANN — but 128–256 token truncation, uncased 30.5k WP, random-only in-batch negatives.
- **Era 2 — retrieval pretraining, long context, hybrid heads (2023–2024).** BGE-en-v1.5 (RetroMAE + massive-batch contrastive), Nomic (RoPE + Matryoshka, 8192), Snowflake Arctic (GTE multilingual), Granite R2 (ModernBERT alternating local/global), BGE-M3 (dense+sparse+ColBERT, self-KD).
- **Era 3 — causal/LLM-backed embedders (2023–2024).** E5-Mistral (synthetic data + LoRA leapfrogs BERT), GritLM (unified embed+generate), NV-Embed-v2 (remove causal mask + latent attention).
- **Era 4 — 2025–2026 frontier.** Qwen3/Octen (scale + SLERP merge + vertical LoRA), harrier/Jina-v5 (cross-size/task distillation), pplx-v1 (masked-diffusion bidirectionality + native QAT, zero instructions), Nemotron (clean bidirectional conversion + mean pool + compatible text spaces), EmbeddingGemma / pplx-v2 (modular, selectively loadable multimodal, asymmetric deployment).

**Trajectory:** bigger → causal LLM → bidirectional adaptation + distillation + quantization + modular/asymmetric. Kanikonna sits at the extreme of that trajectory: *all the techniques, minimum size*.

---

## 4. The 8 failure modes (anti-goals)

These are the recurring failures the blueprint says to engineer around. Each has a direct design response in Kanikonna.

| # | Failure mode | Kanikonna response |
|---|---|---|
| 1 | **Causal-attention bottleneck** (left-to-right cannot see future tokens for full-document meaning) | Bidirectional linear attention / bidirectional SSM scan (§7.6). |
| 2 | **32k single-vector bottleneck** (chunking often beats whole-doc vectors) | ColBERT head + chunk-friendly scoring; train on chunked long docs (§10). |
| 3 | **Lexical / ID / temporal / negation blind spots** | Hashed char n-gram sparse head (§7.3); train with lexical/ID-heavy negatives. |
| 4 | **Instruction-prefix fragility & pipeline drift** | Zero prefix or one learned task token only (§7.2); no long natural-language instructions. |
| 5 | **Vector storage / memory explosion; missing MRL/QAT** | MRL 640→32 + INT8/binary vectors + INT8/INT4 weights (§7.8, §7.11). |
| 6 | **Numerical/framework fragility** (fp16 NaNs, unnormalized outputs, forked `modeling_*.py`) | BF16-safe norms; cosine is the only public score; **no custom HF code at inference** (own C engine). |
| 7 | **Benchmark contamination / task-mix distortion** | Deduplicate against eval sets; report retrieval-focused MTEB-v2/RTEB, not gaming classification/STS (§12). |
| 8 | **Licensing + re-indexing lock-in** | Apache-2.0-only training data and model; stable shared space with MRL so index can be re-cut without re-indexing. |

---

## 5. The blueprint's winning ingredients

The `NextEmbed-v1` blueprint's recommended combination, and how Kanikonna implements each:

| Blueprint winner | Kanikonna implementation |
|---|---|
| Bidirectional diffusion-adapted backbone | Bidirectional linear-attention / Mamba-2-style SSD looped block (§7.5–§7.6). We adapt from a bidirectional teacher via geometric distillation rather than doing full diffusion pretraining ourselves (cheaper). |
| Mean pooling | Masked mean pooling (§7.7). |
| MRL + native QAT | 640/320/160/80/32 with re-L2 + STE-tanh INT8/binary (§7.8). |
| Dense + sparse + compact ColBERT | Three heads, compact dims (§7.7). |
| FN-masked InfoNCE + self-KD + KoLeo | Composite loss (§9.5). |
| Positive-aware mined hard negatives | NV-Retriever style with 0.95 filter (§9.2). |
| Source-stratified batching | Every batch mixes domains/languages (§9.3). |
| Short/zero prefixes | Zero prefix / single task token (§7.2). |
| Apache-2.0 shared-space asymmetric deployment | Single shared space, 3 size tiers, INT8/INT4 (§7.11). |

---

## 6. Thesis, scope, and target metrics

**Thesis.** A 7B embedder is not "7B× better" at retrieval; most parameters memorize world knowledge. The output is one vector (768–4096 numbers) — a much lower-dimensional function than next-token prediction. Therefore a 25M student can **mimic the teacher's output geometry** given enough high-quality distillation data. Parameter count ≠ function complexity for the embedding task.

**Scope.**
- In: general-purpose text embeddings for retrieval, clustering, STS, classification; dense + sparse + late-interaction; English + 100 languages + code; ≤32k context via chunking.
- Out: image/audio towers (modality can be added later as separate selectively-loadable encoders in the same space); cross-encoder reranking at inference; generate-and-embed unification.

**Target metrics (Bloom tier, 23 MB):**

| Metric | Target | Reference points |
|---|---|---|
| MTEB-v2 English | 68–72 | Qwen3-0.6B 70.70, NV-Embed-v2 69.81 |
| MTEB-v2 Multilingual | 62–66 | Qwen3-0.6B 64.33, Granite-R2-multi ~? |
| RTEB | 70–74 | Qwen3-8B 75.47, Nemotron-8B 78.46 |
| Retrieval nDCG@10 (10 datasets) | ≥60 | Qwen3-0.6B 61.83 |
| Model size | 23 MB (Bloom), 12 MB (Gold INT4), 6 MB (Seed) | — |
| Query latency (phone CPU, 256 tok) | <1 ms | harrier/Granite ~ms |
| Vector size | 640 B INT8 / 80 B binary @ full dim; down to 32 B / 4 B @ MRL-32 | 4096-d FP32 = 16 KB (Qwen3-8B) |
| RAM at runtime | ~30 MB | — |
| Runtime deps | zero | — |

**Explicit non-target:** beating Nemotron-3-Embed-8B's 78.46 RTEB at 20 MB. Goal is 90–95% of frontier quality at ~1/30th the cost.

---

## 7. Kanikonna — full architecture specification

### 7.1 End-to-end data flow

```
raw UTF-8 bytes
   │
   ├── byte-BPE tokenizer (vocab 24,576, byte fallback) ──────┐
   │                                                         │
   └── char n-gram hash (3–5 grams → 131,072 buckets,        │
        signed hashing, learned int8 weights) ──► sparse head │
                                                              ▼
                    ┌───────────────────────────────────────────────┐
                    │ token embedding E ∈ R^(V×d), V=24576, d=640  │
                    │ + RoPE (θ=1e6) applied per head              │
                    │                                             │
                    │ LOOPED BLOCK L (shared) × 12:               │
                    │   h' = h + g_s · Attn(LN(h))   [step gate]  │
                    │   h'' = h' + g_s · FFN(LN(h'))             │
                    │   Attn = gated linear attention + DW-conv7  │
                    │   bidirectional: forward + backward scans   │
                    └───────────────────────────────────────────────┘
                                          │
              ┌───────────────────────────┼───────────────────────────┐
              ▼                           ▼                           ▼
       masked mean pool            sparse: ReLU(Wlex·h)        ColBERT: Wcol·h (128d)
              │                           │                           │
       MRL slice + re-L2             lexical vector               INT8 per-token vecs
       INT8 QAT vector                (SPLADE-like)               (MaxSim scoring)
              └───────────────┬───────────┴───────────────────────────┘
                              ▼
       score = 0.5·cosine(dense) + 0.2·dot(sparse) + 0.3·MaxSim(colbert)
       (dense also supports Hamming on binary output)
```

### 7.2 Tokenizer specification

- **Type:** byte-level BPE (GPT-2 style) with byte fallback.
- **Vocab size:** 24,576 merges + 256 byte tokens + specials → cap at 24,576 total (exact count fixed in header).
- **Special tokens:** `<pad>=0`, `<bos>=1`, `<eos>=2`, `<unk>=3`, plus **one learned task token per task family** (retrieval-query, retrieval-doc, clustering, classification, STS, code) — total ≤16 specials.
- **Normalization:** NFC Unicode, no lowercasing (case-preserving), no whitespace stripping. Byte fallback guarantees any UTF-8 input is encodable.
- **Training:** train byte-BPE on the §10 corpus with a 24,576 merge budget using BPE dropout 0.1 for robustness.
- **Max sequence length:** 2,048 tokens at inference (linear attention makes this cheap; docs beyond that are chunked).
- **Why not 250k vocab:** the embedding table would dominate parameters (BGE-M3 45%, Snowflake 63%). 24,576 × 640 = 15.7M params = 15.7 MB INT8 — acceptable; a 250k table at 640d would be 160M params = 160 MB.

### 7.3 Hashed character n-gram sparse path

- Extract all character n-grams for n ∈ {3,4,5} from the raw (pre-tokenization) string, including word boundaries.
- **Hash:** 32-bit FNV-1a (or xxHash32) with a fixed seed stored in the header. Signed hashing: use one high bit as sign to reduce collisions.
- **Buckets:** 131,072 (`2^17`), each with a learned INT8 weight (initialised 0, trained with gradients through the sparse loss).
- **Feature value:** binary presence + optional log term frequency; value added into bucket with sign.
- **Output:** `s = ReLU(W_lex · h_pool)` gives a learned dense-to-sparse projection aligned to the same buckets, fused with the hash features: `sparse_vec = hash_features + s` (then ReLU, L2).
- **Scoring:** dot product; analogous to SPLADE/BM25. This path covers rare IDs, codes, names, dates, negation — the lexically blind spots of pure neural encoders — at ~0.13 MB and O(len) lookup.

### 7.4 Token embedding + RoPE

- `E ∈ R^(24,576 × 640)` — stored INT8 with per-row scale (scale in float16).
- Add learned step-independent position signal via **RoPE** with θ = 1,000,000, applied per head in the linear-attention kernel (see §7.6). RoPE is applied to the *recurrent state* consistently in both forward and backward scans.
- No learned absolute position embeddings (saves params, supports 2k+ context).

### 7.5 Looped block — exact math

One shared block `L` is applied `N_loop = 12` times with a learned per-step scalar gate `g_s` (s = 1..12, stored as 12 floats):

For step s, hidden `h ∈ R^T×640`:

1. `u = LN₁(h)` (RMSNorm, learned gain 640 params).
2. **Attention branch:** `a = GatedLinearAttn(u)` + `DWConv7(u)` (depthwise conv, kernel 7, 640 weights).
3. `h ← h + g_s · a`.
4. `v = LN₂(h)`.
5. **FFN:** `f = W_down(SwiGLU(W_gate·v ⊗ W_up·v))`, with `W_gate, W_up ∈ R^(2560×640)`, `W_down ∈ R^(640×2560)`.
6. `h ← h + g_s · f`.

Total unique block params: RMSNorms 1,280 + QKV/gate projections ~1.05M + output proj 410k + DWConv 4.5k + FFN 3.28M ≈ **4.75M**; plus attention state projections → budgeted 7.0M in §7.11 (includes all sub-projections). Shared ×12 → effective depth 12 layers at 1 block's parameter cost.

**Why loop:** depth without parameters; per-step gates let early steps specialize lexically and late steps semantically; supports "unroll length" curriculum during training (start 4 steps, grow to 12).

### 7.6 Bidirectional linear attention / SSM

Full O(T²) softmax attention is the wrong trade at 23 MB. Two implementation options (choose per backend):

**(A) Gated linear attention (GLA):** for each head, compute queries q, keys k, values v, a data-dependent gate `β = sigmoid(W_β·u)`. Recurrent state `S_t = β_t · (k_t ⊗ v_t) + γ · S_{t-1}` with decay γ; output `o_t = q_tᵀ S_t / (q_tᵀ z_t + ε)` where `z_t = β_t k_t + γ z_{t-1}` is a normalizer. Run **two scans** — one left→right, one right→left — and concatenate/sum the outputs → bidirectional. O(T·d²) time, O(T·d) memory, parallelizable with chunked scan.

**(B) Mamba-2 / SSD bidirectional:** use the state-space duality formulation (selective scan as structured matmul), run forward and backward passes with separate parameters (or shared + direction embedding), fuse outputs. Same O(T) cost, strong long-range modeling.

**Decision (§15 open decision D1):** start with (A) GLA for simpler SIMD kernels; keep (B) as an ablation. Both satisfy the bidirectional anti-goal and the O(T) requirement for 2k context.

**RoPE in linear attention:** apply RoPE to q and k before forming the outer product; for the recurrent state this makes the state position-aware. θ=1e6.

### 7.7 Pooling and heads

1. **Masked mean pooling:** `p = Σ_t m_t h_t / Σ_t m_t`, where `m_t` excludes padding and the task token (include_prompt=false equivalent). Mean pooling chosen over CLS/last-token (kit evidence: bidirectional + mean pool is the cleanest, cf. Nemotron).
2. **Dense head:** `d = L2(MRL_slice(p, k))` for k ∈ {640,320,160,80,32}.
3. **Sparse head:** `s = ReLU(W_lex·p)` fused with hashed n-gram features (§7.3).
4. **ColBERT head:** `c_t = L2(W_col·h_t)`, `W_col ∈ R^(640×128)`. Store as INT8 per token; score with MaxSim `Σ_t max_j c_t·c'_j`.
5. **Fusion:** `score = 0.5·cosine(d) + 0.2·dot(s) + 0.3·MaxSim(c)`. Weights tuned on dev retrieval set; a dense-only mode is exposed for standard ANN indexes.

### 7.8 MRL and native QAT

- **MRL:** slices 640/320/160/80/32; after slicing, re-L2-normalize (standard recipe, unlike Nomic's LayerNorm-before-slice footgun). Trained with Matryoshka loss across all widths simultaneously.
- **Output QAT (pplx-style):** instead of a Normalize module, use `FlexibleQuantizer`:
  - INT8: `q = clamp(round(tanh(z/α)·127), -127, 127)` with straight-through estimator (STE) so gradients flow.
  - Binary: `q = sign(tanh(z/α))` with STE; packed via `np.packbits` → 32× compression.
  - `α` is a learned per-dimension temperature (640 params).
  - **Outputs are unnormalized** — cosine similarity (or Hamming for binary) is the *only* supported score. Documented as an API invariant (anti-goal #6).
- **Weight QAT:** INT8 per-channel symmetric quantization for all matmuls, simulated in forward during training with STE; INT4 group-wise (group=128) for the Gold tier.
- **KoLeo regularizer** applied to the pre-quantization dense vectors to keep them uniformly spread on the hypersphere, preserving quantization robustness.

### 7.9 Loss functions (summary)

See §9.5 for full formulas. Summary: MRL-masked InfoNCE + QAT loss + sparse lexical loss + ColBERT MaxSim loss + self-KD + KoLeo.

### 7.10 Exact hyperparameters

| Parameter | Value |
|---|---|
| `d_model` | 640 |
| `n_loop` | 12 (shared) |
| `n_heads` | 8 |
| `head_dim` | 80 (640/8) |
| `ffn_dim` | 2560 (SwiGLU) |
| `vocab_size` | 24,576 |
| `max_seq_len` | 2,048 |
| `rope_theta` | 1,000,000 |
| `hash_buckets` | 131,072 |
| `colbert_dim` | 128 |
| `dropout` | 0.0 (inference); 0.05 train |
| `attn_gate_decay γ` | learned per head, init 0.95 |
| `dwconv_kernel` | 7 |
| `MRL dims` | 640, 320, 160, 80, 32 |
| `QAT mode` | INT8 STE-tanh (default), INT4 group128 (Gold), binary (optional) |
| `precision train` | BF16 (never FP16 — anti-goal #6) |
| `norm` | RMSNorm, eps 1e-6 (rounded to float16 in config/header: 1.0133e-6) |
| `pooling` | masked mean |
| `fusion weights` | 0.5 dense / 0.2 sparse / 0.3 ColBERT |
| `task tokens` | ≤16 |

### 7.11 Size tiers

| Tier | Config | Params | Weight size | Use |
|---|---|---:|---:|---|
| **Seed** | d=384, 8 loops, vocab 8,192, FFN 1536 | ~6M | ~6 MB INT8 | micro-edge, WASM, keyboard |
| **Bloom** | d=640, 12 loops, vocab 24,576, FFN 2560 | ~23M | **23 MB INT8** | flagship tiny; primary target |
| **Gold** | Bloom config, INT4 group128 weights | ~23M | **~12 MB** | when every MB matters |

All tiers **share the same embedding space geometry** (student tiers distilled from the same teacher via the same alignment map) — asymmetric deployment: Bloom builds the index, Seed/Gold encodes queries.

### 7.12 Parameter budget derivation (Bloom)

| Component | Formula | Params | INT8 |
|---|---|---:|---:|
| Token embedding | 24,576 × 640 | 15,728,640 | 15.7 MB |
| Loop block: q/k/v/gate/β projections | ~4 × 640×640 + head gates | ~1.6M | 1.6 MB |
| Loop block: output proj | 640×640 | 410k | 0.41 MB |
| Loop block: DWConv7 | 640×7 | 4.5k | 4.5 KB |
| Loop block: SwiGLU FFN | (2×640×2560) + (2560×640) | 3.28M | 3.28 MB |
| RMSNorm gains ×2 | 2×640 | 1.3k | 1.3 KB |
| Step gates | 12 | 12 | — |
| Sparse head + hash table | 640×1 + 131,072×1 | 131.7k | 0.13 MB |
| ColBERT proj | 640×128 | 82k | 0.08 MB |
| QAT α + scales | ~640 + per-channel scales | ~1k | ~1 KB |
| **Total** | | **≈ 23.1M** | **≈ 23 MB** |

INT4 halves weight storage to ~12 MB; vectors additionally 640 B (INT8) or 80 B (binary) per document at full dim.

---

## 8. Distillation design

### 8.1 Teacher stack

| Teacher | What it provides | Target output |
|---|---|---|
| Nemotron-3-Embed-8B | Clean bidirectional + mean-pool quality; RTEB 78.46 | 4096-d dense vector |
| Octen-Embedding-8B | Strongest retrieval (RTEB 80.45 at launch); vertical-domain robustness | 4096-d dense vector |
| Qwen3-Embedding-8B | Best overall open MTEB (75.22 En / 70.58 Multi) | 4096-d dense vector |
| BGE-M3 | Sparse lexical + ColBERT multi-vector behavior | sparse scores + 1024-d token vectors |
| Cross-encoder reranker (bge-reranker-v2-m3 / 7B) | Fine-grained relevance oracle, much stronger than any bi-encoder | per-pair relevance logit / token-level signals |

All teachers are **frozen**, run **offline** to precompute supervision. Their cost never affects production.

### 8.2 Geometric distillation (student → teacher space)

Learn an alignment map `A: R^640 → R^4096` (a single linear layer + LayerNorm, ~2.6M params, **training-only**, discarded at export) mapping student pooled vector `p` to teacher space. For each pair (q, d) with teacher vectors `(t_q, t_d)`:

- Angular alignment: `L_align = 1 - cos(A(p_q), t_q) + 1 - cos(A(p_d), t_d)`.
- Relational alignment: preserve the teacher's similarity structure — `L_rel = Σ (cos(A(p_i),A(p_j)) - cos(t_i,t_j))²` over in-batch pairs.
- InfoNCE in teacher space: `L_tea = -log exp(cos(A(p_q),t_d+)/τ) / Σ_j exp(cos(A(p_q),t_j)/τ)`, τ=0.02.

This is far more sample-efficient than vocabulary-logit distillation because the target space is 4096 numbers rather than 150k logits (EmbeddingGemma proved geometric distillation from Gemini works).

### 8.3 Cross-encoder distillation

For each (q, d⁺, hard d⁻) triplet:
- Teacher cross-encoder produces relevance logits `r⁺ = CE(q,d⁺)`, `r⁻ = CE(q,d⁻)`.
- Distill **margins**: `L_ce = max(0, (r⁻ - r⁺) + margin - (cos(q,d⁻) - cos(q,d⁺)))` — the student must reproduce the teacher's preference ordering with margin.
- Optional token-level: use cross-encoder attention to weight which document tokens matter, supervising the ColBERT head's per-token scores.

### 8.4 Self-KD (BGE-M3 style)

The student's own three heads act as an ensemble teacher:
- Dense teacher scores + sparse scores + ColBERT MaxSim scores are combined into a soft ensemble distribution over in-batch documents.
- Each individual head is trained to match the ensemble (mutual distillation), so all three modes agree.

### 8.5 Distillation weights and temperatures

| Hyperparameter | Value |
|---|---|
| InfoNCE temperature τ | 0.02 (E5/Qwen3 convention) |
| Teacher-space τ | 0.02 |
| Alignment map dim | 4096 (training-only) |
| λ_align | 1.0 |
| λ_rel | 0.5 |
| λ_tea | 1.0 |
| λ_ce (cross-encoder) | 1.0 |
| λ_selfKD | 0.5 |
| False-negative filter threshold | 0.95 × positive score (NV-Retriever) |
| Qwen3-style q-q/d-d margin | +0.1 |

---

## 9. Training recipe — complete

### 9.1 Data mixture

| Source | Approx. pairs | Weight | Purpose |
|---|---:|---:|---|
| MS MARCO passage | 8M | 0.20 | dense retrieval core |
| MIRACL, NQ, HotpotQA, TREC DL | 4M | 0.15 | open-domain QA retrieval |
| Synthetic queries (persona prompting, GPT-4/Claude) | 10M | 0.25 | diversity, long-tail, 100+ langs (E5-Mistral recipe) |
| Code (CodeSearchNet, SQL, StackExchange) | 3M | 0.08 | code retrieval |
| Mined hard negatives (from teachers) | 10M | included above | discrimination |
| Vertical domains (legal, finance, healthcare) | 2M | 0.05 | Octen-style robustness |
| Long-document chunk pairs (MLDR, MTRAG) | 2M | 0.05 | chunking / 2k context |
| Clustering / STS / classification labeled | 3M | 0.12 | general MTEB tasks |
| Lexical/ID/negation-focused synthetic | 2M | 0.10 | anti-goal #3 |

Total ≈ 40M interaction pairs across stages. All data deduplicated against evaluation sets (anti-goal #7).

### 9.2 Positive-aware hard-negative mining (NV-Retriever style)

1. Retrieve top-k negatives for each query with the **teacher** embedder.
2. Compute positive score `s+ = cos(q, d+)`.
3. **Filter false negatives:** drop any `d⁻` with `cos(q,d⁻) > 0.95 · s+` (likely unlabeled positives).
4. Add Qwen3-style extra negatives: q–q, d–d, and in-batch d, masked by false-negative margin `s(q_i,d_i⁺)+0.1`.
5. Re-mine periodically against the **current student** to focus on its actual failures ("self-play").

### 9.3 Source-stratified batching

Every training batch is constructed to mix: domains (web/wiki/news/legal/code/biomedical), languages (sampled proportionally with a floor per language), and task types (retrieval/clustering/STS/classification). Batch size 2,048 pairs. This prevents task-mix distortion (anti-goal #7) and matches Snowflake Arctic's proven recipe.

### 9.4 Four-stage curriculum

| Stage | Goal | Pairs | LR | Steps | Notes |
|---|---|---:|---:|---:|---|
| **S0 — byte pretraining** | Tokenizer + denoising warm start | ~50M tokens | 3e-4 | 10k | Optional; masked byte LM on corpus. Can skip per E5-Mistral. |
| **S1 — geometric distillation** | Align student to teacher ensemble | 20M | 2e-4 → 1e-4 cosine | 100k | Loss = align + rel + tea + MRL InfoNCE. Unroll 4→12 steps gradually. |
| **S2 — hard neg + cross-encoder** | Discrimination + fine-grained relevance | 15M | 5e-5 | 60k | Add CE margin loss, self-KD, KoLeo, sparse, ColBERT losses. |
| **S3 — merge + QAT** | Final quality + quantization | 5M | 1e-5 | 10k | SLERP merge 3–5 checkpoints; enable QAT; calibrate scales; export. |

Optimizer: AdamW, β=(0.9,0.95), wd 0.01, BF16, GradCache for large batches, 8×H100 estimated ~10 days total (teacher scoring precomputed offline once).

### 9.5 Composite loss — full formulas

For batch of B pairs, MRL widths `K = {640,320,160,80,32}`:

**MRL-masked InfoNCE:**
`L_MRL = Σ_{k∈K} -log [ exp(cos(d_q^k, d_d+^k)/τ) / Σ_{j=1}^{B} exp(cos(d_q^k, d_j^k)/τ) ] / |K|`
with false-negative mask `m_ij` zeroing pairs above the 0.95/+0.1 thresholds.

**QAT loss:** `L_QAT = Σ_k (1 - cos(QAT(d_q^k), teacher_proj(d_q^k))) + same for d` — keeps the quantized vector aligned to the teacher.

**Sparse loss:** `L_sparse = InfoNCE over dot(sparse_q, sparse_d)` with in-batch negatives.

**ColBERT loss:** `L_col = -log exp(MaxSim(c_q, c_d+)/τ_col) / Σ_j exp(MaxSim(c_q,c_j)/τ_col)`, τ_col=0.05.

**Self-KD:** `L_selfKD = KL(ensemble_soft || each_head_soft)` over in-batch documents.

**KoLeo:** `L_KoLeo = -Σ_i log( min_{j≠i} ||d_i - d_j||_2 )` (spread-out over the hypersphere).

**Cross-encoder margin:** `L_CE = max(0, (r⁻-r⁺) + m - (cos(q,d⁻)-cos(q,d⁺)))`, m=0.1.

**Total:**
`L = L_MRL + 1.0·L_QAT + 0.5·L_sparse + 0.5·L_col + 0.5·L_selfKD + 0.1·L_KoLeo + 1.0·L_CE + 1.0·L_align + 0.5·L_rel + 1.0·L_tea`

### 9.6 SLERP merge

Merge the final checkpoints from S2 seeds/different data mixes with spherical linear interpolation (Qwen3 blueprint):
`θ_merged = SLERP(θ_1, θ_2, t)` applied pairwise, t≈0.5. Produces a flatter optimum and recovers the last ~1 point of MTEB. Then train 10k steps in S3 with QAT enabled to re-sharpen.

### 9.7 QAT calibration

1. Enable fake-quant modules (INT8 weights + INT8/binary vector) in forward for all of S3.
2. Collect activation ranges on a held-out 100k-pair calibration set.
3. Set per-channel weight scales and per-dimension α (tanh temperature) to minimize MSE between fake-quant and real-quant outputs.
4. Verify **bit-exact parity** between PyTorch fake-quant export and the C runtime (§11.11).

### 9.8 Compute estimate

- Student training: ~40M pairs × ~256 tokens = ~10B tokens; 6·N·T flops ≈ 6×23M×10B ≈ 1.4e18 flops ≈ 1.4 PFLOP-days — modest.
- Teacher offline scoring: 40M pairs through ~8B models forward ≈ 40M×256×2×8e9 ≈ 1.6e20 flops ≈ 160 PFLOP-days ≈ 8×H100 for ~4 days at 50% MFU.
- Total wall clock with 8×H100: ≈ 2 weeks including ablations.

---

## 10. Dataset manifest

**Public labeled retrieval:** MS MARCO passage, NQ, HotpotQA, MIRACL, TREC DL 2019/2020, MTEB training splits, BEIR datasets.
**Long document:** MLDR, MTRAG, LongEmbed training data.
**Code:** CodeSearchNet, SQL/StackExchange pairs, The Stack dedup subset.
**Multilingual:** Tatoeba, MIRACL multilingual, Wikipedia parallel titles, XQuAD-style pairs.
**STS / classification / clustering:** STS-B, MultiPaSSage, ArguAna, AmazonReviews, Bank77, 20Newsgroups (training splits only).
**Vertical:** legal (CaseHOLD, LEDGAR), finance (FiQA), biomedical (PubMedQA) — Apache/cleared only.
**Synthetic:** persona-prompted queries from Qwen3-32B / GPT-4 / Claude over the above corpora, targeting 100+ languages, rare IDs, negation, and temporal expressions.
**Hard negatives:** mined from the teacher stack per §9.2.

**Licensing filter:** keep only Apache-2.0 / MIT / BSD / CC-BY / public-domain / enterprise-cleared material. Exclude anything CC BY-NC from training (Jina v4/v5, NV-Embed-v2 weights are teachers for *supervision* only, not data sources we redistribute).

---

## 11. Production inference package — complete specification

### 11.1 Design goals

- Single C99 library, **zero dependencies** (no PyTorch, transformers, tokenizers, ONNX runtime, BLAS).
- Consume a single `.konna` file containing quantized weights + tokenizer + hash seed + scales.
- Run on phone CPU (ARM NEON), desktop (AVX2/VNNI), and WASM.
- Expose dense, sparse, ColBERT, and hybrid scoring.
- Binary < 200 KB; RAM ~30 MB.

### 11.2 `.konna` binary format

All integers little-endian. Header followed by blobs in declared order; each blob is aligned to 16 bytes.

```c
struct NembHeader {
    char    magic[4];        // "NEMB"
    uint32  version;         // 1
    uint32  flags;           // bit0: INT8 weights; bit1: INT4 group128; bit2: binary vec support
    uint64  file_size;
    uint32  vocab_size;      // 24576
    uint32  d_model;         // 640
    uint32  n_loop;          // 12
    uint32  n_heads;         // 8
    uint32  ffn_dim;         // 2560
    uint32  max_seq;         // 2048
    uint32  hash_buckets;    // 131072
    uint32  colbert_dim;     // 128
    float   rope_theta;      // 1e6
    float   attn_decay_init; // 0.95
    uint32  n_task_tokens;
    uint32  hash_seed;
    uint32  mrl_levels[5];   // 640,320,160,80,32
    uint8   weight_dtype;    // 0=int8, 1=int4_group128
    uint8   reserved[3];
};
```

`reserved[0]` stores `dwconv_kernel`; `reserved[1:3]` stores `rmsnorm_eps` as float16.
Config validation rounds `rmsnorm_eps` to float16 so training and export agree
(`1e-6` becomes `1.0132789611816406e-06`).

**Blob layout (in order):**

| # | Blob | Encoding | Size (Bloom) |
|---|---|---|---:|
| 1 | Token embedding `E` | int8 `[V,d]` + float16 per-row scale `[V]` | ~15.8 MB |
| 2 | Loop block weights (all projections, DWConv, FFN, norms, gates) | int8 + per-channel float16 scales | ~7 MB |
| 3 | Step gates `g_s` | float32 `[12]` | 48 B |
| 4 | Sparse hash weights | int8 `[131072]` | 128 KB |
| 5 | Sparse projection `W_lex` | int8 `[640]` | 640 B |
| 6 | ColBERT projection `W_col` | int8 `[640,128]` + scales | 82 KB |
| 7 | QAT α | float16 `[640]` | 1.3 KB |
| 8 | Byte-BPE merge table | uint32 pair ids + uint8 ranks, `[merges]` | ~200 KB |
| 9 | Special/task token ids | uint32 `[n]` | ~64 B |
| 10 | Optional fusion weights | float32 `[3]` | 12 B |

### 11.3 C module list and core signatures

```c
/* konna.h */
typedef struct { float *data; int dim; } konna_vec;      /* host float view */
typedef struct konna_model konna_model;

konna_model *konna_load(const char *path, int flags);     /* flags: KONNA_FULL, KONNA_DENSE_ONLY */
void        konna_free(konna_model *m);

/* encode: task ∈ {QUERY, DOC, CLUSTER, CLASSIFY, STS, CODE} */
konna_vec    konna_encode(konna_model *m, const char *text, size_t len,
                        int task, int mrl_dim, int quant_mode);
/* quant_mode: QAT_NONE, QAT_INT8, QAT_BINARY */

konna_vec    konna_encode_colbert(konna_model *m, const char *text,
                                size_t len, int *out_tokens);
konna_vec    konna_sparse(konna_model *m, const char *text, size_t len);

float       konna_score(const konna_vec *a, const konna_vec *b, int mode);
/* mode: SCORE_COSINE, SCORE_DOT, SCORE_HAMMING, SCORE_HYBRID */

int         konna_dim(const konna_vec *v);
void        konna_vec_free(konna_vec v);
const char *konna_last_error(void);
```

**CLI:**
```
konna encode  --model m.konna --text "..." --task query --dim 160 --quant int8 --out v.bin
konna score   --a v1.bin --b v2.bin --mode hybrid
konna build   --model m.konna --docs docs.txt --out index.kidx
konna search  --model m.konna --index index.kidx --query "..." --topk 10
```

**Bindings:** `libkonna.so` / `.a`, WASM (`konna.wasm` via emcc), optional Python `ctypes` wrapper (never a runtime dependency).

### 11.4 Tokenizer implementation

- Byte-to-unicode map (256 entries) baked as a static table.
- BPE merge table from blob #8; greedy longest-merge with rank priority; byte fallback for unknown bytes.
- Output: `uint32` token ids + attention mask (1 for real tokens, 0 for pad, 0 for task token during pooling).
- ~200 lines of C; no regex library needed (NFC normalization can be omitted if inputs are pre-normalized, or using a small built-in table).

### 11.5 SIMD kernels

- **INT8 matmul:** ARM `sdot` (`vmmlaq_s32`) / x86 `_mm256_dpbusd_epi32` (AVX2-VNNI) accumulate INT8×INT8 → INT32, then dequantize with per-channel float16 scales.
- **INT4 group128:** unpack nibbles with shifts/masks, accumulate INT8 products, dequantize per group.
- **RMSNorm:** float32 accumulate, single-pass (sum of squares + scale).
- **RoPE:** precomputed cos/sin table for max_seq × head_dim/2, applied to q/k in float32 then quantized to INT8 for the state.
- ** DWConv7:** 7-tap depthwise via SIMD shifts.

### 11.6 Linear-attention / SSM kernel

Chunked scan (chunk size 64) over T=2048 tokens:
- For each chunk, compute q,k,v,β in INT8; build the local `S` state with outer products (`k⊗v`) accumulated in INT32; apply decay γ across chunks.
- Run forward scan then backward scan; sum outputs → bidirectional.
- Normalizer `z` accumulated per chunk; divide `o = (qᵀS)/(qᵀz+ε)` in float32.
- All state kept in INT32 to avoid overflow; dequantize only at block output.

### 11.7 Sparse hash path

- FNV-1a 32-bit over each 3/4/5-gram including boundary markers; sign = bit 31; bucket = low 17 bits.
- Accumulate +1/-1 into a dense `int32[131072]` accumulator (512 KB stack/static).
- Apply learned int8 weights, ReLU, L2 → sparse vector.
- O(len) — for 256 tokens ≈ 1,500 bytes → ~15k hash ops, negligible.

### 11.8 Pooling / MRL / scoring

- Mean pool: INT32 accumulate over token hidden states, divide by count, cast to float.
- MRL: slice first k dims, re-L2 in float32.
- INT8 output: `clamp(round(tanh(z/α)·127))`; binary: `sign` → packbits.
- Scoring: cosine = dot/(||a||·||b||) in INT32 with float scale; Hamming = popcount XOR (uses `__builtin_popcount`/`vaddvq_u8`).
- MaxSim: nested loop over query/doc token vectors with INT8 dot, max per query token then sum.
- Hybrid: combine as `w0·dense + w1·sparse + w2·colbert` from blob #10.

### 11.9 Size / latency / memory budget

| Artifact | Size |
|---|---|
| `libkonna.so` (stripped, AVX2 path) | ~120–180 KB |
| `.konna` Bloom INT8 | ~23 MB |
| `.konna` Gold INT4 | ~12 MB |
| `.konna` Seed | ~6 MB |
| Runtime RAM (model + state) | ~30 MB |
| Query latency (256 tok, phone CPU) | <1 ms |
| Doc latency (2048 tok, phone CPU) | ~5–10 ms |
| Vector per doc (full INT8 / binary) | 640 B / 80 B |
| Index for 1M docs (INT8 full) | ~640 MB (vs 16 GB for 4096-d FP32) |

### 11.10 Export script (PyTorch → `.konna`)

One-off offline script `export_konna.py`:
1. Load final merged + QAT-trained checkpoint.
2. Fold BN/RMSNorm gains into adjacent weights where possible.
3. Quantize weights to INT8 per-channel (or INT4 group128); write scales as float16.
4. Serialize tokenizer merges, special tokens, hash seed, α, fusion weights.
5. Write header + blobs per §11.2, 16-byte align, compute `file_size`.
6. Run a **bit-exact parity test:** encode 1,000 fixed strings in PyTorch (fake-quant) and in a tiny C harness; assert max abs diff ≤ 1e-5 on dense vectors.

**Training code never ships to production.**

---

## 12. Evaluation protocol and ablations

### 12.1 Benchmarks

- **MTEB-v2** English and Multilingual (report overall + Retrieval(10) subset).
- **RTEB** (retrieval-focused; primary target).
- **MTEB-v1** for backwards comparison with older baselines.
- **LongEmbed, CoIR, MTRAG, Table IR, BERGEN, ToolRet** for long/structured/tool retrieval.
- **Code** retrieval (CodeSearchNet) and **multilingual** nDCG@10.
- Report **INT8 and binary** variants explicitly (like pplx did) — storage claims must be measured, not assumed.

### 12.2 Contamination control

- Deduplicate all training pairs against eval corpora by exact + fuzzy (MinHash) match.
- Do not tune on test splits; keep a fixed dev set.

### 12.3 Ablation matrix (run on Seed/Bloom)

| Ablation | Question |
|---|---|
| No distillation (contrastive only) | How much does teacher supervision contribute? |
| No cross-encoder margin | Does reranker distillation help beyond embedder teachers? |
| No sparse head | Lexical blind spots quantified. |
| No ColBERT head | Long-doc / multi-vector gain. |
| No loop (plain 12 stacked distinct blocks at same params → 2M each) | Is weight sharing actually better at fixed size? |
| Causal instead of bidirectional | Confirm anti-goal #1 impact. |
| Word-BPE 32k instead of byte-BPE | Confirm size/quality trade. |
| No QAT (FP16 weights) | Size vs quality cost of INT8/INT4. |
| No KoLeo | Quantization robustness drop. |
| Size sweep 6M / 13M / 23M / 46M | Scaling curve for the tiny regime. |

### 12.4 Success criteria

- Bloom INT8 ≥ 68 MTEB-En-v2, ≥ 70 RTEB, ≤ 25 MB, <1 ms query, zero runtime deps.
- Gold INT4 within 1.0 point of Bloom INT8 at ≤12 MB.
- Binary vectors within 2 points of INT8 vectors at 8× less storage.

---

## 13. Roadmap and milestones

| Phase | Weeks | Work | Exit criteria |
|---|---|---|---|
| 0 | 1 | Set up repo, freeze data/license filter, download teachers | Data manifest signed off |
| 1 | 1–2 | Tokenizer + looped architecture + PyTorch prototype | 6/13/23 MB configs build; forward pass verified |
| 2 | 3–6 | Teacher scoring + geometric/contrastive distillation (S1) | Student reaches within 3 points of teachers on dev |
| 3 | 7–8 | Hard-neg + cross-encoder + MRL/QAT/sparse/ColBERT (S2/S3) | Final checkpoint; SLERP merge; ablations |
| 4 | 9–10 | C inference engine + `.konna` export + parity harness | Bit-exact parity; phone benchmark |
| 5 | 11–12 | Full MTEB/RTEB eval, paper/model card, license review | Success criteria met (§12.4) |

---

## 14. Risk register (extended)

| Risk | Severity | Mitigation |
|---|---|---|
| 23M student plateaus ~65 MTEB | High | More cross-encoder distillation; larger teacher ensemble; 46M Gold variant. |
| Looped blocks hard to train / collapse | Medium | Per-step gates + LayerScale; unroll length curriculum 4→12; monitor per-step gate magnitudes. |
| QAT instability / accuracy cliff | High | pplx STE-tanh (not naive rounding); calibrate α on held-out set; verify parity. |
| Byte-BPE long sequences | Low | Linear attention handles 2k tokens cheaply; chunk longer docs. |
| INT8 unnormalized-output footgun | Medium | Cosine/Hamming only in public API; forbid raw dot product; document invariant. |
| Cross-encoder teacher cost offline | Low | Precompute once; teacher never in production path. |
| License contamination | High | Automated license filter; exclude CC-BY-NC data; teachers used for supervision only. |
| Collision noise in n-gram hash | Low | 17-bit buckets + signed hashing + learned weights; ablation without sparse head. |
| GLA/SSM kernel numerical overflow | Medium | INT32 state accumulation; scale gates; BF16 training; unit tests vs float reference. |
| Benchmark contamination | High | MinHash dedup against eval corpora; independent dev set. |
| WASM binary size grows | Low | Compile with `-Os -ffunction-sections -fdata-sections --gc-sections`; target <200 KB. |

---

## 15. Open decisions

- **D1 — Attention kernel:** GLA (§7.6A) vs bidirectional Mamba-2/SSD (§7.6B). Recommendation: GLA first (simpler SIMD), Mamba as ablation.
- **D2 — Skip byte pretraining (S0)?** E5-Mistral suggests yes. Recommendation: run S0 as ablation; keep if it helps >0.5 point.
- **D3 — Sparse head fusion weights:** initial 0.5/0.2/0.3 from BGE-M3; tune on dev.
- **D4 — Teacher set cost:** include all 5 teachers or drop Qwen3-8B if compute-bound? Recommendation: include; geometric distillation is cheap once scores are cached.
- **D5 — Space compatibility across tiers:** train Seed/Gold via distillation from Bloom (not directly from teachers) to guarantee identical space. Recommendation: yes — asymmetric deployment requires it.

---

## 16. Glossary

- **MRL** — Matryoshka Representation Learning: nested dimensions (640/320/160/80/32) from one vector with re-L2 after slicing.
- **QAT** — Quantization-Aware Training: simulate INT8/INT4/binary in the forward pass with STE so deployment quantization is lossless.
- **STE** — Straight-Through Estimator: lets gradients pass through non-differentiable rounding/sign.
- **KoLeo** — regularizer maximizing minimum pairwise distance on the hypersphere; improves quantization robustness.
- **GLA** — Gated Linear Attention: linear-complexity attention with a recurrent state and data-dependent gates.
- **SSD** — State-Space Duality (Mamba-2): selective scan expressed as structured matmul.
- **MaxSim** — ColBERT late-interaction score: sum over query tokens of the max dot with any document token.
- **Self-KD** — distilling an ensemble of the student's own heads back into each head (BGE-M3).
- **SLERP** — spherical linear interpolation of model weights; used for checkpoint merging (Qwen3).
- **False-negative filter** — discard mined negatives with score ≥0.95× positive (NV-Retriever).
- **`.konna`** — the single-file quantized model format consumed by `libkonna`.
- **Asymmetric deployment** — big model builds the index, small model encodes queries, sharing one vector space.

---

## 17. Naming and versioning policy (final)

> **This section is locked.** It supersedes every earlier naming suggestion (NanoEmbed, Cardamom, festival words, `.konn`). Do not reopen it without the user's explicit approval.

### 17.1 The locked suite

| Thing | Final name |
|---|---|
| **Model family** | **Kanikonna** — the golden-shower tree (*Cassia fistula*), Kerala's state flower |
| **Repo / package / HF address** | **`konna-embed`** |
| **Short form** | `konna` (CLI and casual use only) |
| **Weight file extension** | **`.konna`** |
| **Tier — 6M, micro-edge** | **Seed** |
| **Tier — 23M, flagship INT8** | **Bloom** |
| **Tier — 23M, INT4, ~12 MB** | **Gold** |
| **C library** | `libkonna` |
| **CLI** | `konna` |
| **Index format** | `.kidx` |
| **Versions** | `v1` → `v1.1` → `v2` (no other version names) |

### 17.2 Naming logic

1. **Kanikonna** is the name — full form, unambiguous flower, used in papers, model cards, licenses, and all formal text.
2. **konna-embed** is the address — repo, Hugging Face, PyPI/npm/crates. Verified collision-free (§17.6).
3. **Seed / Bloom / Gold** are the only flavours and never change across versions — users never relearn the family. These are the only "poetic" names retained.
4. **v1 / v1.1 / v2** are the only version labels. No codenames, no festival names, no `.konn` clipping.

### 17.3 File rule

```
konna-embed-v1-seed.konna
konna-embed-v1-bloom.konna
konna-embed-v1-gold.konna
konna-embed-v1.1-bloom.konna
konna-embed-v2-bloom.konna
```

Pattern: `konna-embed-v<version>-<tier>.konna`.

### 17.4 Versioning rule — the vector space is the API

| Change | Bump | Re-index? |
|---|---|---|
| Better data / weights, same space, tokenizer, dims, pooling | **MINOR** (`v1.1`) | ❌ No — drop-in |
| Bug fix, QAT scale recalibration, merge tweak | **PATCH** (`v1.0.1`) | ❌ No |
| New backbone (e.g. GLA → Mamba-2), tokenizer, MRL dims, pooling — anything that moves the space | **MAJOR** (`v2`) | ✅ Yes — ship migration |
| New tier added in the same space | MINOR + new tier name | ❌ No |

- **Guarantee:** within a MAJOR version, every tier and every MINOR/PATCH release shares one vector space. A query from `konna-seed v1.0.0` searches an index built by `konna-bloom v1.1.0`.
- **On a MAJOR:** ship `konna migrate --from v1 --to v2` with a learned projection bridge (optionally `--emit-v1` dual-write), and keep the v1 line downloadable + patched for 12 months.
- `.konna` format has its own header `version` field; a v1 runtime reads all v1.x files. `libkonna` uses semver + SONAME `libkonna.so.1`; no ABI break within major 1. Index `.kidx` carries a format version too.
- Release checklist: space-change check → bump → changelog → tag `vX.Y.Z` + move `stable` → HF revision → bit-exact parity test → MTEB/RTEB gate → checksums → keep previous major available.

### 17.5 CLI verbs

```
konna encode --text "..." --tier bloom
konna score  --a x.konna --b y.konna
konna search --index i.kidx
konna quant  --in bloom.konna --out gold.konna
konna migrate --from v1 --to v2
```

### 17.6 Collision record (checked 2026-12-08)

| Name | GitHub | Hugging Face | arXiv | PyPI | npm | crates.io |
|---|---:|---:|---:|---:|---:|---:|
| `kanikonna` | 0 | 0 | 0 | 404 (free) | 404 (free) | 404 (free) |
| `konna-embed` | 0 | 0 | — | 404 (free) | 404 (free) | 404 (free) |
| `konna` (bare) | 197 (taken) | 0 | 0 | free | free | free |

Web/news check: no AI product or model named Kanikonna/Konna-Embed was found in news results. Formal trademark/domain check was not possible (web-search credits unavailable) — do it before an official public release.

### 17.7 Why `.konna`, not `.konn`

`.konn` is a clipping with no identity of its own and reads like a truncated verb stem. `.konna` is the exact short form of **Kanikonna**, so the extension reinforces the flower name on every file. Note: in Malayalam/Kannada the bare spoken word *konna* can also mean "killed" — this is precisely why the **full form Kanikonna is mandatory in formal text**, while the extension `.konna` is unambiguous in context. Never shorten the model name itself to "Konna" in papers, docs, or licensing.

---

**End of document.** This file is the canonical reference — update it as decisions (§15) are resolved and results arrive; do not recreate it from the raw `Reference/` files.
