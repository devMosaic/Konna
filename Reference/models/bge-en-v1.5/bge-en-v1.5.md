# BGE-large/base-en-v1.5 — Architectural & R&D Deep-Dive

**Repositories:** [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5) · [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5)  
**Paper:** [C-Pack: Packaged Resources To Advance General Chinese Embedding (`arXiv:2309.07597`)](https://arxiv.org/abs/2309.07597)  
**Release Date:** September 2023 · **License:** MIT · **Languages:** English

---

## 1. Core Modeling Logic & Forward Pass

`BAAI/bge-large-en-v1.5` and `bge-base-en-v1.5` represent the **pinnacle of classic vanilla BERT-based dense retrievers**, proving how far **RetroMAE pretraining + massive-batch contrastive learning** can push standard 512-token BERT without any architectural changes.

| Parameter | BGE-base-en-v1.5 | BGE-large-en-v1.5 |
| :--- | :---: | :---: |
| **HF Architecture** | `BertModel` (`bert`) | `BertModel` (`bert`) |
| **Exact Parameters** | 109,482,752 (109.5M) | 335,142,400 (335.1M) |
| **Hidden Size ($d_{\text{model}}$)** | 768 | 1,024 |
| **Layers ($L$)** | 12 | 24 |
| **Attention Heads** | 12 (Bidirectional MHA) | 16 (Bidirectional MHA) |
| **FFN Intermediate Size** | 3,072 (`gelu`) | 4,096 (`gelu`) |
| **Vocab Size** | 30,522 (BERT WordPiece, `do_lower_case: true`) | 30,522 (BERT WordPiece, `do_lower_case: true`) |
| **Max Sequence Length** | **512** (learned absolute positions) | **512** (learned absolute positions) |
| **Precision (`torch_dtype`)** | `float32` (ONNX / FP16 widely supported) | `float32` (ONNX / FP16 widely supported) |

**Exact Layer Flow:** Standard vanilla BERT (`BertModel`): WordPiece tokenization (lowercased!) $\rightarrow$ token + learned absolute position + token-type embeddings $\rightarrow$ 12/24 bidirectional encoder layers with post-LN and GELU FFNs. Zero custom code; runs natively everywhere (PyTorch, ONNX, TensorRT, TEI, OpenVINO, CPU).

---

## 2. Pooling, Normalization & Projection

From `modules.json` and `1_Pooling/config.json`:
- **Pipeline:** `Transformer (BertModel)` $\rightarrow$ `Pooling (CLS)` $\rightarrow$ `Normalize (L2)`.
- **Pooling Strategy:** **CLS token pooling** (`pooling_mode_cls_token: true`, `sentence_embedding = last_hidden_state[:, 0]`). Why CLS instead of mean pooling? Because **RetroMAE pretraining** explicitly reconstructs the entire masked document solely from the `[CLS]` embedding bottleneck, concentrating global sentence semantics into index `0`.
- **Projection Heads:** **None** (1,024-d for large; 768-d for base).
- **L2 Normalization:** Unit-norm output for cosine similarity.
- **MRL Support:** **No.**

---

## 3. Training Recipe & Data Strategy

Per `arXiv:2309.07597` (Xiao et al., BAAI):
1. **Stage 1 — RetroMAE Pretraining:** Encodes input with moderate masking (15%–30%) and forces a shallow 1-layer decoder with aggressive masking (50%–70%) to reconstruct the full text using **only the encoder's `[CLS]` vector**. This is vastly more effective for retrieval than standard BERT MLM.
2. **Stage 2 — Unsupervised Contrastive Pretraining:** ~200M+ English text pairs (Reddit, Wikipedia, StackExchange, S2ORC, CC-News) trained with huge in-batch negatives (up to **19,200–32,768 batch size** via GradCache + cross-device negative gathering).
3. **Stage 3 — Task-Specific Fine-Tuning (`v1.5` Temperature Fix):** Fine-tuned on labeled retrieval + NLI + STS datasets with mined hard negatives. Crucially, `v1.0` suffered from **anisotropy / narrow cosine similarity range (0.6–1.0)** due to overly sharp temperature; `v1.5` recalibrated the contrastive temperature ($\tau = 0.01 \rightarrow 0.02$) to produce a well-calibrated similarity distribution (`0.0–1.0`) suitable for thresholding in production RAG!

---

## 4. Prompting & Inference Logic

- **Asymmetric Retrieval Instruction (Short Query $\rightarrow$ Long Passage):**
  - **Queries:** `"Represent this sentence for searching relevant passages: {query}"`
  - **Passages:** **No prefix** (raw text).
  - *Note:* In `v1.5`, omitting the query instruction only causes a minor drop (~0.5%–1%), unlike `v1.0` where it was strictly mandatory.
- **Case Sensitivity:** `do_lower_case: true`—all casing information (acronyms, camelCase identifiers, proper nouns) is stripped by the tokenizer.

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Performance:**
- **BGE-large-en-v1.5:** MTEB English v1 **64.23** (long-standing 2023–2024 default; still ranked #1 on a September 2026 AIMultiple domain-specific **finance** subset among 11 open models!). Local CPU/GPU latency ~60 ms/query.
- **BGE-base-en-v1.5:** MTEB English v1 **63.55** · MTEB-v2 Retrieval (10) **54.8** · LongEmbed **33.9** (hurt by 512-token cap).

**Flaws & Architectural Trade-offs:**
1. **Hard 512-Token Ceiling:** Learned absolute positional embeddings truncate everything beyond 512 tokens (~350–400 words), severely hurting long-document retrieval (`LongEmbed: 33.9` vs. Granite R2's `67.8`).
2. **Lowercasing & Tiny 30.5K Vocab:** `do_lower_case: true` destroys case-sensitive signals critical for code search, chemical formulas, tickers, and proper-noun acronyms.
3. **English-Only & Fixed Dimensions:** No multilingual support, no MRL, and no sparse/multi-vector heads.
4. **Superseded by Modern Encoders & Sub-1B LLMs:** `granite-embedding-english-r2` (149M, 8K) and `Qwen3-Embedding-0.6B` (600M, 32K) dramatically outperform it on long-context, code, and general MTEB v2.
