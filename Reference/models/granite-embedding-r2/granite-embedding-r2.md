# IBM Granite-Embedding-R2 (English 149M, Small 47M & Multilingual R2) — Architectural & R&D Deep-Dive

**Repositories:** [`ibm-granite/granite-embedding-english-r2`](https://huggingface.co/ibm-granite/granite-embedding-english-r2) · [`ibm-granite/granite-embedding-small-english-r2`](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) · `granite-embedding-311m-multilingual-r2` (Apr 2026)  
**Paper:** [Granite Embedding R2 Models (`arXiv:2508.21085`)](https://arxiv.org/abs/2508.21085)  
**Release Dates:** English R2: Aug 15, 2025 · Multilingual R2: Apr 2026 · **License:** Apache 2.0 (100% enterprise-cleared data!)

---

## 1. Core Modeling Logic & Forward Pass

IBM's **Granite Embedding R2** series represents the **gold standard of modern encoder-only architectures**, replacing legacy BERT/RoBERTa with **ModernBERT (`ModernBertModel`)**—delivering 8,192-token context, alternating local/global attention, and ~144–199 docs/sec throughput on an H100 GPU.

| Parameter | granite-embedding-small-english-r2 | granite-embedding-english-r2 |
| :--- | :---: | :---: |
| **HF Architecture** | `ModernBertModel` (`modernbert`) | `ModernBertModel` (`modernbert`) |
| **Exact Parameters** | 47,662,464 (47.7M) | 149,014,272 (149.0M) |
| **Hidden Size ($d_{\text{model}}$)** | 384 | 768 |
| **Layers ($L$)** | 12 | 22 |
| **Attention Heads** | 12 (Bidirectional MHA) | 12 (Bidirectional MHA) |
| **FFN Intermediate Size** | 1,536 (GeGLU) | 1,152 (GeGLU) |
| **Vocab Size** | 50,368 (code+text BPE) | 50,368 (code+text BPE) |
| **Max Position Embeddings** | 8,192 | 8,192 |
| **Attention Pattern** | **Alternating Local/Global:** `local_attention: 128`, `global_attn_every_n_layers: 3` | **Alternating Local/Global:** `local_attention: 128`, `global_attn_every_n_layers: 3` |
| **Biases / Acceleration** | `attention_bias: false` · FlashAttention-2 + Unpadding | `attention_bias: false` · FlashAttention-2 + Unpadding |
| **Precision (`torch_dtype`)** | `bfloat16` | `bfloat16` |

**Exact Layer Flow:**
1. **ModernBERT Encoder Stack:** Every 3rd layer performs **full global bidirectional attention** with high-base RoPE across all 8,192 tokens; the remaining 2 out of 3 layers perform **128-token local sliding-window bidirectional attention**—slashing quadratic compute at 8K context while preserving global document mixing.
2. **Zero Custom Code:** Natively supported in upstream `transformers` (`ModernBertModel`) with unpadded FlashAttention-2 and zero bias terms.
3. **Multilingual R2 Extension (April 2026):** `granite-embedding-311m-multilingual-r2` extends the R2 recipe to **32,768-token context** and multilingual coverage with MRL (768 $\rightarrow$ 512 $\rightarrow$ 128) under Apache 2.0.

---

## 2. Pooling, Normalization & Projection

From `modules.json` and `1_Pooling/config.json`:
- **Pipeline:** `Transformer (ModernBertModel)` $\rightarrow$ `Pooling (CLS)`.
- **Pooling Strategy:** **CLS pooling** (`pooling_mode_cls_token: true`), taking token index `0` (`[CLS]`).
- **CRITICAL Normalization Detail:** Notice **`modules.json` does NOT include a `2_Normalize` module!** As warned in `README.md`, *"The model produces unnormalized vectors. If your task requires normalized embeddings pass `normalize_embeddings=True` to encode."*
- **Projection Heads:** **None** (native 768-d / 384-d).
- **MRL Support:** English R2 does not advertise MRL; Multilingual R2 (`311m-multilingual-r2`) adds MRL truncation (768 down to 128).

---

## 3. Training Recipe & Data Strategy

Per `arXiv:2508.21085` and the official model card:
- **Enterprise-Cleared Data Governance (Zero MS-MARCO!):** IBM **deliberately excludes MS-MARCO** (due to its non-commercial license) and builds the underlying ModernBERT base encoder on **GneissWeb** (100% permissively licensed web+code data). Contrastive training mixes:
  1. Unsupervised title–body web pairs
  2. Permissively licensed public paired datasets
  3. IBM-internal technical domain pairs (enterprise, tables, multi-turn)
  4. IBM-generated synthetic data (hard queries, long-doc, code, conversational RAG).
- **4-Stage Training Recipe:**
  1. **Retrieval-Oriented Pretraining** (RetroMAE-style + long-context MLM)
  2. **Contrastive Fine-Tuning** (InfoNCE with mined hard negatives)
  3. **Knowledge Distillation** (from stronger teacher/reranker ensembles—especially vital for the 47M small variant)
  4. **Model Merging** (averaging checkpoints specialized for short retrieval, long docs, code, and multi-turn RAG).

---

## 4. Prompting & Inference Logic

- **Zero Instructions Required:** Queries and passages are encoded directly without prefixes (`query: ` / `passage: ` not needed).
- **Tokenization:** `PreTrainedTokenizer` (50,368 vocab, `[CLS]`, `[SEP]`, `[PAD]`, `do_lower_case: false`, `model_max_length: 8192`).
- **Remember to Normalize:** Always pass `normalize_embeddings=True` in SentenceTransformers or apply `F.normalize(emb, dim=1)` in PyTorch.

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Performance (`README.md` & Oct 2026 MTEB):**
- **granite-embedding-english-r2 (149M):** MTEB Eng v2 **62.8** · BEIR (15) **53.1** · CoIR **55.3** · LongEmbed **67.8** · MTRAG (multi-turn) **57.6** · Table IR **78.53** · **144 docs/sec** on H100.
- **granite-embedding-small-english-r2 (47M):** MTEB Eng v2 **61.1** · BEIR **50.9** · LongEmbed **61.9** · **199 docs/sec** on H100.
- **granite-embedding-311m-multilingual-r2:** MTEB Multi v2 **#74** (32K context).

**Flaws & Architectural Trade-offs:**
1. **Unnormalized Default Output:** Omitting `2_Normalize` from `modules.json` is an easy production trap if a user indexes vectors with inner-product similarity without setting `normalize_embeddings=True`.
2. **English-Only (149M / 47M) & No MRL on English R2:** Multilingual workloads must use `granite-embedding-311m-multilingual-r2`.
3. **Overall MTEB Ceiling vs. LLM Embedders:** At 149M parameters and without MS-MARCO, its MTEB Eng v2 score (62.8) trails 0.6B LLM-backed models (`Qwen3-Embedding-0.6B` at 70.70)—trading ~8 points of peak accuracy for **3–5× higher throughput**, minimal VRAM (~300 MB), and strict IP/license provenance.
