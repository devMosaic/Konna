# Qwen3-Embedding (8B, 4B, 0.6B) — Architectural & R&D Deep-Dive

**Repositories:** [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) · [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) · [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)  
**Technical Report:** [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models (`arXiv:2506.05176`)](https://arxiv.org/abs/2506.05176)  
**Release Date:** June 2025 · **License:** Apache 2.0 · **Languages:** 100+ (including code)

---

## 1. Core Modeling Logic & Forward Pass

Qwen3-Embedding repurposes Alibaba's dense **Qwen3** decoder-only foundation models (`Qwen3-8B-Base`, `Qwen3-4B-Base`, `Qwen3-0.6B-Base`) directly as causal text encoders without modifying the underlying causal attention mask.

| Parameter | Qwen3-Embedding-0.6B | Qwen3-Embedding-4B | Qwen3-Embedding-8B |
| :--- | :---: | :---: | :---: |
| **HF Architecture** | `Qwen3ForCausalLM` (`qwen3`) | `Qwen3ForCausalLM` (`qwen3`) | `Qwen3ForCausalLM` (`qwen3`) |
| **Exact Parameters** | 595,776,512 (0.60B) | 4,021,774,336 (4.02B) | 7,567,295,488 (7.57B) |
| **Hidden Size ($d_{\text{model}}$)** | 1,024 | 2,560 | 4,096 |
| **Layers ($L$)** | 28 | 36 | 36 |
| **Attention Heads (Q / KV)** | 16 / 8 (GQA 2:1) | 32 / 8 (GQA 4:1) | 32 / 8 (GQA 4:1) |
| **FFN Intermediate Size** | 3,072 (SwiGLU / `silu`) | 9,728 (SwiGLU / `silu`) | 12,288 (SwiGLU / `silu`) |
| **Vocab Size** | 151,669 | 151,665 | 151,665 |
| **Max Position Embeddings** | 32,768 | 40,960 (32K eval) | 40,960 (32K eval) |
| **RoPE Base ($\theta$)** | `1,000,000` | `1,000,000` | `1,000,000` |
| **Attention Mechanism** | Causal GQA, no bias, QK-Norm | Causal GQA, no bias, QK-Norm | Causal GQA, no bias, QK-Norm |
| **Precision (`torch_dtype`)** | `bfloat16` | `bfloat16` | `bfloat16` |

**Exact Layer Flow:**
1. **Tokenization & Embedding:** `Qwen2Tokenizer` maps raw text to token IDs (`add_bos_token: false`, `eos_token: "<|im_end|>"`, `pad_token: "<|endoftext|>"`).
2. **Causal Transformer Stack:** $L$ pre-norm Qwen3 decoder blocks with RMSNorm, Grouped-Query Attention (GQA) with per-head QK-Norm (inherent to Qwen3), RoPE ($\theta = 10^6$, no sliding window, no `rope_scaling`), and SwiGLU MLPs (`attention_bias: false`).
3. **Final RMSNorm:** Produces `last_hidden_state` of shape `[B, T, d_model]`. Because causal masking is retained, only the final token attends to the entire sequence.
4. **FlashAttention-2 / SDPA:** Fully compatible with `attn_implementation="flash_attention_2"`, vLLM (`task="embed"`), and Hugging Face TEI (`>=1.7.2`) without `trust_remote_code=True`.

---

## 2. Pooling, Normalization & Projection

From `modules.json` and `1_Pooling/config.json`:
- **Pipeline:** `Transformer` $\rightarrow$ `Pooling (lasttoken)` $\rightarrow$ `Normalize (L2)`.
- **Pooling Strategy:** **Last-token pooling** (`pooling_mode_lasttoken: true`, `include_prompt: true`). The final representation is the last non-padding token's final-layer hidden state (typically `<|im_end|>` or the final content token).
  - With `padding_side="left"`, the pooled vector is simply `last_hidden_states[:, -1]`.
  - With right-padding, it indexes `attention_mask.sum(dim=1) - 1`.
- **Projection Heads:** **None.** The embedding dimension equals the backbone's native `hidden_size` (1024 / 2560 / 4096).
- **L2 Normalization:** Applied after pooling (`F.normalize(embeddings, p=2, dim=1)`), making dot product identical to cosine similarity.
- **Matryoshka Representation Learning (MRL):** Supported across arbitrary user-defined truncation widths from **32 to $d_{\text{model}}$** (32–1024 for 0.6B, 32–2560 for 4B, 32–4096 for 8B). Slice the leading $k$ dimensions and re-apply L2 normalization.

---

## 3. Training Recipe & Data Strategy

Per the technical report (`arXiv:2506.05176`), Qwen3-Embedding uses a **three-stage pipeline**:

1. **Stage 1 — Large-Scale Weakly Supervised Pre-Training (Synthetic Data):**
   - Unlike earlier models that scraped noisy web title–body pairs, Qwen3-Embedding synthesizes ~150M multilingual multi-task pairs directly using **Qwen3-32B** via role-based persona prompting across retrieval, bitext mining, classification, and STS, covering 100+ languages and code.
2. **Stage 2 — Supervised Fine-Tuning (High-Quality Curated + Filtered Synthetic):**
   - Trains on ~7M curated labeled pairs plus ~12M high-quality synthetic pairs filtered by cosine-similarity margins (`>0.7` quality threshold).
   - **Improved InfoNCE Contrastive Loss:** Beyond standard query-to-positive and query-to-hard-negative terms, the denominator $Z_i$ incorporates **in-batch query–query**, **document–document**, and **query–in-batch-document** negatives, gated by a false-negative mask $m_{ij}$ that zeroes out pairs whose similarity exceeds $s(q_i, d_i^+) + 0.1$ (preventing false-negative penalization):
     $$\mathcal{L}_{\text{emb}} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{e^{s(q_i, d_i^+)/\tau}}{e^{s(q_i, d_i^+)/\tau} + \sum_k m_{ik} e^{s(q_i, d_{i,k}^-)/\tau} + \sum_{j \neq i} m_{ij} \left(e^{s(q_i, q_j)/\tau} + e^{s(d_i^+, d_j)/\tau} + e^{s(q_i, d_j)/\tau}\right)}$$
3. **Stage 3 — Model Merging (SLERP):**
   - Merges multiple fine-tuned checkpoints trained on different data mixtures using **Spherical Linear Interpolation (SLERP)** to maximize cross-task generalization and eliminate catastrophic forgetting across MTEB task families.

---

## 4. Prompting & Inference Logic

From `config_sentence_transformers.json` and `README.md`:
- **Asymmetric Query Prefix:**
  ```text
  Instruct: {task_description}
  Query:{query}
  ```
  Default `query` prompt in `config_sentence_transformers.json`:
  `"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"`
- **Document Prefix:** **None (`""`).** Documents are encoded raw without instructions.
- **Instruction Sensitivity:** Omitting query instructions degrades downstream retrieval by **1%–5%**. Instructions should be written in **English** even for non-English queries.
- **Padding Side:** **`padding_side="left"` is strongly recommended** for FlashAttention-2 batching with last-token pooling.
- **Upstream Document-Prefix Edge Case:** As documented by Octen (referencing `Qwen/Qwen3-Embedding-8B/discussions/21`), encoding bare documents without any leading delimiter can occasionally trigger subtle tokenizer/EOS edge effects on very short strings; verify EOS appending (`<|im_end|>`) when using raw `transformers` instead of `sentence-transformers`.

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Leaderboard Performance (MTEB API, Oct 2026 & Official Card):**
- **Qwen3-Embedding-8B:** MTEB Eng v2 **75.22** (#5, 95% zero-shot) · MTEB Multi v2 **70.58** (#4, 99% zero-shot; Retrieval 70.88) · RTEB **75.47** (#15).
- **Qwen3-Embedding-4B:** MTEB Eng v2 **74.60** (#7) · MTEB Multi v2 **69.45** (#6).
- **Qwen3-Embedding-0.6B:** MTEB Eng v2 **70.70** (#27; Retrieval 61.83) · MTEB Multi v2 **64.33** (#20).

**Flaws & Architectural Trade-offs:**
1. **Causal Attention Bottleneck:** Keeping causal masking forces all semantic aggregation through the final token; early tokens cannot attend to later tokens, which limits fine-grained token-level matching compared to bidirectional encoders (e.g., `pplx-embed-v1` or `Nemotron-3-Embed-8B`).
2. **Dense-Only Retrieval:** No native sparse/lexical or ColBERT multi-vector head; exact-match queries (IDs, rare entities, product SKUs) require pairing with BM25/SPLADE.
3. **Storage & VRAM Footprint:** 8B weights require **~15.1 GB VRAM** in BF16; 4096-d FP32 embeddings consume **16.4 GB per 1M vectors** unless truncated via MRL or quantized post-hoc (no native QAT/INT8 head like `pplx-embed-v1`).
4. **Instruction Overhead:** Requires maintaining task-specific English query prompts in production pipelines.
