# Microsoft harrier-oss-v1 (27B, 0.6B, 270M) — Architectural & R&D Deep-Dive

**Repositories:** [`microsoft/harrier-oss-v1-27b`](https://huggingface.co/microsoft/harrier-oss-v1-27b) · [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) · [`microsoft/harrier-oss-v1-270m`](https://huggingface.co/microsoft/harrier-oss-v1-270m)  
**Release Date:** March 30, 2026 · **License:** MIT · **Languages:** 94 languages

---

## 1. Core Modeling Logic & Forward Pass

Microsoft's `harrier-oss-v1` family is notable for using **heterogeneous decoder-only backbones** matched to each parameter tier rather than a single base model family: the **27B** and **270M** checkpoints are built on **Gemma 3 (`Gemma3TextModel`)**, while the **0.6B** checkpoint is built on **Qwen3 (`Qwen3Model`)**. All three retain standard **causal attention** (`use_bidirectional_attention: false` on the Gemma 3 variants).

| Parameter | harrier-oss-v1-270m | harrier-oss-v1-0.6b | harrier-oss-v1-27b |
| :--- | :---: | :---: | :---: |
| **Backbone (`model_type`)** | `Gemma3TextModel` (`gemma3_text`) | `Qwen3Model` (`qwen3`) | `Gemma3TextModel` (`gemma3_text`) |
| **Exact Parameters** | 268,098,176 (0.27B) | 596,049,920 (0.60B) | 27,009,346,304 (27.01B) |
| **Hidden Size ($d_{\text{model}}$)** | 640 | 1,024 | 5,376 |
| **Layers ($L$)** | 18 | 28 | 62 |
| **Attention Heads (Q / KV)** | 4 / 1 (MQA) | 16 / 8 (GQA 2:1) | 32 / 16 (GQA 2:1) |
| **FFN Intermediate Size** | 2,048 | 3,072 (`silu`) | 21,504 |
| **Vocab Size** | 262,144 | 151,936 | 262,208 |
| **Max Position Embeddings** | 32,768 | 32,768 | 131,072 (32,768 eval) |
| **Sliding Window** | 512 (hybrid local/global) | `null` (full causal) | 1,024 (hybrid local/global) |
| **RoPE Base / Scaling** | `1,000,000` / `null` | `1,000,000` / `null` | `1,000,000` / linear (`factor: 8.0`) |
| **Precision (`dtype`)** | `bfloat16` | `bfloat16` | `bfloat16` |

**Exact Layer Flow:**
- **27B & 270M (`Gemma3TextModel`):** Input tokens (`GemmaTokenizerFast`, `add_bos_token: true`, `add_eos_token: true`, `<bos>`/`<eos>`) pass through alternating local sliding-window causal attention (window 1024 on 27B; 512 on 270M) and global causal attention layers (5:1 local-to-global ratio inherent to Gemma 3), with RMSNorm, QK-Norm, and GeGLU FFNs. The 27B model uses linear RoPE scaling (`factor: 8.0`) supporting 131K positions internally, evaluated at 32,768 tokens.
- **0.6B (`Qwen3Model`):** Uses `Qwen2Tokenizer` (`add_bos_token: false`, `eos_token: "<|im_end|>"`, `pad_token: "<|endoftext|>"`) through 28 full causal GQA layers with SwiGLU MLPs and RoPE ($\theta = 10^6$).

---

## 2. Pooling, Normalization & Projection

From `modules.json` and `1_Pooling/config.json` across all three checkpoints:
- **Pipeline:** `Transformer` $\rightarrow$ `Pooling (lasttoken)` $\rightarrow$ `Normalize (L2)`.
- **Pooling Strategy:** **Last-token pooling** (`pooling_mode_lasttoken: true`, `include_prompt: true`), extracting the hidden state of the last non-padding token (`<eos>` for Gemma 3 variants; last token / `<|im_end|>` for 0.6B).
- **Projection Heads:** **None.** Output dimensions match backbone width exactly: **640** (270M), **1,024** (0.6B), and **5,376** (27B).
- **L2 Normalization:** Unit-norm output via `sentence_transformers.models.Normalize`. Scores in official usage are scaled by `100` (`(query_emb @ doc_emb.T) * 100`) for readability.
- **MRL Support:** **Not natively trained/advertised for MRL truncation.** Unlike Qwen3-Embedding or EmbeddingGemma, the `harrier-oss-v1` model cards and configs do not specify Matryoshka truncation dimensions—a major storage consideration for the 5,376-d 27B variant.

---

## 3. Training Recipe & Data Strategy

From the official model cards and Microsoft Foundry release notes:
- **Contrastive Learning at Scale:** All three models are trained with contrastive objectives (InfoNCE with in-batch and mined hard negatives) on a large-scale multilingual multi-task mixture covering retrieval, clustering, STS, classification, bitext mining, and reranking across 94 languages.
- **Cross-Architecture Knowledge Distillation:** The **270M** and **0.6B** student models receive additional **knowledge distillation** from larger embedding teacher models (including the 27B flagship), enabling `harrier-oss-v1-0.6b` to jump to **69.0** on MTEB Multilingual v2—narrowing the gap with 8B–27B models at 1/45th the parameter count of the 27B teacher.
- **Instruction-Aware Conditioning:** Trained with natural-language task instructions on the query side (`mteb_v2_eval_prompts.json` ships in every repo) so a single checkpoint adapts across heterogeneous MTEB task types.

---

## 4. Prompting & Inference Logic

From `config_sentence_transformers.json`:
- **Query Instruction Format:**
  ```text
  Instruct: {task_description}
  Query: {query}
  ```
  Pre-configured prompts:
  - `web_search_query`: `"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "`
  - `sts_query`: `"Instruct: Retrieve semantically similar text\nQuery: "`
  - `bitext_query`: `"Instruct: Retrieve parallel sentences\nQuery: "`
- **Document Side:** **No prefix** (raw text).
- **Tokenizer & Padding Pitfalls:**
  - Notice `harrier-oss-v1-270m` explicitly sets `"padding_side": "right"` in `tokenizer_config.json`, while `last_token_pool()` dynamically detects left vs. right padding via `(attention_mask[:, -1].sum() == attention_mask.shape[0])`.
  - Crucially, the Gemma 3 variants (`27b` and `270m`) set `add_bos_token: true` and `add_eos_token: true`, whereas `0.6b` (Qwen3) has `add_bos_token: false` and no automatic EOS injection unless handled by the tokenizer/pipeline.

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Leaderboard Performance (Oct 2026 MTEB API & Model Card):**
- **harrier-oss-v1-27b:** MTEB Multi v2 **74.27 (#1 overall; Retrieval 78.27)** · Eng v2 / RTEB: not fully reported on API.
- **harrier-oss-v1-0.6b:** MTEB Multi v2 **69.01 (#10)** · MTEB Eng v2 **#22** (Retrieval 58.45, slightly trailing Qwen3-0.6B's 61.83 on English retrieval despite beating it on overall MTEB Multi v2).
- **harrier-oss-v1-270m:** MTEB Multi v2 **66.5**.

**Flaws & Architectural Trade-offs:**
1. **Extreme Serving & Storage Cost (27B):** At 27B parameters (~54 GB VRAM in BF16 before KV/activation memory) and **5,376-dimensional** vectors (~21.5 GB per 1M FP32 vectors) with **no native MRL**, the 27B model is a quality ceiling / offline teacher rather than a practical online serving default.
2. **Sliding-Window Causal Bottleneck (27B & 270M):** Gemma 3's 5:1 local sliding window (512 on 270M, 1024 on 27B) combined with causal last-token pooling restricts global cross-document token mixing to only 1 in 6 layers, which can hurt long-document needle retrieval.
3. **English Retrieval vs. Overall MTEB Divergence (0.6B):** On English v2 retrieval specifically, `harrier-oss-v1-0.6b` (0.5845) lags `Qwen3-Embedding-0.6B` (0.6183) despite ranking higher on overall MTEB averages—showing strong gains on classification/STS/multilingual tasks via distillation, but slightly softer pure English search recall.
4. **No Shared Space Across Sizes:** Because 270M (640d), 0.6B (1024d), and 27B (5376d) have disjoint dimensions and backbones, they cannot share an asymmetric query/document index.
