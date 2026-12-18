# Octen-Embedding-8B — Architectural & R&D Deep-Dive

**Repository:** [`Octen/Octen-Embedding-8B`](https://huggingface.co/Octen/Octen-Embedding-8B)  
**Companion Models:** `Octen-Embedding-4B`, `Octen-Embedding-0.6B`  
**Technical Blog:** [Octen Series: Optimizing Embedding Models to #1 on RTEB Leaderboard](https://octen-team.github.io/octen_blog/posts/octen-rteb-first-place/)  
**Release Date:** December 2025 / January 2026 · **License:** Apache 2.0 · **Languages:** 100+ (incl. code & SQL)

---

## 1. Core Modeling Logic & Forward Pass

`Octen-Embedding-8B` is a **LoRA fine-tuned derivative of `Qwen/Qwen3-Embedding-8B`** (with merged weights), demonstrating how targeted vertical-domain post-training can leapfrog base foundation embedders by **+5.0 points on RTEB** without changing a single architectural hyperparameter.

| Parameter | Value (`config.json`) |
| :--- | :--- |
| **HF Architecture** | `Qwen3Model` (`qwen3`) |
| **Base Model** | `Qwen/Qwen3-Embedding-8B` |
| **Exact Parameters** | 7,567,295,488 (7.57B) |
| **Hidden Size ($d_{\text{model}}$)** | 4,096 |
| **Layers ($L$)** | 36 |
| **Attention Heads (Q / KV)** | 32 / 8 (GQA 4:1) |
| **FFN Intermediate Size** | 12,288 (`silu` / SwiGLU) |
| **Vocab Size** | 151,665 |
| **Max Position Embeddings** | 40,960 (32,768 standard eval) |
| **RoPE Base ($\theta$)** | `1,000,000` |
| **Attention Mechanism** | Causal GQA (unchanged from Qwen3-Embedding-8B) |
| **Precision (`dtype`)** | `bfloat16` |

**Exact Layer Flow:** Identical to `Qwen3-Embedding-8B`—36 causal Qwen3 decoder layers with RMSNorm, QK-Norm, GQA (32Q/8KV), RoPE ($\theta = 10^6$), and SwiGLU MLPs, outputting `last_hidden_state` of shape `[B, T, 4096]`.

---

## 2. Pooling, Normalization & Projection

From `modules.json` and `1_Pooling/config.json`:
- **Pipeline:** `Transformer` $\rightarrow$ `Pooling (lasttoken)` $\rightarrow$ `Normalize (L2)`.
- **Pooling Strategy:** **Last-token pooling** (`pooling_mode_lasttoken: true`, `include_prompt: true`).
- **Projection Heads:** **None** (native 4,096-d output).
- **L2 Normalization:** Unit-norm cosine similarity.
- **MRL Support:** Inherits Qwen3-Embedding-8B's MRL-structured representation space, though Octen's official card evaluates and recommends the full 4,096-d output for maximum retrieval precision.

---

## 3. Training Recipe & Data Strategy

- **Parameter-Efficient Domain Adaptation (LoRA):** Rather than full-parameter retraining from scratch, Octen applied **LoRA fine-tuning** directly atop `Qwen/Qwen3-Embedding-8B` (merging adapters into the final safetensors checkpoint). Using LoRA acts as an implicit regularizer that preserves Qwen3-Embedding-8B's broad 100+ language generalization while sharply boosting enterprise retrieval.
- **Industry Vertical Data Mixture:** Focused heavily on high-value retrieval domains underrepresented in generic web-scraped datasets:
  - **Legal:** Long-form contracts, case law, and legal document retrieval.
  - **Finance:** Financial filings, earnings reports, and personal finance Q&A.
  - **Healthcare:** Medical Q&A, clinical dialogues, and health consultations.
  - **Code:** Programming problems, repository code search, and SQL query retrieval.
- **Anti-Overfitting Proof:** On the RTEB leaderboard (which splits evaluation into Public and hidden Private corpora), Octen-Embedding-8B scored **0.7953 Public** and **0.8157 Private** (higher on private unseen tasks than public ones!), validating genuine out-of-domain generalization rather than benchmark leakage.

---

## 4. Prompting & Inference Logic

From `config_sentence_transformers.json` and `README.md`:
- **Query Prompt:** `"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"`
- **Document Prompt (`config_sentence_transformers.json`):** `" "` (single space), and the model card's **Known Issues** explicitly warns users to prepend **`"- "`** (dash + space) when encoding documents without an instruction prefix:
  ```python
  documents = ["- " + doc for doc in documents]
  ```
  This mitigates an upstream tokenization/EOS artifact inherited from `Qwen3-Embedding-8B` (`Qwen/Qwen3-Embedding-8B/discussions/21`).
- **Padding Side:** **`padding_side="left"`** required when using raw `transformers` with `last_hidden_state[:, -1, :]`.

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Leaderboard Performance (Jan–Oct 2026):**
- **RTEB:** **80.45** Mean (Task) at Jan 2026 release (**0.7953 Public / 0.8157 Private**, #1 at launch; **#3 overall / #2 open-source** in Oct 2026 after Nemotron-3-Embed-8B and Voyage-4-Large).
- **MTEB Multilingual v2:** **#7 overall** (Oct 2026 MTEB API).

**Flaws & Architectural Trade-offs:**
1. **Inherited Causal & Prefix Quirks:** Carries over Qwen3-Embedding-8B's causal attention bottleneck and the unusual `"- "` document prefix workaround needed to avoid silent degradation on raw document encoding.
2. **High Compute & Vector Footprint:** 7.57B parameters (~15.1 GB BF16 VRAM) and 4,096-d embeddings require GPU serving and substantial ANN index RAM.
3. **Sparse/Lexical Blind Spot:** Pure dense retriever; still benefits from hybrid BM25 fusion on exact entity/legal-citation/SKU lookups.
4. **Limited Public Training Transparency:** While weights are Apache 2.0, exact LoRA rank/alpha, batch sizes, and proprietary vertical training corpora are not open-sourced in the same way as NVIDIA's Nemotron-3-Embed recipes.
