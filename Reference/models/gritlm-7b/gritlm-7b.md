# GritLM-7B — Architectural & R&D Deep-Dive

**Repository:** [`GritLM/GritLM-7B`](https://huggingface.co/GritLM/GritLM-7B)  
**Paper:** [Generative Representational Instruction Tuning (`arXiv:2402.09906`, ICLR 2025)](https://arxiv.org/abs/2402.09906)  
**Release Date:** February 2024 · **License:** Apache 2.0 · **Languages:** English + moderate multilingual

---

## 1. Core Modeling Logic & Forward Pass

`GritLM-7B` pioneered **Generative Representational Instruction Tuning (GRIT)**—unifying a **bidirectional text embedder** and an **autoregressive causal chat LLM** inside a single shared 7.24B-parameter Mistral-7B weight matrix, switching attention masks dynamically at runtime!

| Parameter | Value (`config.json` & `modeling_gritlm7b.py`) |
| :--- | :--- |
| **HF Architecture** | `MistralForCausalLM` (custom `modeling_gritlm7b.py` via `auto_map`) |
| **Exact Parameters** | 7,241,732,096 (7.24B, includes `lm_head`) |
| **Hidden Size ($d_{\text{model}}$)** | 4,096 |
| **Layers ($L$)** | 32 |
| **Attention Heads (Q / KV)** | 32 / 8 (GQA 4:1) |
| **FFN Intermediate Size** | 14,336 (`silu` / SwiGLU) |
| **Vocab Size** | 32,000 (`LlamaTokenizer`, `padding_side: "right"`, `pad_token: "<s>"`) |
| **Max Position Embeddings** | 32,768 (`sliding_window: 4096`, `rope_theta: 10000.0`) |
| **Attention Mechanism** | **Dual-Mode:** Bidirectional for embedding (`is_causal=False`), Causal for generation (`is_causal=True`) |
| **Precision (`torch_dtype`)** | `bfloat16` |

**Exact Layer Flow (verified in `modeling_gritlm7b.py`):**
- `modeling_gritlm7b.py` imports **both** `_prepare_4d_causal_attention_mask` and `_prepare_4d_attention_mask` (bidirectional), switching between them via a runtime `is_causal` flag passed into `MistralModel.forward()`.
- **Embedding Mode:** Sets `is_causal=False` (full bidirectional attention across all 32 layers) and bypasses `lm_head`, returning final-layer hidden states.
- **Generative Mode:** Sets `is_causal=True` (standard causal attention + KV-cache) and projects through `lm_head` to generate tokens—enabling **Doc-Caching RAG**, where the same model embeds passages and reuses/accelerates generation!

---

## 2. Pooling, Normalization & Projection

- **Pooling Strategy:** **Instruction-Excluded Mean Pooling** (over non-padding content tokens after masking out the `<|user|>\n{instruction}\n<|embed|>\n` prefix).
- **Projection Heads:** **None** for embedding (native 4,096-d); retains the full 32,000-vocab `lm_head` for generation.
- **L2 Normalization:** Applied to pooled embeddings before cosine similarity.
- **MRL Support:** **No** native Matryoshka truncation.

---

## 3. Training Recipe & Data Strategy

Per `arXiv:2402.09906` (Muennighoff et al., Contextual AI):
- **Joint Multi-Task Loss:** Simultaneously optimizes a weighted sum of **Contrastive InfoNCE Loss** ($\mathcal{L}_{\text{Rep}}$, bidirectional) and **Next-Token Prediction Cross-Entropy Loss** ($\mathcal{L}_{\text{Gen}}$, causal) on every training step:
  $$\mathcal{L}_{\text{GRIT}} = \lambda_{\text{Rep}} \mathcal{L}_{\text{Rep}} + \lambda_{\text{Gen}} \mathcal{L}_{\text{Gen}}$$
- **Full-Parameter Fine-Tuning:** Fine-tunes all 7.24B weights of `Mistral-7B-v0.1` (unlike E5-Mistral's LoRA) on:
  - **Representational data:** E5 synthetic + public retrieval/STS/classification datasets (~1.5M pairs, batch size 2,048 with GradCache).
  - **Generative data:** `Tülu 2` instruction-following dataset (~326K conversations).
- **Key Scientific Finding:** Joint generative + representational training incurred **virtually zero performance trade-off** on either MTEB or generative benchmarks compared to specialist models trained on the same data, while cutting RAG serving memory in half (1 model instead of 2).

---

## 4. Prompting & Inference Logic

Uses a unified chat-style template distinguishing embedding vs. generation modes:
- **Embedding Prompt:**
  ```text
  <|user|>
  {instruction}
  <|embed|>
  {text}
  ```
  (Documents use `<|embed|>\n{document}` with no user instruction.)
- **Generative Prompt:** `<|user|>\n{prompt}\n<|assistant|>\n`
- **Tokenizer Quirks:** `padding_side="right"`, `add_bos_token=true`, `add_eos_token=false`, and `pad_token="<s>"` (reusing BOS as pad token!). Requires the `gritlm` Python package or `trust_remote_code=True`.

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Performance:**
- **MTEB English v2:** **67.07** Mean(Task) (Retrieval 54.95, STS 83.03, Summarization 35.65).
- **MTEB Multilingual v2:** **60.92** (outperforming NV-Embed-v2's 56.29 on multilingual tasks thanks to Tülu 2 multilingual generative data!).
- **RTEB:** **67.24** (0.6187 Public / 0.7385 Private)—beating both `e5-mistral-7b-instruct` (59.87) and `NV-Embed-v2` (62.03)!

**Flaws & Architectural Trade-offs:**
1. **Serving Impedance Mismatch:** Production RAG systems scale embedders (stateless, high-batch, high-throughput) and generators (KV-cache bound, streaming) on completely different elasticity curves; coupling them in one 7B model complicates autoscaling and batching in vLLM/SGLang.
2. **Dated Base LLM & Custom Code:** Built on `Mistral-7B-v0.1` (32K vocab, 4K sliding window) with a 1,423-line forked `modeling_gritlm7b.py` that lags upstream `transformers` optimizations.
3. **Training Compute Overhead:** Full-parameter joint training with GradCache and large contrastive batches is significantly heavier than LoRA-based embedding fine-tuning.
