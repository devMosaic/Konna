# Jina-Embeddings-v4 & v5 — Architectural & R&D Deep-Dive

**Repositories:** [`jinaai/jina-embeddings-v4`](https://huggingface.co/jinaai/jina-embeddings-v4) · [`jinaai/jina-embeddings-v5-text-small`](https://huggingface.co/jinaai/jina-embeddings-v5-text-small) · [`jinaai/jina-embeddings-v5-text-nano`](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano)  
**Papers:** [jina-embeddings-v4 (`arXiv:2506.18902`)](https://arxiv.org/abs/2506.18902) · [jina-embeddings-v5 (`arXiv:2602.15547`)](https://arxiv.org/abs/2602.15547)  
**Release Dates:** v4: June 2025 · v5-text: February 18, 2026 · **License:** **CC BY-NC 4.0 (Non-Commercial)**

---

## 1. Core Modeling Logic & Forward Pass

Jina AI's v4 and v5 families showcase the **Task-Specific LoRA Adapter** paradigm—resolving multi-task objective conflict (retrieval vs. clustering vs. STS vs. classification) by routing each task through its own lightweight LoRA adapter over a shared backbone.

| Parameter | jina-embeddings-v4 | jina-embeddings-v5-text-small | jina-embeddings-v5-text-nano |
| :--- | :---: | :---: | :---: |
| **Backbone** | `Qwen2.5-VL-3B-Instruct` (VLM) | `Qwen/Qwen3-0.6B-Base` (Decoder) | `EuroBERT/EuroBERT-210m` (Encoder) |
| **Exact Parameters** | 3,754,885,248 (3.75B) | 596M base / **677M** w/ adapters | 212M base / **239M** w/ adapters |
| **Modalities** | Text + Images / Visual Docs | Text (119+ languages) | Text (119+ languages) |
| **Hidden Size ($d_{\text{model}}$)** | 2,048 (ViT: 1,280, 32L) | 1,024 | 768 |
| **Layers / Heads (Q/KV)** | 36L, 16Q / 2KV (GQA) | 28L, 16Q / 8KV (GQA) | 12L, 12Q / 12KV (Bidirectional) |
| **Max Sequence Length** | 32,768 (128K M-RoPE) | 32,768 (`rope_theta: 3,500,000`) | 8,192 (`rope_theta: 1,000,000`) |
| **Attention Mechanism** | Causal (Text) + ViT Windowed | Causal GQA (`Qwen3Model`) | **Bidirectional** (`EuroBERT`) |
| **Retrieval Modes** | **Dense + Multi-Vector (128d)** | Dense (MRL + Binary-robust) | Dense (MRL + Binary-robust) |
| **Task LoRA Adapters** | `retrieval`, `text-matching`, `code` | `retrieval`, `text-matching`, `clustering`, `classification` | `retrieval`, `text-matching`, `clustering`, `classification` |

**Exact Layer Flow (verified directly in `modeling_jina_embeddings_v4.py` & `modeling_jina_embeddings_v5.py`):**
- **v4 (`JinaEmbeddingsV4Model`):** Subclasses `Qwen2_5_VLForConditionalGeneration` with custom `MultiAdapterLinear` layers (`custom_lora_module.py`) that dynamically select the active LoRA adapter per `task_label` inside a single batched forward pass! Outputs both **single-vector** (mean-pooled over `last_hidden_state`, 2,048-d) and **multi-vector** (`nn.Linear(2048, 128)` ColPali-style per-token/per-patch late-interaction embeddings).
- **v5-text-small (`JinaEmbeddingsV5Model`):** Subclasses `peft.PeftMixedModel` wrapping `Qwen3Model` (note `rope_theta` bumped from `1,000,000` to `3,500,000` for stronger 32K extrapolation!). Calls `self.set_adapter([task])` at runtime, runs the causal forward pass, and extracts the **last non-padding token** (`sequence_lengths = mask.sum(dim=1) - 1`).
- **v5-text-nano:** Wraps bidirectional `EuroBERT-210m` (`modeling_eurobert.py`, SwiGLU + RoPE, 128K Llama-3-style vocab) with the same 4 task LoRA adapters.
- **Production Deployment Shortcut:** Because `PeftMixedModel` complicates vLLM/TEI/ONNX serving, Jina also publishes **pre-merged single-task repos** (e.g., `jina-embeddings-v5-text-small-retrieval`) with ONNX exports.

---

## 2. Pooling, Normalization & Projection

- **v4:** **Mean pooling** for dense single-vector (2,048-d, MRL: `128, 256, 512, 1024, 2048`) + learned linear projection `2048 -> 128` for ColPali/ColBERT multi-vector retrieval. L2-normalized.
- **v5-text-small:** **Last-token pooling** (1,024-d, MRL: `32, 64, 128, 256, 512, 768, 1024`), L2-normalized (`F.normalize(pooled[:, :truncate_dim], p=2, dim=-1)`).
- **v5-text-nano:** Mean pooling over bidirectional EuroBERT (768-d, MRL down to 32d), L2-normalized.

---

## 3. Training Recipe & Data Strategy

- **v4:** Jointly optimizes single-vector InfoNCE + ColBERT MaxSim late-interaction loss + MRL across text-only and visually rich PDF/document-image corpora (ViDoRe-style), training separate LoRA adapters (`retrieval`, `text-matching`, `code`) to prevent task interference.
- **v5 (`arXiv:2602.15547`):** Combines **two-stage embedding distillation from `Qwen3-Embedding-4B`** (aligning the 0.6B/239M student space to a 4B teacher) with **task-specific contrastive fine-tuning** per LoRA adapter, plus MRL and binary-quantization robustness regularization.

---

## 4. Prompting & Inference Logic

- **v4:** Prepends `"Query: "` or `"Passage: "` (`PREFIX_DICT` in `modeling_jina_embeddings_v4.py`); images are wrapped in Qwen2.5-VL chat templates (`<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|>\n`).
- **v5:** Prepends `"Query: "` or `"Document: "` (`prompt_name="query"` / `"document"`) AND requires specifying `task="retrieval" | "text-matching" | "clustering" | "classification"` to activate the matching LoRA adapter.

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Performance:**
- **jina-embeddings-v5-text-small (677M):** MTEB Eng v2 **71.7** (official card; highest multilingual sub-1B model on Eng v2 at launch) · MMTEB **67.7**.
- **jina-embeddings-v4 (3.75B):** RTEB **71.05** (0.6652 Public / 0.7664 Private), plus top-tier ViDoRe visual document retrieval.

**Flaws & Architectural Trade-offs:**
1. **Non-Commercial License (`CC BY-NC 4.0`):** Neither v4 nor v5 can be self-hosted commercially without purchasing a Jina license or using Jina API / Elastic Inference Service—the single biggest barrier to enterprise adoption.
2. **Task-Adapter Operational Complexity:** Base checkpoints require `peft` + `trust_remote_code=True` and task routing; switching tasks changes the active adapter weights, meaning embeddings generated under `task="retrieval"` and `task="clustering"` live in **different vector spaces** and cannot be mixed in one index.
3. **v4 Multi-Vector Storage Overhead:** Retaining 128-d vectors for every visual patch + text token explodes index size on PDF pages compared to single-vector dense models.
