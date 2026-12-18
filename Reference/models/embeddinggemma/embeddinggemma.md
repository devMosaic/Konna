# Google EmbeddingGemma (300M & EmbeddingGemma 2) — Architectural & R&D Deep-Dive

**Repositories:** [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) (gated) · [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0)  
**Technical Reports:** [EmbeddingGemma (`arXiv:2509.20354`)](https://arxiv.org/abs/2509.20354) · [EmbeddingGemma 2 (`arXiv:2610.37364`)](https://arxiv.org/abs/2610.37364)  
**Release Dates:** v1 (300M): Sept 2025 · v2: Oct 6, 2026 · **Languages:** 100+ (incl. code)

---

## 1. Core Modeling Logic & Forward Pass

Google DeepMind's **EmbeddingGemma** family targets **on-device, edge, and mobile** semantic search by converting compact Gemma backbones into **bidirectional encoders** via encoder-decoder initialization (T5Gemma-style) and geometric embedding distillation. **EmbeddingGemma 2** upgrades the architecture to **Gemma 4** and adds **modular, selectively loadable vision (170M) and audio (300M) encoders** into one unified 768-d space.

| Parameter | EmbeddingGemma-300M (v1) | EmbeddingGemma 2 (Text + Multimodal) |
| :--- | :---: | :---: |
| **Backbone** | `Gemma3TextModel` (Bidirectional) | `EmbeddingGemma2Model` (Gemma 4 Bidirectional) |
| **Exact Parameters** | 302,863,104 (303M total; ~100M non-embed) | **744,371,512** (270M text = 130M backbone + 140M embedder; +170M Vision; +300M Audio) |
| **Modalities** | Text (100+ langs + code) | **Text, Code, Images, Video, Audio** (interleaved!) |
| **Hidden Size ($d_{\text{model}}$)** | 768 | 512 (text backbone) $\rightarrow$ **768** output projection |
| **Layers / Heads (Q / KV)** | 24L, GQA | 24L, 4Q / 2KV (local) & 1KV (global), **5:1 local:global** |
| **FFN Intermediate Size** | 1,152 (GeGLU) | 2,048 (GeGLU) |
| **Vocab Size** | 262,144 (`GemmaTokenizer`) | 262,144 (`GemmaTokenizer`) |
| **Max Context Length** | 2,048 tokens | **8,192 tokens** (262K RoPE pos capacity; 512/1024 sliding window) |
| **Vision / Audio Encoders** | None | `gemma4_vision` (16L, 768d, patch 16, axial RoPE) · `gemma4_audio` (12L, 1024d, conv5) |
| **License** | Gemma Terms (gated) | **Apache 2.0** (Gemma prohibited-use policy noted on card) |
| **Precision (`dtype`)** | `float32` / `bfloat16` | **`bfloat16` or `float32` ONLY (NO `float16`!)** |

**Selective Modality Loading (EmbeddingGemma 2):**
Because vision (170M) and audio (300M) encoders are decoupled, text-only deployments pass `config_kwargs={"vision_config": None, "audio_config": None}` to run strictly at **270M parameters (~191 MB active RAM quantized on mobile)**!

---

## 2. Pooling, Normalization & Projection

From `embeddinggemma-2/modules.json` and `1_Pooling/config.json`:
- **Pipeline:** `Transformer` $\rightarrow$ `Pooling (mean)` $\rightarrow$ `Normalize (L2)`.
- **Pooling Strategy:** **Mean pooling** (`pooling_mode: "mean"`, `include_prompt: true`) over bidirectional token representations (including visual/audio soft tokens for multimodal inputs).
- **Projection Layer:** EmbeddingGemma 2 projects the 512-d text backbone hidden states up to **768 dimensions** (`512 -> 768`), matching the unified multimodal space. (v1 used two dense projection layers `768 -> 3072 -> 768`.)
- **Matryoshka Representation Learning (MRL):** Native truncation at **768, 512, 256, and 128 dimensions** (up to 6× storage compression). **Must re-L2-normalize after slicing** (`truncate_dim=256, normalize_embeddings=True`). Down to 256d is nearly lossless on text; 128d degrades multimodal recall significantly.

---

## 3. Training Recipe & Data Strategy

Per `arXiv:2509.20354` (EmbeddingGemma v1) and `arXiv:2610.37364` (EmbeddingGemma 2):
1. **Encoder-Decoder Initialization (Bidirectional Warm-Start):** Instead of abruptly unmasking a causal decoder, Google initializes from a bidirectional encoder-decoder pretraining objective (T5Gemma-style), yielding far cleaner bidirectional representations at 270M–300M scale.
2. **Geometric Embedding Distillation:** Distills rich relational geometry from a massive proprietary teacher (`Gemini Embedding`) into the compact 270M–300M student using both contrastive InfoNCE and pairwise similarity/geometric alignment losses.
3. **Spread-Out Regularizer:** Explicitly adds a **KoLeo / spread-out regularizer** to prevent embedding collapse and maximize uniformity on the hypersphere—especially critical for preserving quality under INT4/INT8 weight quantization and MRL truncation.
4. **Soup / Checkpoint Merging:** Merges checkpoints trained on varied task/modality data mixtures to balance retrieval, code, classification, and multimodal alignment.

---

## 4. Prompting & Inference Logic

From `config_sentence_transformers.json` and `README.md`:
- **Structured Task Instruction Prefixes (Text Only; No Prefix for Raw Image/Video/Audio):**
  - **Search Query (`SearchQuery`):** `"task: search result | query: {query}"`
  - **Document (`Document`):** `"title: {title} | text: {content}"` (use `title: none` when untitled)
  - **Code Retrieval (`CodeRetrieval`):** `"task: code retrieval | query: {query}"`
  - **Classification / Clustering / STS:** `"task: classification | query: {content}"`, `"task: clustering | query: {content}"`, `"task: sentence similarity | query: {content}"`
- **Multimodal Interleaving:** Uses special placeholder tokens `<|image|>`, `<|video|>`, `<|audio|>` within an 8,192-token budget (280 tokens/image default, adjustable 70–1120 soft tokens; 140 tokens/video frame; 25 tokens/sec audio).
- **Padding Side:** `padding_side="right"` (`<bos>`, `<eos>`, `<pad>`).

---

## 5. Benchmarks, Flaws, Bottlenecks & Trade-offs

**Verified Performance (Oct 2026 MTEB Leaderboard vs. Official Card):**
- **EmbeddingGemma-300M (v1):** MTEB Eng v2 **69.67 (#34)** (Retrieval 55.69) · MTEB Multi v2 **61.14 (#31)** · MTEB Code v1 **68.76**.
- **EmbeddingGemma 2 (740M / 270M text):** Official card reports Eng v2 **68.46**, Multi v2 **61.36**, Code v1 **78.68 (+14% jump!)**; MTEB Leaderboard independent run scores Eng v2 **67.53 (#59, Retrieval 51.33)**, Multi v2 **60.52 (#40)**, Code v1 **77.88 (#17)**.

**Flaws & Architectural Trade-offs:**
1. **Strict `float16` Overflow Failure:** EmbeddingGemma 2's activation dynamic range exceeds FP16 limits—running in `float16` **silently emits NaNs or degraded embeddings without raising an error**. Must strictly use `bfloat16` or `float32`.
2. **Text Retrieval Regression in v2:** Adding 3 extra modalities + quadrupling context length inside a 130M text transformer backbone caused a noticeable drop in pure English text retrieval (**51.33** vs. v1's **55.69**), illustrating classic multimodal capacity tax at edge scale.
3. **Massive Vocabulary Ratio:** The 262,144-token Gemma vocabulary accounts for **140M of the 270M text parameters (>51%)**, though embeddings can be offloaded/quantized on-device.
4. **Heavy Framework Requirement (v2):** Requires `sentence-transformers >= 6.1.0` and `transformers >= 5.18` for interleaved multimodal dicts.
