# LLM Fundamentals & Architectures — Knowledge Map

> **Audience:** Full-stack developer transitioning to AI Engineer.
> **Scope:** Conceptual deep-dive. No code, no math derivations in depth — but enough mechanistic intuition to *reason* about models, debug them, and choose architectures.
> **How to use:** Each section is self-contained. Read top-to-bottom for a curriculum, or jump to any section as a reference.

---

## Table of Contents

1. [Transformer Architecture](#1-transformer-architecture)
2. [Positional Encodings](#2-positional-encodings)
3. [Tokenization](#3-tokenization)
4. [Major Model Families](#4-major-model-families)
5. [Key Architectural Innovations](#5-key-architectural-innovations)
6. [Pre-training vs Fine-tuning vs In-Context Learning](#6-pre-training-vs-fine-tuning-vs-in-context-learning)
7. [Scaling Laws](#7-scaling-laws)
8. [Context Window Extension](#8-context-window-extension)
9. [Decoding Strategies](#9-decoding-strategies)
10. [Hallucination](#10-hallucination)
11. [Key Papers & Recommended Reading](#11-key-papers--recommended-reading)

---

## 1. Transformer Architecture

### 1.1 The big picture
The Transformer (Vaswani et al., 2017 — "Attention Is All You Need") replaced recurrence and convolution with a single mechanism: **attention**. It processes the whole sequence in parallel, which is what makes GPU training of huge models possible.

A Transformer block (layer) does two things, sequentially:
1. **Self-attention** — let every token look at every other token to mix information.
2. **Feed-forward network (FFN)** — a position-wise MLP that transforms each token independently.

Around each sub-block there is **residual connection** (add) + **layer normalization**. In modern LLMs the norm is applied *before* the sub-block (**pre-norm**), which stabilizes deep training (e.g., RMSNorm in LLaMA, PaLM, Gemma).

### 1.2 Self-Attention
Core idea: each token produces three vectors from its embedding:
- **Query (Q)** — "what am I looking for?"
- **Key (K)** — "what do I offer?"
- **Value (V)** — "what information do I carry?"

For a token `i`, its attention score against token `j` is the dot product `Q_i · K_j` (similarity), scaled by `√d_k` to keep gradients stable, passed through softmax, and used to take a weighted average of the `V`s.

```
attention(Q, K, V) = softmax( QKᵀ / √d_k ) · V
```

- The `QKᵀ` matrix is **N×N** (N = sequence length) → this is why raw attention is **O(N²)** in compute and memory. Everything in §5 and §8 exists to tame this.
- The softmax is over the **keys** — it decides "how much of each other token's value I absorb."

### 1.3 Multi-Head Attention (MHA)
Instead of one attention computation, split Q/K/V into `h` smaller "heads" (each with dimension `d_k = d_model / h`). Each head learns to attend to a *different* relationship (syntax, coreference, long-range, etc.). Outputs are concatenated and projected back to `d_model`.

- More heads = more diverse relational patterns captured.
- Cost: stores `h` separate K and V sets → large **KV-cache** at inference (see §5.5).

### 1.4 Cross-Attention
In the encoder-decoder Transformer, the **decoder** attends to the **encoder's** output. Here:
- Q comes from the decoder (target sequence),
- K and V come from the encoder (source sequence).

This is how translation/summarization models let the output side "look at" the input side. Pure decoder-only LLMs (GPT, LLaMA, etc.) **do not use cross-attention** — they only use self-attention. Encoder-only (BERT) and encoder-decoder (T5) models do.

### 1.5 Causal vs Bidirectional Attention
The **attention mask** decides who can see whom:

| Type | Mask | Use | Example |
|------|------|-----|---------|
| **Causal / autoregressive** | Token `i` sees only tokens `≤ i` (lower triangular mask, future hidden) | Generation, next-token prediction | GPT, LLaMA, all chat LLMs |
| **Bidirectional** | Every token sees every other token | Understanding, classification, fill-in-blank | BERT |
| **Prefix / encoder-decoder** | Encoder = bidirectional; decoder = causal + cross-attn | Seq2seq (translate, summarize) | T5, BART |

- **Causal** is required for generation because you can't peek at the answer you're producing.
- **Bidirectional** lets a token use both left and right context — great for "understand this sentence" tasks but useless for generation (you'd be conditioning on future tokens that don't exist yet).

### 1.6 The full decoder-only block (what almost all modern LLMs are)
```
x → RMSNorm → Self-Attention (causal mask) → + x
x → RMSNorm → Feed-Forward (SwiGLU)        → + x
```
Stack this `L` times, then one final norm + a linear layer to vocab size → logits → softmax → next-token probability.

### 1.7 Why it works (intuition)
Attention is a **soft, content-based lookup** — differentiable database retrieval where the "index" is learned similarity. Stacking layers lets low-level features (syntax) compose into high-level features (semantics, world knowledge, reasoning) — the famous "induction heads" and "copy circuits" found in interpretability work.

---

## 2. Positional Encodings

Attention is **permutation-invariant** — shuffling the input doesn't change the QKᵀ math. So the model needs an explicit signal for *word order*. That's positional encoding.

### 2.1 Sinusoidal (original Transformer)
Fixed formula: for position `pos` and dimension `i`,
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```
- **Absolute** position; **fixed** (not learned).
- Has a useful property: `PE(pos+k)` is a linear function of `PE(pos)` → the model can learn relative positions.
- Issues: doesn't extrapolate to longer sequences; modern LLMs mostly replaced it.

### 2.2 Learned Absolute Positional Embeddings
A trainable lookup table: one vector per position index, added to the token embedding. BERT and GPT-2 use this. Simple, but capped at the trained max length and doesn't generalize past it.

### 2.3 RoPE — Rotary Position Embedding (Su et al., 2021)
**The dominant scheme in modern LLMs (LLaMA, Mistral, Gemma, Qwen, PaLM).**

Instead of *adding* a position vector, RoPE **rotates** the Q and K vectors in pairs of dimensions by an angle proportional to position:
- A token at position `m` gets its Q (and K) rotated by angle `m·θ`.
- The dot product `Q_m · K_n` then depends only on the **relative** distance `(m − n)`, because rotating both vectors by their angles makes the inner product encode relative position.

Why it matters:
- Encodes **relative** position natively (better inductive bias for language).
- Composes cleanly with the attention dot product.
- This is the scheme that all context-extension tricks (§8) build on.
- Key hyperparameter: `rope_theta` (base frequency, e.g., 10 000 default, but LLaMA 3 uses 500 000 to push longer-context capability).

### 2.4 ALiBi — Attention with Linear Biases (Press et al., 2021)
No position vectors at all. Instead, a **static bias** is added to the attention scores *before* softmax: closer tokens get a smaller penalty, distant tokens a larger penalty, linearly with distance.

```
score(i, j) = Q_i·K_j / √d_k  −  m · |i − j|
```
where `m` is a head-specific slope.

- **Zero extra parameters**, no position embeddings.
- **Extrapolates to longer contexts out-of-the-box** far better than learned/sinusoidal (this was its headline result).
- Used by MPT, BLOOM, and variants. Less common than RoPE in the newest open models.

### 2.5 Relative Positional Bias (T5, DeBERTa)
T5 adds a learned, bucketed **bias term** `b_{i−j}` to each attention score based on relative distance bucket. DeBERTa extends this with disentangled content/position attention. Powerful but more complex; mostly in encoder models.

### 2.6 Comparison
| Scheme | Type | Learned? | Extrapolates? | Used by |
|--------|------|----------|--------------|---------|
| Sinusoidal | Absolute | No | Poor | Original Transformer |
| Learned | Absolute | Yes | No | BERT, GPT-2 |
| RoPE | Relative (rotary) | No (rotations) | With tricks (§8) | LLaMA, Mistral, Gemma, Qwen |
| ALiBi | Bias on scores | No | Yes (good) | MPT, BLOOM |
| T5 bias | Relative bias | Yes | No | T5, DeBERTa |

---

## 3. Tokenization

Text → integers the model can consume. A **tokenizer** maps raw text to a vocabulary of tokens and back. Subword methods dominate because they balance vocabulary size, unseen-word handling, and sequence length.

### 3.1 BPE — Byte-Pair Encoding (Sennrich et al., 2016)
- Start with a vocabulary of **characters / bytes**.
- Repeatedly merge the **most frequent adjacent pair** of symbols into a new token.
- Stop when you hit the target vocab size.
- GPT-2, GPT-3, LLaMA (1 & 2), and Qwen use BPE (LLaMA via SentencePiece).
- **Advantage:** common words stay whole; rare words break into subwords; no UNK tokens for known scripts.

### 3.2 WordPiece (Wu et al., 2016 — BERT)
- Like BPE but chooses merges by **likelihood** (how much a merge increases the probability of the training data), not raw frequency.
- Used by BERT, DistilBERT, Electra, and the original multilingual models.
- Tends to produce slightly different splits than BPE.

### 3.3 SentencePiece (Kudo & Richardson, 2018)
- A **framework**, not a single algorithm — implements BPE *and* Unigram.
- Works directly on **raw Unicode** (no pre-tokenization by whitespace), so it handles languages without word boundaries (Chinese, Japanese, Thai) cleanly.
- Uses the **byte-fallback** idea (any character → byte tokens) so **no token is ever unknown**.
- Used by LLaMA, T5, PaLM, Qwen (SentencePiece+BPE), Gemma-adjacent tooling.

### 3.4 Unigram (Kudo, 2018)
- The **opposite** direction from BPE: start with a *large* vocab, then **probabilistically remove** tokens until you reach the target size, using a language-model likelihood.
- Gives **multiple candidate segmentations** → useful for **noise-aware** training and as the basis for **sentencepiece sampling**. Great for morphologically rich languages.
- Used by SentencePiece-based models (e.g., parts of T5/mT5, ALBERT variants).

### 3.5 Byte-level BPE (Radford et al., 2019 — GPT-2)
- Operates on **bytes (256 symbols)** as the base alphabet, then BPE on top.
- **Any text → valid tokens**, even emoji, code, or unknown scripts. Eliminates UNK entirely.
- GPT-2/3/4, Claude-style tokenizers, and many modern ones use byte-level BPE.

### 3.6 Why tokenization matters to you (AI Engineer)
- **Token count = cost & latency.** "Hello world" is ~1–2 tokens in English but more in some languages; non-Latin scripts are often token-inefficient (a known fairness/cost issue).
- **Vocab size** affects embedding memory and generation quality (Gemma uses 256K for multilingual reach; LLaMA 3 uses 128K for efficiency).
- **Tokenization mismatches** break fine-tuning / continued pre-training — always reuse the base model's tokenizer.
- **Special tokens** (`<bos>`, `<eos>`, `<pad>`, `<|im_start|>`) are part of the vocab and must be handled in chat templates.
- Compression rate (chars per token) is a real quality/efficiency metric across languages.

---

## 4. Major Model Families

### 4.1 GPT — Generative Pre-trained Transformer (OpenAI)
- **Decoder-only, causal**, trained with next-token prediction.
- GPT-1/2/3 established the "pre-train on massive web text, then prompt / few-shot" paradigm.
- GPT-3 (175B, 2020) showed **in-context learning** emerges at scale (§6).
- GPT-4+ are multimodal and architecturally undisclosed, but remain decoder-only autoregressive in spirit.
- Tokenizer: byte-level BPE.

### 4.2 BERT — Bidirectional Encoder Representations from Transformers (Google, 2018)
- **Encoder-only, bidirectional.**
- Pre-trained with **Masked Language Modeling** (predict randomly masked tokens) + **Next Sentence Prediction**.
- No generation; produces a contextual *embedding* per token → used for classification, retrieval, NER, QA.
- Launched the "pre-train then fine-tune" era for understanding tasks.
- DistilBERT, RoBERTa, DeBERTa are descendants.

### 4.3 T5 — Text-to-Text Transfer Transformer (Google, 2019)
- **Encoder-decoder**; frames *every* task (translation, classification, QA, summarization) as **text → text**.
- Uses **span corruption** pre-training ("replace a span of tokens with a sentinel").
- Relative positional bias (§2.5).
- mT5, FLAN-T5, UL2 are descendants. Good for seq2seq and instruction-style tasks.

### 4.4 LLaMA — Large Language Model Meta AI (Meta)
- **Decoder-only, causal**, heavily optimized standard Transformer.
- Architecture: **RMSNorm pre-norm, SwiGLU FFN, RoPE, GQA (from v2)**, BPE tokenizer via SentencePiece.
- LLaMA 1 (2023): 7B–65B, 2T tokens, 2K context.
- LLaMA 2 (2023): 40% more data (2T tokens), **doubled context (4K)**, **GQA on 34B/70B** for faster inference; added chat fine-tunes (RLHF).
- LLaMA 3 (2024): **128K vocab** (15% fewer tokens), GQA on all sizes, **15T+ tokens**, 8B/70B (+ 405B later). Found that **overtraining far past Chinchilla-optimal** (8B trained on ~15T vs ~200B Chinchilla-optimal) keeps improving log-linearly — a key modern insight.
- The "Llama ecology" (Mistral, Gemma, Qwen) all descends architecturally from LLaMA's recipe.

### 4.5 Mistral (Mistral AI)
- **Decoder-only**, 7B, Apache-2.0.
- Key innovations: **GQA** + **Sliding Window Attention (SWA, window 4096)** + **Rolling Buffer KV-cache**.
- SWA gives a *theoretical* attention span of ~131K via stacked layers despite a small window.
- **Mixtral 8x7B**: same body but **MoE** — 8 experts, top-2 routing → 47B total params, ~13B active. Matches LLaMA-2-70B at 6× inference speed.

### 4.6 Gemma (Google DeepMind)
- Lightweight open models (2B/9B/27B), built from **Gemini** research.
- **Decoder-only**, RoPE, **GeGLU** (approximated), RMSNorm, **GQA (num_groups=2)**.
- **Interleaved local + global attention**: every other layer is sliding-window (4096) vs global (8192).
- 2B/9B trained with **knowledge distillation** instead of pure next-token prediction.
- Vocab 256K (multilingual Gemini vocab).

### 4.7 Qwen (Alibaba)
- Large family (0.5B → 72B dense + MoE).
- Architecture: **GQA, SwiGLU, RoPE, QKV bias, RMSNorm, pre-norm** (→ same recipe as LLaMA).
- Context: **Dual Chunk Attention (DCA) + YaRN** for long context; Qwen2.5 supports **128K context** on most sizes.
- MoE variant: **Qwen2-57B-A14B** (57B total, 14B active, 8 experts + shared experts).
- Qwen2.5 trained on **18T tokens**, 7 sizes open-sourced, mostly Apache-2.0.
- Tokenizer: BPE (SentencePiece-style), 151,646 base vocab, unified vocab for multimodal from 2.5.

### 4.8 Claude (Anthropic)
- Proprietary **decoder-only** transformer family (Claude 1 → 3.5/3.7 → 4/4.5 → 5 line).
- Architecture details are **not publicly disclosed**; known externally via behavior and model cards.
- Established the **constitutional AI / RLHF** alignment lineage and long-context leadership (200K production, 1M capable since Claude 3).
- Strong coding, agentic, and tool-use capabilities; context-window awareness and server-side compaction in recent versions.
- Practically: you interact via API; you reason about it through its **context window, tool use, extended thinking, and prompt-caching** features rather than weights.

### 4.9 Family comparison cheat-sheet
| Family | Direction | Pretrain objective | Pos. enc. | Notable |
|--------|-----------|--------------------|-----------|----------|
| GPT | Decoder | Next-token | Learned→RoPE | In-context learning at scale |
| BERT | Encoder | Masked LM | Learned | Understanding/embeddings |
| T5 | Enc-Dec | Span corrupt. | Rel. bias | Text-to-text framing |
| LLaMA | Decoder | Next-token | RoPE | Modern open base recipe |
| Mistral | Decoder | Next-token | RoPE | SWA + GQA + MoE (Mixtral) |
| Gemma | Decoder | Next-token/distill | RoPE | Interleaved local/global attn |
| Qwen | Decoder | Next-token | RoPE | DCA+YaRN, MoE, 128K |
| Claude | Decoder | (undisclosed) | (undisclosed) | Alignment, long context, tools |

---

## 5. Key Architectural Innovations

### 5.1 GQA — Grouped-Query Attention (Ainslie et al., 2023)
- **Problem:** MHA stores one K/V head per Q head → huge KV-cache at inference (memory-bound, slow).
- **Idea:** Use **fewer K/V heads** than Q heads; multiple Q heads *share* a K/V head group.
- Spectrum:
  - **MHA** (n_kv = n_q) — best quality, biggest cache.
  - **MQA** (n_kv = 1) — smallest cache, fastest, but quality drop.
  - **GQA** (n_kv between) — the sweet spot (e.g., LLaMA-70B uses 8 KV heads for 64 Q heads).
- **Effect:** ~much smaller KV-cache → higher batch size, higher throughput, faster decode. Adopted by LLaMA 2+, Mistral, Gemma, Qwen.

### 5.2 Sliding Window Attention (SWA) — Mistral
- Each token attends only to the **last W tokens** in its layer (not the whole sequence).
- Because layers are **stacked**, information still propagates: after `k` layers a token "sees" `k·W` tokens back (Mistral: W=4096 → ~131K theoretical span at layer 32).
- **Rolling Buffer Cache:** the KV-cache is a fixed-size ring buffer (overwrite old entries) → constant memory regardless of sequence length.
- Trades a little long-range fidelity for linear inference cost. Pairs naturally with FlashAttention 2.

### 5.3 MoE — Mixture of Experts (Shazeer et al., 2017; GShard; Mixtral)
- Replace the **dense FFN** in some/all layers with **N expert FFNs** + a **router** (tiny linear gating network).
- Per token, the router picks **top-k experts** (Mixtral: top-2 of 8). Output = weighted sum of chosen experts.
- **Sparse param count** (all weights) vs **active param count** (per-token) → you get model *capacity* at ~dense *compute* cost.
- **Benefits:** scale params without scaling FLOPs/tokens → cheaper inference per token.
- **Costs:** harder training (load balancing, router collapse), **expert parallelism** across GPUs, larger RAM to hold all experts.

### 5.4 Flash Attention (Dao et al., 2022+)
- **Not** a model architecture but the **IO-aware exact attention algorithm** that makes long context feasible.
- Standard attention materializes the **N×N attention matrix** in GPU HBM → O(N²) memory, memory-bound.
- FlashAttention **tiles** Q/K/V into SRAM and uses **online softmax** to compute exact attention **without ever writing the N×N matrix to HBM**.
- Result: **O(N) memory**, 2–16× speedup, enables 100K+ contexts.
- **FlashAttention-2** (better parallelism), **FA-3** (Hopper/TMA/FP8), **FA-4** (Blackwell) progressively raise GPU utilization.
- Key takeaway for you: "the model uses FlashAttention" means *exact* attention, just computed far more efficiently — no quality loss.

### 5.5 KV-Cache
- During **autoregressive generation**, the K and V for all previous tokens are **recomputed every step** in naive attention.
- The **KV-cache** stores them so each new token only computes its *own* Q/K/V and attends to the cached past → turns O(N²) per token into O(N).
- **Memory = batch × layers × seq_len × (n_kv_heads × head_dim) × 2 (K+V) × bytes.** This is the dominant inference memory cost for long contexts.
- GQA and SWA directly shrink it. **PagedAttention** (vLLM) manages it like virtual memory to avoid fragmentation.

### 5.6 Other notable innovations (short notes)
- **SwiGLU / GeGLU**: gated FFN activations (Shazeer 2020) — replace ReLU FFN, improve quality; used everywhere modern.
- **RMSNorm**: simpler, faster layer norm (no mean centering) — standard in LLaMA/Gemma/Qwen.
- **Pre-norm + residual**: training stability for very deep nets.
- **Rotary embeddings**: see §2.3.
- **Mixture of Depths / early exit**: skip layers per token (efficiency research).
- **Speculative decoding**: draft + verify to speed generation (inference trick, not architecture).

---

## 6. Pre-training vs Fine-tuning vs In-Context Learning

### 6.1 Pre-training
- Train on **massive unlabeled corpora** (trillions of tokens) with a **self-supervised objective**: next-token prediction (decoders) or masked-token (encoders).
- Goal: absorb **world knowledge, grammar, reasoning priors** into weights.
- Extremely expensive (millions of GPU-hours); done once.
- Produces a "base" model that is good at continuation but not instruction-following.

### 6.2 Fine-tuning
- Continue training the **weights** on a narrower, often labeled/curated dataset.
- **Supervised Fine-Tuning (SFT):** train on (instruction, response) pairs → model learns to follow commands / chat.
- **RLHF / DPO / PPO:** align outputs to human preferences (helpfulness, safety). RLHF = reward model + policy optimization (PPO); DPO = direct preference optimization (simpler, no separate reward model).
- **Parameter-efficient fine-tuning (PEFT):** LoRA, QLoRA, adapters — update tiny low-rank matrices instead of all weights → fine-tune a 70B model on one GPU.
- **Domain adaptation / continual pre-training:** further pre-train on specialized text (legal, medical, code).
- Changes the model permanently; needs a training run.

### 6.3 In-Context Learning (ICL)
- **No weight updates.** You teach the model at *inference* time by putting examples/instructions in the **prompt**.
- Emerged at scale (GPT-3): few-shot prompting — "here are 3 examples, now do the 4th."
- Closely related: **zero-shot** (just instructions), **chain-of-thought (CoT)** (prompt it to "think step by step").
- The reason context window size and prompt engineering matter so much.
- **Trade-off:** ICL costs tokens/latency every call and is bounded by context; fine-tuning is upfront cost but persistent.

### 6.4 When to use which (practical)
| Goal | Method |
|------|--------|
| General capability, knowledge | Pre-training (someone else did it) |
| Follow instructions / chat | SFT + alignment (fine-tune) |
| New task, few examples, fast iterate | In-context learning (prompting) |
| Stable, high-volume, specific format | Fine-tuning (SFT/LoRA) |
| Domain knowledge (legal/medical) | Continual pre-training or RAG |
| Reduce hallucinations on facts | RAG + grounded prompts |

---

## 7. Scaling Laws

Empirical power-law relationships: model loss improves predictably as you scale **parameters (N)**, **data (D)**, and **compute (C)**. This is why "just make it bigger" worked.

### 7.1 Kaplan et al. (2020) — "Scaling Laws for Neural Language Models"
- Loss `L` follows power laws in N, D, C (over 7 orders of magnitude).
- Conclusion: **scale model size faster than data.** Optimal: `N ∝ C^0.73`, `D ∝ C^0.27`.
- Implication the field followed: train big models on relatively modest data, stop early.

### 7.2 Chinchilla (Hoffmann et al., 2022) — "Training Compute-Optimal LLMs"
- Re-derived with 400+ models: the field had been **under-training** models.
- Conclusion: **scale model size and data equally.** Optimal: `N ∝ C^0.50`, `D ∝ C^0.50`.
- Rule of thumb: **~20 tokens per parameter** (D ≈ 20N) for compute-optimal training.
- Demonstrated by training **Chinchilla (70B)** on **1.4T tokens**, beating **Gopher (280B)** trained with the same FLOPs. Smaller + better-trained > bigger + under-trained.

### 7.3 Reconciling the two
- Much of the gap is **methodology**: Kaplan counted *non-embedding* params/compute at *small scale*; Chinchilla counted *total*. After correction the estimates largely agree (Pearce et al., 2024).
- **Takeaway:** use Chinchilla as the practical target, but note modern practice **overtrains** (LLaMA 3 trained 8B on 15T vs Chinchilla-optimal ~200B) because inference cost dominates lifecycle and more data keeps helping.

### 7.4 What scaling laws mean for you
- They predict **loss**, not capability ceiling — emergent abilities (reasoning, CoT) appear non-linearly at scale.
- They guide **training budget allocation** and "is a bigger model worth it?"
- They explain why **data quality and quantity** matter as much as parameter count.
- Compute estimate: ~**6 FLOPs per parameter per token** for training (forward+backward).

---

## 8. Context Window Extension

Models are trained with a fixed max position (e.g., RoPE base = 10 000, context 2048/4096/8192). Going beyond it naively **breaks position encoding** (perplexity spikes). Several methods fix this — almost all target **RoPE**.

### 8.1 Position Interpolation (PI) — Chen et al., 2023 (kaiokendev)
- Problem: RoPE at position `L'` > trained `L` rotates "too fast" → unfamiliar angles.
- Fix: **compress** positions by scale `s = L'/L` (use position `m/s`). The model now sees angles it was trained on, just denser.
- Needs **a bit of fine-tuning** on longer sequences. Simplest baseline.

### 8.2 NTK-aware Interpolation (bloc97, 2023)
- PI scales *all* dimensions equally → loses **high-frequency** detail needed to distinguish nearby tokens.
- NTK-aware changes the **RoPE base** `b → b' = b · s^(d/(d-2))`, spreading interpolation pressure: high frequencies scaled less, low frequencies more.
- Works **without fine-tuning** better than PI, but slightly extrapolates some dims (worse if you *do* fine-tune). Code Llama used this (base = 1M).

### 8.3 Dynamic NTK (emozilla, 2023)
- Inference-time variant of NTK-aware: **dynamically** adjust the scale as sequence length grows, no fine-tuning. Used by Qwen 7B originally.

### 8.4 NTK-by-parts (bloc97, 2023)
- Treats RoPE dims by **wavelength**:
  - λ ≪ context → don't interpolate (keep high-freq local precision);
  - λ ≥ context → interpolate fully;
  - in-between → blend.
- Best when **fine-tuned** on longer data.

### 8.5 YaRN — Yet another RoPE extensioN (Peng et al., 2023)
- Combines **NTK-by-parts** + an **attention temperature `t`** rescale on the softmax (corrects attention entropy after extension).
- Needs **~10× fewer tokens and 2.5× fewer steps** than PI.
- **Dynamic-YaRN**: extends >2× context with **zero fine-tuning** via Dynamic Scaling.
- State-of-the-art, drop-in for RoPE models (LLaMA family). Used by Qwen (with DCA).

### 8.6 Other methods
- **ALiBi** (§2.4): extrapolates natively — no extension method needed.
- **Dual Chunk Attention (DCA)** (Qwen): splits long sequences into chunks, preserves cross-chunk relative position; pairs with YaRN.
- **LongLoRA, Position Interpolation variants, Self-Extend**: additional research approaches.

### 8.7 Caveat — "context window" vs "effective context"
A model may *technically* accept 128K tokens but **recall degrades** ("lost in the middle," context rot). Always evaluate **needle-in-a-haystack** and real retrieval before trusting a long context for RAG/agents.

---

## 9. Decoding Strategies

Decoding = how we turn the next-token probability distribution into a chosen token, repeatedly.

### 9.1 Greedy Decoding
- Always pick the **highest-probability** token.
- Deterministic, fast, but repetitive and prone to degeneration. Baseline.

### 9.2 Beam Search
- Keep the **top-k partial sequences** (beams) at each step, expand, keep best by cumulative score.
- Good for **tasks with one right answer** (translation, parsing); bad for open-ended text (over-confident, repetitive).

### 9.3 Temperature
- Scales logits before softmax: `softmax(logits / T)`.
  - **T < 1** → sharper, more confident, less random.
  - **T > 1** → flatter, more diverse, more random.
  - **T = 0** ≈ greedy (deterministic).
- Controls **creativity vs fidelity**.

### 9.4 Top-k Sampling
- Restrict to the **k most likely** tokens, renormalize, sample.
- Adds diversity but `k` is fixed → can include weird tokens (if k large) or cut off good ones (if k small).

### 9.5 Top-p (Nucleus) Sampling (Holtzman et al., 2019)
- Take the **smallest set of tokens whose cumulative prob ≥ p**, renormalize, sample.
- **Adaptive** cutoff — better than fixed-k; the standard for open-ended generation (often p=0.9, T=0.7).

### 9.6 Contrastive Decoding (Su et al., 2022)
- Contrast an **expert** (large model / low temp) with an **amateur** (small model / high temp) distribution: boost tokens the expert favors that the amateur doesn't.
- Reduces boring/output generic text; improves factuality and diversity.

### 9.7 Other
- **Typical decoding (θ)**: sample near the expected entropy.
- **Min-p**: dynamic cutoff relative to top token prob.
- **Speculative / constrained decoding**: speed (draft-verify) or force valid output (JSON, grammar) — inference engineering, not pure sampling.

### 9.8 Choosing
| Need | Use |
|------|-----|
| Deterministic, code/JSON | Greedy / T≈0 + constraints |
| Creative writing | T=0.7–1.0, top-p=0.9 |
| Translation / structured | Beam search or low T |
| Factual, less generic | Contrastive / lower T + RAG |

---

## 10. Hallucination

"Hallucination" = fluent, confident, **but incorrect or unsupported** output. Critical for production AI.

### 10.1 Types
- **Factuality hallucination:** wrong facts, figures, citations, people, dates.
- **Intrinsic / faithful:** contradicts the provided source/context (e.g., mis-summarizes your doc).
- **Extrinsic:** fabricates info not in source (invented papers, quotes, APIs).
- **Contextual drift:** loses track of constraints / user intent mid-conversation.
- **Spurious / ungrounded generation:** confabulation from parametric memory when it should say "I don't know."

### 10.2 Causes
- **Parametric memory over-reliance:** the model "knows" patterns but not verified facts; fills gaps plausibly.
- **Training data noise/biased frequencies:** memorizes web misinformation.
- **Next-token objective mismatch:** models optimize *plausibility*, not *truthfulness*.
- **Ambiguity / underspecification** in prompt.
- **Long context / attention dilution:** info lost in the middle ("lost in the middle").
- **Knowledge cutoff:** asks about events after training.
- **Decoding:** high temperature amplifies low-probability (wrong) tokens.
- **Over-confidence calibration:** probability ≠ truth; models rarely express uncertainty.

### 10.3 Mitigation
**At inference / system level:**
- **RAG (Retrieval-Augmented Generation):** ground answers in retrieved documents; cite sources. The single biggest practical fix.
- **Prompting:** "answer only from the context," "say I don't know if unsure," step-by-step.
- **Uncertainty / self-consistency:** ask multiple times, check agreement; self-reflection / verification passes.
- **Constrained decoding:** force citation, structured output, schema adherence.
- **Calibration:** temperature tuning, logit thresholds, verbalized confidence.

**At training level:**
- **SFT on high-quality, grounded data**; preference training (RLHF/DPO) that penalizes hallucinations.
- **Knowledge distillation**, curated corpora (LLaMA 3 up-sampled factual sources to dampen hallucinations).
- **Constitutional / red-team alignment.**

**At evaluation level:**
- Faithfulness & factuality benchmarks (TruthfulQA, HaluEval, RAGAS, FaithEval); human eval for high-stakes.

### 10.4 Mental model
Hallucination is mostly a **calibration + grounding** problem, not an intelligence deficit. The model is a brilliant improv actor — your job is to **give it a script (context) and check its claims (evaluation/RAG)**.

---

## 11. Key Papers & Recommended Reading

### Foundational
1. **Attention Is All You Need** — Vaswani et al., 2017 (NeurIPS). The Transformer. `arXiv:1706.03762`
2. **Bayes-by-Backprop / …** (not needed) — instead: **"Deep Residual Learning"** (He et al., 2015) for residual intuition.

### Attention & efficiency
3. **"Attention Is All You Need"** (above) — self/cross/multi-head attention.
4. **FlashAttention** — Dao et al., 2022 (NeurIPS). `arXiv:2205.14135`
5. **FlashAttention-2** — Dao, 2023. `arXiv:2307.08691`
6. **GQA** — Ainslie et al., 2023. `arXiv:2305.13245`
7. **MoE / GShard** — Lepikhin et al., 2020. `arXiv:2006.16668`
8. **Mixtral of Experts** — Jiang et al., 2024. `arXiv:2401.04088`
9. **Sparse Transformers / Blockwise** — Child et al., 2019 (sliding window lineage). `arXiv:1904.10509`

### Positional encodings
10. **RoPE** — Su et al., 2021 (RoFormer). `arXiv:2104.09864`
11. **ALiBi** — Press et al., 2021. `arXiv:2108.12409`
12. **T5** — Raffel et al., 2019 (relative bias). `arXiv:1910.10683`

### Tokenization
13. **BPE** — Sennrich et al., 2016. `arXiv:1508.07909`
14. **WordPiece** — Wu et al., 2016 (Google NMT). `arXiv:1609.08144`
15. **SentencePiece** — Kudo & Richardson, 2018. `arXiv:1808.06226`
16. **Unigram LM** — Kudo, 2018. `arXiv:1804.10959`
17. **GPT-2 byte-level BPE** — Radford et al., 2019.

### Model families
18. **GPT-3 / "Language Models are Few-Shot Learners"** — Brown et al., 2020. `arXiv:2005.14165`
19. **BERT** — Devlin et al., 2018. `arXiv:1810.04805`
20. **T5** — Raffel et al., 2019 (see #12).
21. **LLaMA** — Touvron et al., 2023. `arXiv:2302.13971`
22. **LLaMA 2** — Touvron et al., 2023. `arXiv:2307.09288`
23. **Mistral 7B** — Jiang et al., 2023. `arXiv:2310.06825`
24. **Gemma 2** — Gemma Team, 2024. `arXiv:2408.00118`
25. **Qwen2** — Yang et al., 2024. `arXiv:2407.10671`
26. **Qwen2.5** — Qwen Team, 2024. `arXiv:2412.15115`
27. **Claude 3 family** — Anthropic, 2024 (model card / system card).

### Scaling laws
28. **Kaplan et al. (2020)** — "Scaling Laws for Neural Language Models." `arXiv:2001.08361`
29. **Chinchilla** — Hoffmann et al., 2022 (NeurIPS). `arXiv:2203.15556`
30. **Reconciling Kaplan & Chinchilla** — Pearce et al., 2024. `arXiv:2406.12907`

### Context extension
31. **Position Interpolation (PI)** — Chen et al., 2023. `arXiv:2306.15595`
32. **YaRN** — Peng et al., 2023 (ICLR 2024). `arXiv:2309.00071`
33. **NTK-aware / Dynamic NTK** — bloc97 / emozilla (community, 2023; see YaRN paper for accounts).
34. **Code Llama** — Rozière et al., 2023 (NTK-aware, base 1M). `arXiv:2308.12950`
35. **Dual Chunk Attention (DCA)** — An et al., 2024. `arXiv:2404.13298`

### Decoding
36. **The Curious Case of Neural Text Degeneration** — Holtzman et al., 2019 (top-p/nucleus). `arXiv:1904.09751`
37. **Contrastive Decoding** — Su et al., 2022. `arXiv:2210.00036`
38. **Typical Decoding** — Meister et al., 2022. `arXiv:2202.00666`

### Hallucination & alignment
39. **TruthfulQA** — Lin et al., 2021 (measuring hallucination). `arXiv:2109.07958`
40. **RLHF "InstructGPT"** — Ouyang et al., 2022. `arXiv:2203.02155`
41. **DPO (Direct Preference Optimization)** — Rafailov et al., 2023. `arXiv:2305.18290`
42. **RAG (Retrieval-Augmented Generation)** — Lewis et al., 2020. `arXiv:2005.11401`
43. **Constitutional AI** — Bai et al., 2022 (Anthropic). `arXiv:2212.08073`
44. **HaluEval / FaithEval** — benchmark papers for hallucination.

### Recommended secondary reading (conceptual, dev-friendly)
- **"The Illustrated Transformer"** — Jay Alammar (visual intuition for attention).
- **"The Illustrated GPT-2"** — Jay Alammar.
- **"LLM Visualization"** — bbycroft.net (interactive 3D model).
- **"Karpathy: Let's build GPT from scratch"** — YouTube (mechanics).
- **"Stanford CS336 / CS324"** lecture notes (modern LLM design).
- **"Scaling Laws for ML"** — Epoch AI explainer.
- **"LLM Intuitions"** — Explorer (context extension, RoPE deep-dive).
- **"Mechanistic Interpretability"** — Anthropic, Neel Nanda (RED, Ameisen) for how circuits form.

---

## Quick Reference — One-Liners

- **Transformer** = parallel attention + FFN; permutation-invariant without position info.
- **Self-attention** = content-based soft lookup; O(N²) → the root problem.
- **MHA/GQA/MQA** = trade KV-cache size vs quality.
- **RoPE** = rotate Q/K by position → relative position; basis for all context extension.
- **ALiBi** = linear distance bias; extrapolates natively.
- **BPE/WordPiece/Unigram/SentencePiece** = subword tokenization; byte-level = no UNK.
- **GPT** = decoder/causal; **BERT** = encoder/bidirectional; **T5** = enc-dec/text-to-text.
- **LLaMA/Mistral/Gemma/Qwen** = modern decoder-only, RoPE+GQA+SwiGLU+RMSNorm lineage.
- **MoE** = sparse experts → big capacity, small per-token cost.
- **FlashAttention** = IO-aware exact attention → O(N) memory, enables long context.
- **KV-cache** = stored keys/values; dominant inference memory.
- **Pre-train** = knowledge; **fine-tune** = behavior; **ICL** = prompt-time learning.
- **Kaplan**: scale model fast. **Chinchilla**: scale model + data equally (~20 tokens/param).
- **Context extension**: PI → NTK-aware → NTK-by-parts → YaRN (RoPE rescale + temperature).
- **Decoding**: greedy/beam = deterministic; temp/top-k/top-p = sampling; contrastive = quality.
- **Hallucination** = calibration + grounding problem → fix with RAG, citing, eval, alignment.
