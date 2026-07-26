# LLM Fine-tuning & Model Customization — Knowledge Map

> A conceptual map for a full-stack developer transitioning to AI Engineer. No code — mental models, tradeoffs, and decision frameworks.

---

## 0. The Big Picture: Where Fine-tuning Fits

A production LLM system has a **spectrum of customization levers**, from cheapest/fastest to most expensive:

1. **Prompt engineering** — change behavior via instructions only. Zero training.
2. **RAG (retrieval-augmented generation)** — inject external knowledge at inference. No weight changes.
3. **Fine-tuning** — change the model's *weights* to bake in style, format, skills, or knowledge.
4. **Continual pre-training** — extend the base model's fundamental knowledge on large new corpora.
5. **Pre-training from scratch** — rarely justified outside frontier labs.

**Golden rule:** Fine-tuning teaches *behavior and form* (how to respond); RAG supplies *facts and freshness* (what to know). Reach for fine-tuning when you need consistent format/style/tone, a specialized skill, latency/cost reduction (smaller model matching a bigger one), or when prompt-stuffing is too brittle. Reach for RAG when knowledge changes often or must be cited. They are complementary, not competing.

---

## 1. Fine-tuning Approaches: Full vs PEFT

### Full Fine-tuning (FFT)
- Updates **every parameter** in the model.
- Maximum expressive capacity; can most deeply reshape behavior.
- **Costs:** requires memory for weights + gradients + optimizer states (Adam ≈ 2 extra copies) + activations. Rule of thumb: FFT in fp16/bf16 with Adam needs ~**16 bytes/param** (2 weights + 2 grad + 8 optimizer + activations). A 7B model → ~112GB+, i.e. multiple high-end GPUs.
- **Risks:** catastrophic forgetting, overfitting on small datasets, one full copy of weights per task (storage-heavy).

### PEFT (Parameter-Efficient Fine-Tuning)
Core idea: freeze the base model, train a **tiny number of new/added parameters**. Achieves near-FFT quality on many tasks at a fraction of the cost, and lets you ship small "adapters" instead of full model copies.

#### LoRA (Low-Rank Adaptation)
- **Insight:** the weight *update* ΔW during fine-tuning has low intrinsic rank. Represent ΔW = B·A where A and B are small low-rank matrices (rank `r`, e.g. 8–64).
- Only A and B are trained; base weights frozen. Adapters are megabytes, not gigabytes.
- **Key hyperparameters:** `r` (rank — capacity), `alpha` (scaling; effective scale = alpha/r), target modules (which layers get adapters — often attention q/k/v/o, sometimes MLP), dropout.
- At inference, adapters can be **merged** back into base weights (zero added latency) or kept separate (hot-swappable per task).

#### QLoRA (Quantized LoRA)
- Loads the frozen base model in **4-bit** (NF4 — NormalFloat4, an information-theoretically optimal quant for normally-distributed weights), then trains LoRA adapters in higher precision on top.
- Innovations: **NF4** quantization, **double quantization** (quantize the quantization constants), **paged optimizers** (offload optimizer state to CPU to survive memory spikes).
- **Impact:** fine-tune a 65B model on a single 48GB GPU; 7B fits comfortably on consumer 24GB (even 16GB). The democratizing technique.
- Tradeoff: slightly slower per step (dequant overhead), tiny quality gap vs 16-bit LoRA in practice.

#### AdaLoRA (Adaptive LoRA)
- Not all layers deserve equal rank. AdaLoRA **dynamically allocates the rank budget** across layers based on importance (via SVD-based sensitivity scoring), pruning unimportant singular values during training.
- Better parameter efficiency than fixed-rank LoRA when budget is tight.

#### DoRA (Weight-Decomposed Low-Rank Adaptation)
- Decomposes weights into **magnitude** and **direction** components; applies LoRA to the directional part while training magnitude separately.
- Closes more of the gap to full fine-tuning than vanilla LoRA, especially at low ranks, with negligible extra inference cost after merge.

#### IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)
- Even lighter than LoRA: learns **element-wise scaling vectors** that rescale keys, values, and FFN activations. Adds far fewer parameters than LoRA.
- Great for extreme parameter efficiency and multi-task settings; less expressive than LoRA for heavy behavioral change.

### Decision Framework
| Situation | Choice |
|---|---|
| Abundant compute, need max quality, big behavior shift | Full fine-tuning |
| Single/few GPUs, want ~FFT quality cheaply | QLoRA |
| Many tasks, hot-swap adapters, merge for prod | LoRA |
| Tight param budget, want auto rank allocation | AdaLoRA |
| Want LoRA quality closer to FFT at low rank | DoRA |
| Extreme efficiency, multi-task | IA³ |

---

## 2. Training Paradigms

### SFT (Supervised Fine-Tuning)
- Train on **(input, desired output)** pairs with standard next-token cross-entropy loss, typically masking the loss on the prompt so the model learns to *produce* completions.
- The workhorse: teaches format, task skills, and tone. Foundation before any preference optimization.
- **Instruction tuning** is SFT on diverse *(instruction, response)* data (e.g. FLAN, Alpaca-style) to make a base model follow instructions and generalize to unseen tasks. It's SFT with breadth as the goal.

### RLHF (Reinforcement Learning from Human Feedback)
- Three stages: (1) SFT base, (2) train a **reward model** on human preference comparisons (which of two responses is better), (3) optimize the policy against the reward model using RL — classically **PPO** — with a KL penalty to stay near the SFT model (prevents reward hacking / mode collapse).
- Powerful but **complex and unstable**: four models in memory (policy, ref, reward, value), reward hacking, hyperparameter sensitivity. This is what aligned ChatGPT-class models.

### DPO (Direct Preference Optimization)
- **Skips the explicit reward model and RL loop.** Reformulates preference learning as a simple classification-style loss directly on preference pairs (chosen vs rejected), using the model itself as its own implicit reward.
- Far simpler and more stable than PPO-RLHF, comparable quality on many tasks. Now the default preference-tuning method for most practitioners.
- Needs a reference model and paired preference data (chosen/rejected).

### KTO (Kahneman-Tversky Optimization)
- Preference tuning that needs only a **binary "good/bad" label per example** — not paired comparisons. Inspired by prospect theory (humans weight losses/gains asymmetrically).
- Easier data collection (thumbs up/down works). Useful when you have unpaired signal at scale.

### ORPO (Odds Ratio Preference Optimization)
- **Combines SFT and preference alignment into a single stage** with no reference model. Adds an odds-ratio penalty to the SFT loss that disfavors rejected responses.
- Simplifies the pipeline (one step instead of SFT→DPO) and removes the reference-model memory cost.

### Constitutional AI (CAI / RLAIF)
- Replace much human feedback with **AI feedback** guided by a written "constitution" (a set of principles). The model critiques and revises its own outputs against the principles (supervised phase), then preferences are generated by an AI judge (RL phase → RLAIF).
- Scales alignment data generation and encodes explicit, auditable values. Pioneered by Anthropic.

### Mental Model
`Base → (continual pre-train?) → SFT/instruction-tune → preference optimization (DPO/RLHF/KTO/ORPO) → eval`. ORPO can collapse the last two SFT+pref steps into one.

---

## 3. Data — The Real Bottleneck

> "Fine-tuning quality is 80% data, 20% method." Small, clean, well-formatted datasets routinely beat large noisy ones.

### Dataset Creation
- **Sources:** human-written, extracted from logs/support tickets, distilled from a stronger model (teacher→student), templated from structured data.
- **Format matters:** consistent chat template / prompt structure; the model learns the *shape* of your data. Mismatched templates at train vs inference silently degrade quality.
- **Size:** instruction-following can emerge from ~1k *high-quality* examples (the "LIMA hypothesis" — Less Is More for Alignment). Skill/format tasks often need only hundreds to low thousands.

### Synthetic Data Generation
- Use a strong model to generate instructions and/or responses (Self-Instruct, Evol-Instruct/WizardLM style "instruction evolution" to increase complexity, distillation from teacher models).
- **Risks:** distribution narrowing, factual errors propagated, model-collapse if you train on too much of your own output over generations, licensing constraints on teacher outputs.
- Best practice: mix synthetic with real, add verification/filtering, and diversify seed prompts.

### Curation & Quality Filtering
- Heuristic filters (length, language ID, toxicity, boilerplate removal), model-based quality scoring (reward/judge models rate examples), difficulty/diversity sampling.
- **Deduplication** — critical. Near-duplicate and exact-duplicate examples cause memorization, inflate eval, waste compute. Techniques: exact hashing, **MinHash + LSH** for near-dupes, semantic dedup via embeddings. Also dedup train against eval sets to prevent **contamination** (leaked benchmark data → fake scores).
- **Decontamination:** actively remove any overlap with benchmark test sets.

### Balance
- Mix task types to preserve generality; over-concentration on one narrow task accelerates catastrophic forgetting. Curriculum ordering (easy→hard) can help.

---

## 4. Quantization

Reduce numerical precision of weights (and sometimes activations) to shrink memory and speed inference, trading a little accuracy.

| Method | Stage | Typical use | Notes |
|---|---|---|---|
| **bitsandbytes** | Load-time / training | QLoRA training, quick 8-bit/4-bit loading | NF4/INT8, easiest in the HF ecosystem, on-the-fly; used *during* fine-tuning |
| **GPTQ** | Post-training (PTQ) | GPU inference | One-shot, layer-wise, error-compensating quant to 4-bit; needs calibration data; fast GPU inference |
| **AWQ** (Activation-aware Weight Quant) | Post-training | GPU inference | Protects the ~1% salient weights by scaling based on activation magnitudes; often better quality than GPTQ at 4-bit, fast |
| **GGUF** (llama.cpp) | Post-training | CPU / Apple Silicon / edge / mixed CPU-GPU | Flexible bit levels (2–8 bit, k-quants); the standard for local/consumer deployment via llama.cpp/Ollama |

### When to Use Each
- **Training on limited hardware →** bitsandbytes (4-bit NF4) via QLoRA.
- **Serving on GPUs at scale →** AWQ or GPTQ (AWQ often edges out on quality; both integrate with vLLM/TGI).
- **Running locally / CPU / Mac / edge →** GGUF.
- **Need highest fidelity →** stay in 8-bit or bf16; quantization always costs *some* accuracy, worse at very low bit-widths and on small models.

### Tradeoffs
- Lower bits → less memory + faster + cheaper, but degrading accuracy (especially reasoning) below 4-bit.
- Quantize **after** fine-tuning for deployment; **during** fine-tuning only via QLoRA-style setups.
- Larger models tolerate aggressive quantization better than small ones.

---

## 5. Model Merging

Combine multiple fine-tuned models (or a fine-tune + base) **without training**, in weight space. Cheap way to fuse capabilities, reduce forgetting, or ensemble skills. Popularized by tools like `mergekit`.

- **Linear merging (Model Soups):** weighted average of weights. Simple; works best when models share a common ancestor / lineage.
- **SLERP (Spherical Linear Interpolation):** interpolate along the hypersphere between two models' weights rather than a straight line — preserves geometric properties better than naive averaging. Limited to merging two models at a time.
- **TIES-Merging:** **T**rim, **E**lect **S**ign, merge. Resolves interference between task vectors by (1) trimming small-magnitude changes, (2) electing a consensus sign per parameter, (3) averaging only agreeing values. Handles many models at once.
- **DARE (Drop And REscale):** randomly drops a large fraction of the delta parameters (task vector) and rescales the rest — reduces redundancy/interference; often combined with TIES (DARE-TIES).

**Task-vector mental model:** a fine-tune's delta from base is a "task vector"; merging is arithmetic on these vectors (add skills, negate to unlearn). Merging works best among models fine-tuned from the *same base checkpoint*.

---

## 6. Training Infrastructure / Frameworks

| Tool | Sweet spot | Notes |
|---|---|---|
| **Unsloth** | Fast, memory-efficient single-GPU LoRA/QLoRA | Custom Triton kernels → ~2x faster, big VRAM savings; great for solo devs/consumer GPUs |
| **Axolotl** | Config-driven fine-tuning, many models/methods | YAML-first; supports FFT, LoRA, QLoRA, DPO, ORPO, multi-GPU (DeepSpeed/FSDP); community standard for reproducible recipes |
| **HF Trainer / TRL** | General-purpose, ecosystem integration | `transformers` Trainer + TRL (SFTTrainer, DPOTrainer, PPOTrainer, ORPOTrainer); maximal flexibility, most integrations |
| **torchtune** | Native PyTorch, hackable, lean | Official PyTorch library; readable recipes, good for custom research and scaling with FSDP |

**Scaling primitives to know:** DeepSpeed ZeRO (shard optimizer/grad/params across GPUs), FSDP (PyTorch's Fully Sharded Data Parallel), gradient checkpointing (trade compute for memory), gradient accumulation (simulate large batch), mixed precision (bf16/fp16), flash attention (fast, memory-efficient attention).

**Chooser:** solo + consumer GPU → Unsloth; reproducible team recipes → Axolotl; deep customization → torchtune or raw TRL.

---

## 7. Evaluation Benchmarks

No single number tells the story — evaluate on **capability + your task + safety**.

- **MMLU** (Massive Multitask Language Understanding): 57 subjects, multiple-choice knowledge/reasoning. Broad knowledge proxy; heavily contaminated over time — interpret cautiously.
- **HumanEval:** Python code generation from docstrings, scored by unit tests (pass@k). Standard coding benchmark (see also MBPP, BigCodeBench).
- **MT-Bench:** multi-turn conversation quality, **LLM-as-a-judge** (GPT-4 grades) across categories. Measures chat/instruction-following.
- **AlpacaEval:** single-turn instruction following, win-rate vs a reference judged by an LLM. Length-controlled version corrects verbosity bias.

**Other essentials:** GSM8K / MATH (math reasoning), ARC, HellaSwag, TruthfulQA (factuality/hallucination), IFEval (strict instruction adherence), MMLU-Pro / GPQA (harder knowledge).

**Evaluation pitfalls:**
- **Contamination** — benchmark data leaked into training inflates scores. Decontaminate.
- **LLM-as-judge biases** — position bias, verbosity bias, self-preference. Use pairwise + controls.
- **Benchmark ≠ your task** — always build a **held-out task-specific eval set** and, ideally, human/vibe checks + production A/B. Tools: lm-evaluation-harness, HELM.

---

## 8. Domain Adaptation vs General Capability

- **Domain adaptation:** specialize for medicine, law, code, a company's style, etc. Gains on-domain performance and efficiency.
- **The tension:** narrow specialization tends to erode broad general ability (a form of forgetting) — the **specialization–generalization tradeoff**.
- **Mitigations:** mix in general/instruction data (replay), use PEFT (adapters localize change and preserve the frozen base), lower learning rates, fewer epochs, and merge the specialist back with the base/generalist.
- Decide by asking: does the deployment need *only* the narrow skill, or must it stay a competent generalist too?

---

## 9. Continual Pre-training (CPT)

- Continue the **self-supervised (next-token) pre-training** objective on a large new corpus — to add a language, domain jargon, or fresh knowledge the base never saw.
- Distinct from SFT: CPT adds *knowledge/representations*; SFT adds *behavior/format*. Typical pipeline: CPT → SFT → preference tuning.
- **Risks & mitigations:** catastrophic forgetting of original abilities → **replay** original-distribution data, **re-warm then decay** the learning rate, and keep a data mixture rather than pure new-domain text.
- Use when RAG/SFT can't supply enough deep, pervasive domain knowledge (e.g., a whole new language or highly specialized corpus).

---

## 10. Catastrophic Forgetting

- **Definition:** learning new tasks/data overwrites previously learned capabilities — the network's shared weights get repurposed.
- **Why it happens:** gradient updates for the new objective move weights away from configurations that supported old skills; worse with high LR, many epochs, narrow data, full fine-tuning.
- **Mitigations:**
  - **Replay / rehearsal:** mix in original or general-purpose data.
  - **PEFT (LoRA/adapters):** freeze the base → most knowledge preserved by construction.
  - **Regularization:** EWC (Elastic Weight Consolidation) and similar penalize changes to important weights; KL penalty to a reference (as in RLHF/DPO).
  - **Lower LR, fewer epochs, early stopping.**
  - **Model merging:** blend the fine-tune back with the base to recover lost generality.
- Always measure it: keep a **general-capability eval** alongside your task eval to catch regressions.

---

## 11. Cost Estimation & Optimization

### What drives cost
- **Memory** (fits or doesn't on your GPUs) and **GPU-hours** (dataset size × epochs × step time), plus data-prep labor and inference serving cost.
- FFT memory ≈ 16 bytes/param (bf16 + Adam); QLoRA cuts trainable footprint by ~10–20x by freezing a 4-bit base.

### Rough sizing intuition
- 7B QLoRA: single 16–24GB consumer GPU, hours.
- 7B full fine-tune: multi-GPU (80GB-class) or ZeRO/FSDP sharding.
- Cost scales roughly with params × tokens processed × epochs.

### Optimization levers
- **QLoRA / PEFT** — biggest single lever (memory + cost).
- **Gradient checkpointing** — fit bigger models (trades compute for memory).
- **Gradient accumulation** — large effective batch on small VRAM.
- **Mixed precision (bf16)**, **flash attention**, **packing** (concatenate short samples to fill context, less padding waste).
- **Fewer epochs + higher-quality data** — usually beats more epochs on noisy data (also avoids overfitting/forgetting).
- **Spot/preemptible instances**, **the smallest model that meets quality**, **early stopping** on a val metric.
- **Serving side:** quantize (AWQ/GPTQ/GGUF), batch requests, use vLLM/TGI (paged attention), distill to a smaller model.

### Build-vs-buy
- Compare fine-tuning + self-hosting against API usage: fine-tuning wins at high, steady volume, privacy needs, latency control, or when a small tuned model beats a big general API. APIs win for low/spiky volume and fast iteration.

---

## 12. Key Papers (conceptual anchors)

**PEFT**
- LoRA: *Low-Rank Adaptation of Large Language Models* (Hu et al., 2021)
- QLoRA: *Efficient Finetuning of Quantized LLMs* (Dettmers et al., 2023)
- AdaLoRA (Zhang et al., 2023); DoRA (Liu et al., 2024); IA³ / *Few-Shot PEFT* (Liu et al., 2022)
- Prefix-Tuning (Li & Liang, 2021); Prompt Tuning (Lester et al., 2021) — precursors

**Alignment / Preference**
- InstructGPT: *Training LMs to follow instructions with human feedback* (Ouyang et al., 2022) — RLHF blueprint
- DPO: *Direct Preference Optimization* (Rafailov et al., 2023)
- KTO (Ethayarajh et al., 2024); ORPO (Hong et al., 2024)
- Constitutional AI (Bai et al., 2022, Anthropic); RLAIF

**Instruction / Data**
- FLAN: *Finetuned Language Models Are Zero-Shot Learners* (Wei et al., 2021)
- Self-Instruct (Wang et al., 2022); Alpaca (Stanford, 2023); WizardLM / Evol-Instruct (Xu et al., 2023)
- LIMA: *Less Is More for Alignment* (Zhou et al., 2023)

**Quantization**
- GPTQ (Frantar et al., 2022); AWQ (Lin et al., 2023); LLM.int8()/bitsandbytes (Dettmers et al., 2022)

**Merging**
- Model Soups (Wortsman et al., 2022); Task Arithmetic (Ilharco et al., 2022); TIES-Merging (Yadav et al., 2023); DARE (Yu et al., 2023)

**Foundational / Scaling**
- Scaling Laws (Kaplan et al., 2020); Chinchilla (Hoffmann et al., 2022); *Attention Is All You Need* (Vaswani et al., 2017)
- EWC: *Overcoming Catastrophic Forgetting* (Kirkpatrick et al., 2017)

---

## Quick Decision Cheatsheet

- **Just need knowledge/facts, changing often?** → RAG, not fine-tuning.
- **Need consistent format/style/skill?** → SFT (start with QLoRA).
- **Have preference data / want alignment?** → DPO (or ORPO to merge with SFT).
- **Limited GPU?** → QLoRA + Unsloth/Axolotl + gradient checkpointing.
- **Deploying locally?** → GGUF. **Serving on GPU?** → AWQ/GPTQ + vLLM.
- **Fuse multiple specialists cheaply?** → mergekit (TIES/DARE/SLERP).
- **Worried about forgetting?** → PEFT + data replay + measure a general eval.
- **Always** build a task-specific held-out eval; never trust benchmarks alone.
