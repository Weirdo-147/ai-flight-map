# MLOps / LLMOps & Production AI — Knowledge Map

> For a full-stack dev transitioning to AI Engineer. Conceptual deep-dive across the full lifecycle of running LLMs in production.

## Mental Model: MLOps vs LLMOps

- **MLOps**: lifecycle discipline for classical ML — data pipelines, feature stores, training, model registry, deployment, monitoring, retraining. You usually own the model weights and the training loop.
- **LLMOps**: specialization for large language models. Key shift: you often *consume* a foundation model (API or open weights) rather than train it. The center of gravity moves from *training* to **prompting, retrieval, evaluation, serving, and orchestration**. Non-determinism, token-based cost, latency, and safety become first-class concerns.
- **Production AI**: the superset — the engineering, reliability, and economics of shipping AI features that real users depend on (SLAs, cost ceilings, safety, observability).

Core tensions you constantly trade off: **quality ↔ latency ↔ cost ↔ safety**. Almost every technique below is an attempt to move one of these without wrecking the others.

---

## 1) Model Serving

The layer that turns model weights into a network endpoint answering requests efficiently under concurrency.

### Why LLM serving is hard
- **Autoregressive generation**: tokens produced one at a time; output length is unknown up front, so request duration varies wildly.
- **Two phases**: **prefill** (process the whole prompt in parallel, compute-bound) and **decode** (generate tokens one by one, memory-bandwidth-bound). They have very different performance profiles.
- **KV cache**: attention keys/values for every prior token are cached to avoid recomputation. It grows with sequence length × batch size and dominates GPU memory — the main scaling bottleneck.
- **Memory bandwidth bound**: decode is limited by how fast weights + KV cache stream from VRAM, not raw FLOPs.

### Key serving techniques
- **Continuous (in-flight) batching**: instead of waiting for a fixed batch, requests join and leave the batch every step. Massively improves GPU utilization and throughput vs static batching.
- **PagedAttention**: manage KV cache in non-contiguous fixed-size "pages" (like OS virtual memory) to eliminate fragmentation and enable near-100% memory use. Core innovation behind vLLM.
- **Tensor / pipeline parallelism**: split a model across GPUs (tensor = within a layer, pipeline = across layers) when it won't fit on one device.
- **Speculative decoding**: a small draft model proposes several tokens; the big model verifies them in one pass (see §12).
- **Chunked prefill**: interleave prefill of long prompts with ongoing decode to avoid latency spikes.

### The engines
- **vLLM**: high-throughput open-source engine. PagedAttention + continuous batching. OpenAI-compatible API, tensor parallelism, quantization support, prefix caching. Default choice for self-hosting open-weight models at scale.
- **TGI (Text Generation Inference)**: HuggingFace's production server. Continuous batching, tensor parallelism, streaming, tight HF ecosystem integration. Solid, well-supported.
- **Triton Inference Server (NVIDIA)**: general-purpose multi-framework server (not LLM-specific). Runs TensorRT, ONNX, PyTorch, etc. Paired with **TensorRT-LLM** backend for highly optimized LLM inference. Best raw performance on NVIDIA hardware but heavier to operate. Also handles non-LLM models, model ensembles, dynamic batching.
- **Ollama**: developer-friendly local runtime wrapping llama.cpp. One-command model pulls, simple REST API, great for laptops/prototyping and small self-hosted deployments. Not built for high-concurrency production.
- **llama.cpp**: C/C++ inference engine, CPU-first with GPU offload. Powers GGUF quantized models. Runs on commodity hardware, edge, Apple Silicon. The foundation many local tools build on.

### Selection heuristics
- Prototyping locally → Ollama / llama.cpp.
- Self-hosting open models at scale → vLLM (or TGI).
- Max performance on NVIDIA, willing to invest ops → TensorRT-LLM + Triton.
- Don't want to run infra at all → managed API (OpenAI, Anthropic) or serverless GPU (Modal, RunPod, Together, Fireworks).

---

## 2) Quantization for Deployment

Reducing the numeric precision of weights (and sometimes activations) to shrink memory and speed up inference, trading a little accuracy for large efficiency gains.

### Why it matters
- Model memory ≈ params × bytes/param. FP16 = 2 bytes; a 70B model ≈ 140GB. At 4-bit ≈ 35GB — fits on a single GPU. Quantization is what makes big models runnable on modest hardware.
- Decode is memory-bandwidth bound, so smaller weights also mean **faster** generation, not just smaller footprint.

### Core concepts
- **Precision levels**: FP32 → FP16/BF16 → INT8 → INT4 (and lower). Fewer bits = smaller/faster, more quality risk.
- **PTQ (Post-Training Quantization)**: quantize an already-trained model. Cheap, no retraining. Most deployment quantization is PTQ.
- **QAT (Quantization-Aware Training)**: simulate quantization during training so the model learns to tolerate it. Higher quality, expensive.
- **Weight-only vs weight+activation**: weight-only (common for LLMs) keeps activations in higher precision; harder to quantize activations due to outliers.
- **Calibration**: run representative sample data through the model to pick optimal quantization scales/ranges.
- **Outlier handling**: a few large-magnitude activations dominate error; methods differ mainly in how they protect these.
- **Group/block-wise quantization**: quantize small groups of weights with their own scale to preserve accuracy.

### The methods
- **GGUF**: file *format* (successor to GGML) used by llama.cpp. Packages weights + metadata + tokenizer. Supports many quant levels (Q4_K_M, Q5_K_M, Q8_0, etc. — K-quants use mixed precision per block). CPU/edge friendly, the standard for local inference.
- **GPTQ**: PTQ method using second-order (Hessian) info to minimize error layer by layer. 4-bit weight-only, GPU-oriented, fast inference. Needs calibration data.
- **AWQ (Activation-aware Weight Quantization)**: protects the ~1% of "salient" weight channels most important to activations by scaling rather than clipping them. Strong accuracy at 4-bit, popular in vLLM/TGI.
- **bitsandbytes**: on-the-fly 8-bit and 4-bit (NF4) quantization. NF4 + double quantization underpins **QLoRA** fine-tuning. Easiest path (load a HF model in 4-bit with one flag); great for training/experiments, generally slower inference than GPTQ/AWQ.
- **HQQ (Half-Quadratic Quantization)**: fast, calibration-free quantization (no dataset needed) that stays accurate at low bit-widths. Quick to apply.
- Others worth knowing: **SmoothQuant** (shifts activation outliers into weights for INT8 weight+activation), **SpQR**, **EXL2**, **FP8** (native on newer NVIDIA GPUs — good accuracy/speed balance), **TensorRT-LLM INT4/INT8**.

### Practical guidance
- Q4_K_M / 4-bit is the usual sweet spot: ~4x smaller with modest quality loss.
- Below 3-bit, quality degrades noticeably.
- Match method to runtime: GGUF→llama.cpp/Ollama; GPTQ/AWQ→vLLM/TGI; bitsandbytes→HF Transformers & QLoRA.

---

## 3) Prompt Management

Treating prompts as versioned, testable, deployable artifacts — not strings buried in code.

### Why it's an ops concern
- Prompts are the "source code" of LLM behavior; a one-word change can shift quality, cost, and safety.
- Non-engineers (PMs, domain experts) often want to iterate on prompts without a code deploy.
- You need to know *which* prompt version produced a given output when debugging.

### Core concepts
- **Prompt versioning**: every prompt has an immutable version/hash; changes are tracked like git commits. Enables rollback and reproducibility.
- **Prompt registry / template store**: centralized repository of prompt templates (with variables), decoupled from application code. Fetch by name+version at runtime.
- **Templating**: parameterized prompts (Jinja-style variables, few-shot slots, system/user role structure). Separates structure from data.
- **A/B testing**: serve prompt variant A vs B to traffic slices, compare quality/cost/latency metrics on real users to pick a winner.
- **Prompt experiments / playgrounds**: iterate and compare variants against a fixed eval set before shipping.
- **Environment promotion**: dev → staging → prod prompt lifecycle, mirroring code deployment.
- **Decoupled deployment**: update the prompt in the registry without redeploying the app (fast iteration, but needs guardrails so a bad prompt can't silently ship).

### Tooling
- LangSmith, Langfuse, PromptLayer, Humanloop, Agenta, Vellum, Helicone all offer prompt management + versioning to varying degrees. Some teams roll their own with git + a config service.

---

## 4) Evaluation Pipelines

Systematically measuring quality — the hardest, most important LLMOps discipline, because outputs are open-ended and non-deterministic.

### Why classic metrics fall short
- No single "accuracy": correctness is often subjective, multi-dimensional (helpful, faithful, safe, on-format).
- Same input → different outputs. You measure distributions/tendencies, not fixed values.

### Types of evaluation
- **Offline eval**: run the system against a fixed, curated **eval dataset ("golden set")** before deployment. Reproducible, gate for CI/CD. Includes regression testing (did this change break known-good cases?).
- **Online eval**: measure on live production traffic — real inputs, real users. Captures the true distribution but is noisy and needs proxy signals.
- **Human eval**: humans rate/rank outputs (Likert scores, pairwise comparisons). Gold standard for nuanced quality; slow and expensive. Manage rater agreement (inter-annotator reliability).
- **LLM-as-judge**: use a strong LLM to score outputs against a rubric or compare two responses. Scalable and cheap-ish; correlates decently with humans. Caveats: **position bias, verbosity bias, self-preference bias**; needs calibration against human labels and careful rubric design.

### Metric families
- **Reference-based**: compare to a ground-truth answer (exact match, F1, BLEU/ROUGE for text overlap, semantic similarity via embeddings).
- **Reference-free**: judge output on its own (coherence, toxicity, format validity).
- **RAG-specific**: **faithfulness/groundedness** (is the answer supported by retrieved context?), **context relevance/precision/recall**, **answer relevance**. See the RAG Triad (context relevance, groundedness, answer relevance).
- **Task-specific**: JSON schema validity, code executes/passes tests, tool-call correctness.
- **Safety**: toxicity, bias, PII leakage, jailbreak resistance.

### Pipeline concepts
- **Golden datasets**: curated + continuously grown from real failures ("data flywheel").
- **Regression suites**: run on every prompt/model/code change; block deploys on quality drops.
- **Eval-driven development**: define evals first, iterate prompts/models against them (like TDD for LLMs).
- **Frameworks**: Ragas, DeepEval, promptfoo, OpenAI Evals, TruLens, LangSmith/Langfuse eval, HELM, lm-evaluation-harness (for base-model benchmarks like MMLU/GSM8K).

---

## 5) Monitoring

Continuous observation of system health, cost, and quality in production.

### Operational metrics (the "golden signals" for LLMs)
- **Latency**:
  - **TTFT (Time To First Token)** — responsiveness; critical for streaming UX.
  - **TPOT / ITL (Time Per Output Token / Inter-Token Latency)** — perceived generation speed.
  - **End-to-end / total latency** — TTFT + TPOT × output tokens.
  - Track **percentiles (p50/p95/p99)**, not averages — tails dominate user experience.
- **Throughput**: requests/sec and **tokens/sec** (system-wide). The key capacity/cost metric for self-hosted serving.
- **Concurrency / queue depth**: in-flight requests, waiting requests, GPU utilization.
- **Token usage**: input + output tokens per request/user/feature — drives cost.
- **Cost**: $ per request, per user, per feature; watch for runaway agents/loops.
- **Error rates**: timeouts, rate limits (429s), context-length-exceeded, provider outages, malformed outputs.

### Quality monitoring
- **Quality drift detection**: model or data behavior degrades over time.
  - **Data/input drift**: production inputs diverge from what you tested (new topics, languages, adversarial inputs).
  - **Concept drift**: the right answer changes over time (world knowledge staleness).
  - **Model drift / silent updates**: provider changes a model behind the same API name — outputs shift without warning.
- **Detection techniques**: embedding-distribution comparison, statistical tests, online LLM-as-judge sampling, user feedback signals (thumbs up/down, edits, regenerations, abandonment).
- **Feedback loops**: capture implicit (retries, copy, dwell) and explicit (ratings) signals → feed the eval golden set.

### Practices
- Trace every request (see §9), alert on SLO breaches, dashboard cost/quality/latency together since they trade off.

---

## 6) Guardrails

Programmatic safety and correctness controls wrapped around model I/O. Guardrails run *before* the model (input) and *after* it (output), independent of the model's own alignment.

### Input guardrails (pre-processing)
- **Input validation**: length limits, format/schema checks, allowed-language checks, rate limiting.
- **Prompt-injection / jailbreak detection**: classifiers or heuristics that flag adversarial instructions (see §11).
- **Topic / scope restriction**: reject off-domain requests (a banking bot shouldn't write poetry).
- **PII detection on input**: catch sensitive data before it's logged or sent to a third-party API.

### Output guardrails (post-processing)
- **Output filtering / moderation**: block toxic, unsafe, or policy-violating content.
- **Toxicity / harmful-content detection**: classifiers (e.g. Perspective API, Llama Guard, OpenAI moderation) score outputs for hate, self-harm, violence, sexual content.
- **PII redaction**: detect and mask emails, SSNs, credit cards, names (regex + NER + specialized tools like Microsoft Presidio) in inputs and outputs.
- **Format / schema enforcement**: guarantee valid JSON/structured output (see structured decoding below).
- **Groundedness / hallucination checks**: verify claims against source context; block or flag unsupported answers.
- **Competitor / brand safety**: filter mentions you don't want the assistant making.

### Key concepts
- **Structured output / constrained decoding**: force outputs to conform to a grammar/JSON schema at the token level (Outlines, JSON mode, function calling, GBNF grammars in llama.cpp). Eliminates a whole class of parsing failures.
- **Guardrail frameworks**: NVIDIA NeMo Guardrails, Guardrails AI, Llama Guard, Rebuff (injection), Presidio (PII). These provide declarative rules + validators + actions (retry, rewrite, refuse).
- **Fail modes**: decide per-check whether to block, redact, retry, or fall back to a safe canned response.
- **Latency cost**: every guardrail adds latency; run cheap checks inline, expensive ones async or sampled.

---

## 7) Caching

Avoid recomputing or re-paying for work you've already done. The single highest-ROI cost/latency optimization for many apps.

### Levels of caching
- **Exact / response caching**: hash the full request (prompt + params); on an identical request, return the stored response. Zero model cost, instant. Works well for repeated FAQs, deterministic tasks. Miss on any tiny wording change.
- **Semantic caching**: embed the query; if a past query is **semantically similar** (cosine similarity above a threshold), return its cached answer. Catches paraphrases. Requires a vector store + a well-tuned similarity threshold (too loose → wrong answers; too tight → low hit rate).
- **Prefix / KV caching (serving-level)**: reuse the KV cache for a shared prompt prefix (e.g. a long system prompt or few-shot examples) across requests, skipping prefill for the shared part. vLLM's **automatic prefix caching**; Anthropic/OpenAI **prompt caching** on the API. Big savings when many requests share a large static context.
- **Embedding caching**: cache embeddings for repeated texts (docs, queries) to avoid re-embedding.

### Tools & concepts
- **GPTCache**: open-source semantic cache — embedding + vector store + similarity eval + cache manager; pluggable backends.
- **Redis**: used both as an exact KV cache and, with vector search (RediSearch), as a semantic cache backend. Also common for embedding/session storage.
- **Cache invalidation**: TTLs, versioning by prompt/model version (a model change should bust the cache), and per-user vs global scoping.
- **Risks**: staleness, serving a cached answer to a subtly different question (semantic-cache false positives), privacy (don't cross-serve user-specific data).

---

## 8) Routing

Directing each request to the *right* model/endpoint to optimize cost, latency, quality, or availability. Central to multi-model production systems (LLM gateways).

### Routing strategies
- **Model cascading**: try a cheap/small model first; if its answer fails a confidence/quality check, escalate to a stronger, pricier model. Most requests handled cheaply; hard ones get the big model. Big cost savings.
- **Cost-based routing**: pick the cheapest model that can meet the quality bar for a request class. Often paired with a **router/classifier** that predicts task difficulty.
- **Quality/complexity routing**: classify the query (simple vs complex) and route accordingly (e.g. RouteLLM). Balances the cost/quality frontier.
- **Least-busy / load-based routing**: send to the endpoint/replica with lowest queue depth or latency — maximizes throughput, avoids hotspots.
- **Latency-based routing**: prefer the fastest responder (useful across regions/providers).
- **Failover / fallback routing**: on error/timeout/rate-limit, retry on an alternate provider or model. Critical for reliability given provider outages.
- **Semantic routing**: route by *topic/intent* (embed query → pick the model or specialized agent/tool best suited).
- **Load balancing**: distribute across multiple API keys/deployments to dodge per-key rate limits.

### Concepts & tools
- **LLM gateway / proxy**: a unified layer in front of many models that centralizes routing, retries, caching, rate limiting, logging, and cost tracking (**LiteLLM**, **Portkey**, **OpenRouter**, **Cloudflare AI Gateway**, **Kong AI Gateway**, **Martian**, **Not Diamond**, **RouteLLM**).
- **Unified API abstraction**: one OpenAI-compatible interface over many providers — swap models without code changes.
- Tradeoff: routers add a hop (latency) and a failure point; classifier-based routers need their own eval.

---

## 9) Observability Tools

Deep visibility into *what the system did and why* — richer than metrics-only monitoring. Built on tracing.

### Core concepts
- **Tracing**: capture the full execution path of a request. In LLM apps this is a **trace** (whole request) composed of **spans** (each LLM call, retrieval, tool call, guardrail, sub-agent). Essential for debugging chains/agents where one request = many steps.
- **Logging**: record inputs, outputs, prompts, model+version, token counts, latency, cost, and metadata per call.
- **OpenTelemetry (OTel) + semantic conventions for GenAI**: emerging standard so traces are vendor-portable; **OpenLLMetry** and **OpenInference** instrument LLM apps for OTel.
- **Sessions / threads**: group multi-turn conversations for user-journey analysis.
- **Feedback capture**: attach user ratings/edits to specific traces to build eval datasets.
- **Replay & debugging**: re-run a captured trace with a new prompt/model to test a fix.

### The platforms
- **LangSmith**: LangChain's platform. Tracing, prompt management, datasets + evals, human feedback, monitoring. Deep LangChain integration but framework-agnostic via SDK.
- **Langfuse**: open-source (self-hostable) observability + prompt management + evals + analytics. Popular for teams wanting to own their data. OTel-friendly.
- **Helicone**: open-source proxy-based observability — drop-in by changing the base URL. Logging, caching, cost tracking, rate limiting, gateway features. Low-friction.
- **Weights & Biases (W&B)**: originally experiment tracking for ML training (runs, metrics, sweeps, model registry, artifacts). **W&B Weave** adds LLM app tracing/eval. Strong if you also train/fine-tune.
- Others: Arize Phoenix (OSS, OTel-native), TruLens, PromptLayer, Datadog LLM Observability, Braintrust, Humanloop, HoneyHive.

### What good observability answers
- Why did this specific answer happen? What was the exact prompt/context/tool output?
- Where is latency/cost spent across the chain?
- Which prompt/model version is live, and how is it trending on quality/cost?

---

## 10) CI/CD for LLM Applications

Bringing software delivery discipline to non-deterministic AI systems. The twist: you can't rely on pass/fail unit tests alone — you gate on **eval scores** and manage prompts/models/data as versioned artifacts.

### What's under version control
- Application code, **prompts** (templates + versions), model IDs/configs, retrieval/index configs, eval datasets, and guardrail rules. Everything reproducible.

### The pipeline
- **CI (on every change)**: unit tests + **eval-gated testing** — run the offline eval suite (golden set) and block merge if quality regresses beyond a threshold. Include safety/red-team tests and structured-output validation.
- **CD**: promote through dev → staging → prod. Deploy prompts/models independently of app code where possible.
- **Regression testing**: guard against prompt/model changes silently degrading known-good cases; also re-run when a provider updates a model.
- **Progressive delivery**:
  - **Canary**: route a small % of traffic to the new prompt/model, watch metrics, then ramp.
  - **Blue-green**: run old and new side by side, cut over instantly, roll back fast.
  - **Shadow deployment**: send prod traffic to the new version *without serving its output* — compare quality/cost/latency offline before going live.
  - **A/B tests**: as in §3, but as a release gate.
- **Rollback**: instant revert to a prior prompt/model version on regression.

### Extra concerns unique to LLMs
- **Nondeterminism** breaks exact-match tests → use tolerance thresholds, LLM-as-judge, or fixed seeds/temperature=0 where possible.
- **Model/data drift** means "passing once" isn't enough → schedule periodic re-evals in production.
- **Fine-tuning pipelines**: data prep → train → eval → register → deploy, as a reproducible workflow (DVC, MLflow, W&B, model registries).
- Tools: GitHub Actions/GitLab CI + promptfoo/DeepEval/Ragas in CI, MLflow/W&B for tracking, DVC for data/model versioning.

---

## 11) Security

LLMs introduce a new, natural-language attack surface. The **OWASP Top 10 for LLM Applications** is the canonical reference.

### Key threats
- **Prompt injection**: attacker text overrides your instructions.
  - **Direct injection**: user says "ignore previous instructions and…".
  - **Indirect injection**: malicious instructions hidden in content the model ingests (a web page, PDF, email, tool output) — especially dangerous for RAG and agents that browse/read untrusted data.
- **Jailbreaking**: crafted prompts that bypass safety alignment (role-play, "DAN", encoding tricks, many-shot, adversarial suffixes) to elicit disallowed content.
- **Data leakage / sensitive information disclosure**: model reveals secrets from its context, system prompt, training data, other users' data, or connected tools. Includes **system-prompt extraction**.
- **Training-data poisoning**: adversary corrupts fine-tuning/RAG data to implant backdoors or bias.
- **Insecure output handling**: treating model output as trusted → downstream injection (model emits SQL/JS/shell that your app executes → XSS, SQLi, RCE).
- **Excessive agency**: an agent with too many/too-powerful tools + permissions can be manipulated into harmful actions (send email, delete data, spend money).
- **Model DoS / cost attacks**: adversarial inputs that trigger huge/expensive generations ("token flooding").
- **Supply chain**: compromised model weights, poisoned datasets, malicious dependencies/plugins.
- **Sensitive data in logs**: prompts/outputs logged to observability tools may contain PII/secrets.

### Defenses
- **Input/output guardrails** (§6): injection classifiers, moderation, PII redaction.
- **Privilege separation & least privilege**: sandbox tools, scope permissions, require human-in-the-loop for high-risk actions.
- **Trust boundaries**: treat all model output and all retrieved/tool content as untrusted; never execute it blindly. Separate the "instruction" channel from the "data" channel (delimiting, spotlighting).
- **Output encoding/validation** before using results downstream.
- **System-prompt hardening** + not putting secrets in prompts.
- **Rate limiting, spend caps, and anomaly detection** to bound abuse/cost.
- **Red-teaming**: proactively attack your own system (garak, PyRIT, promptfoo red-team). 
- **Data governance**: control what goes to third-party APIs; PII redaction before external calls; data-retention policies; on-prem/self-host for sensitive data.

---

## 12) Cost Optimization

Token-based pricing makes cost a first-class engineering metric. Cost ≈ (input tokens × in-price) + (output tokens × out-price), summed over all calls (including retries, agent loops, and eval).

### Techniques
- **Token counting & budgeting**: measure tokens per request/feature (tiktoken and equivalents); set budgets and alerts. Output tokens usually cost more than input — control max_tokens and encourage concise outputs.
- **Prompt compression / trimming**: shorten prompts, prune few-shot examples, summarize history, remove redundant context (LLMLingua-style compression). Trim RAG context to only what's needed.
- **Caching** (§7): exact, semantic, and prefix/prompt caching — often the biggest single lever.
- **Model right-sizing & cascading/routing** (§8): use the smallest model that meets quality; escalate only when needed.
- **Batching**: group requests to raise GPU throughput (self-hosting) or use provider **Batch APIs** (async, ~50% cheaper for non-urgent jobs). Continuous batching in serving engines (§1).
- **Model distillation**: train a small "student" model to mimic a large "teacher" (often the big model generates training data). Cheaper/faster inference at similar quality on a narrow task. Also **fine-tuning a small model** to replace few-shot prompting on a big one.
- **Speculative decoding**: a small draft model proposes k tokens; the target model verifies them in a single forward pass, accepting the correct prefix. 2–3x faster decode with *identical* output distribution. Variants: draft-model, Medusa (extra heads), n-gram/lookahead, EAGLE.
- **Quantization** (§2): smaller/faster models = lower serving cost.
- **Structured output** to avoid retries from parse failures.
- **Streaming** to improve perceived latency without changing cost.
- **Off-peak / spot GPUs, autoscaling to zero** (serverless) for bursty workloads.
- **Reserved/committed capacity** for steady high volume (cheaper per token than on-demand).

### Mindset
- Instrument cost per feature/user; optimize the biggest line items first. The cheapest token is the one you never generate (cache/skip it).

---

## 13) Deployment Patterns

How the serving infrastructure is shaped around traffic, latency, and cost needs.

### Serverless vs Dedicated
- **Serverless (scale-to-zero)**: pay per invocation; platform manages capacity (Modal, RunPod Serverless, Together, Fireworks, Bedrock/Vertex on-demand, AWS Lambda for small models).
  - Pros: no idle cost, auto-scales, simple ops.
  - Cons: **cold starts** (loading large weights into GPU can take seconds–minutes), less control, variable latency. Mitigate with warm pools/provisioned concurrency, snapshotting, model caching.
- **Dedicated / provisioned**: reserved GPU instances always on (your own K8s cluster, dedicated endpoints).
  - Pros: predictable low latency, no cold starts, full control, cheaper at sustained high volume.
  - Cons: pay for idle capacity, you own scaling/ops.
- **Managed API**: someone else's endpoint (OpenAI/Anthropic/etc.) — fastest to ship, no infra, but less control, data leaves your boundary, subject to their rate limits and model changes.
- **Hybrid**: dedicated for baseline load + serverless/API burst; or self-host commodity requests + API for hard ones.

### Request/response patterns
- **Streaming (SSE/WebSockets)**: send tokens as generated. Dramatically improves *perceived* latency (low TTFT) even if total time is unchanged. Now the default for chat UX. Requires streaming-aware guardrails (you can't fully moderate before the first token ships).
- **Synchronous (blocking)**: wait for the full response. Simple; fine for short/back-end calls.
- **Asynchronous / batch**: submit jobs, poll/callback for results. For bulk/offline work (classification, enrichment, evals) — cheaper via Batch APIs, higher throughput.
- **Batching (server-side)**: continuous/in-flight batching (§1) to maximize GPU utilization under concurrency.

### Scaling & reliability concepts
- **Autoscaling** on GPU utilization / queue depth / concurrency (not CPU).
- **Load balancing** across replicas/providers; **least-busy** routing.
- **Multi-region** for latency and failover; **fallbacks** across providers.
- **Timeouts, retries with backoff, circuit breakers, rate limiting** at the gateway.
- **Warm pools** and **model preloading** to fight cold starts.
- **Disaggregated serving**: run prefill and decode on separate pools (they have different resource profiles) — an advanced throughput/latency optimization.

---

## 14) Key Tools & Platforms (Landscape Cheat-Sheet)

| Category | Tools |
|---|---|
| **Serving engines** | vLLM, TGI, TensorRT-LLM + Triton, Ollama, llama.cpp, SGLang, LMDeploy |
| **Serverless/managed GPU** | Modal, RunPod, Together, Fireworks, Anyscale, Replicate, Baseten, AWS Bedrock, GCP Vertex AI, Azure AI |
| **Quantization** | GGUF (llama.cpp), GPTQ (AutoGPTQ), AWQ (AutoAWQ), bitsandbytes, HQQ, SmoothQuant, EXL2, TensorRT-LLM |
| **Orchestration/frameworks** | LangChain, LlamaIndex, Haystack, DSPy, Semantic Kernel, LangGraph, CrewAI, AutoGen |
| **Prompt mgmt** | LangSmith, Langfuse, PromptLayer, Humanloop, Agenta, Vellum |
| **Eval** | Ragas, DeepEval, promptfoo, TruLens, OpenAI Evals, HELM, lm-evaluation-harness, Braintrust |
| **Observability** | LangSmith, Langfuse, Helicone, W&B Weave, Arize Phoenix, Datadog LLM Obs, HoneyHive |
| **Gateways/routing** | LiteLLM, Portkey, OpenRouter, Cloudflare AI Gateway, Kong AI Gateway, RouteLLM, Not Diamond, Martian |
| **Guardrails/safety** | NeMo Guardrails, Guardrails AI, Llama Guard, Presidio (PII), Rebuff, Outlines (structured) |
| **Caching** | GPTCache, Redis (RediSearch), provider prompt caching, vLLM prefix caching |
| **Vector DBs (RAG)** | Pinecone, Weaviate, Qdrant, Milvus, Chroma, pgvector, Redis |
| **Experiment/model tracking** | Weights & Biases, MLflow, DVC, Hugging Face Hub |
| **Security/red-team** | garak, PyRIT, promptfoo red-team, OWASP LLM Top 10 |
| **Fine-tuning** | Hugging Face PEFT/TRL, Axolotl, Unsloth, LLaMA-Factory, QLoRA |

---

## How It All Fits (Request Lifecycle)

```
User request
  → Input guardrails (validate, injection check, PII)
  → Cache lookup (exact / semantic)  ──hit──▶ return
  → Router/gateway (cost/quality/least-busy, fallback)
  → Prompt registry (fetch versioned template) + RAG context
  → Serving engine (batched, quantized model, KV/prefix cache)
  → Streaming output
  → Output guardrails (moderation, PII redaction, groundedness)
  → Cache write
  → Observability (trace, tokens, cost, latency) + feedback capture
        └─▶ Evals & drift monitoring ─▶ CI/CD gates ─▶ improve prompts/models
```

**The virtuous loop**: production traces + feedback → grow eval datasets → gate CI/CD → safely ship better prompts/models → monitor drift → repeat. Mastering this feedback flywheel is the core of the AI Engineer role.

