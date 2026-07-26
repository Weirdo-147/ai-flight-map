# AI Engineer Study Checklist

Tick items as you complete them. Link each to a note in `learning-log/` or a project in `projects/`.

## Month 1 — LLM Fundamentals
- [ ] Transformer: self-attention intuition (why Q,K,V)
- [ ] Multi-head attention — what each head learns
- [ ] Cross-attention vs self-attention
- [ ] Causal (decoder-only) vs bidirectional (encoder-only)
- [ ] Positional encoding: sinusoidal vs learned
- [ ] RoPE (Rotary Position Embedding) — what problem it solves
- [ ] ALiBi — attention with linear bias
- [ ] Tokenization: BPE vs WordPiece vs SentencePiece vs Unigram
- [ ] Byte-level tokenization (why UTF-8 safe)
- [ ] Model families: GPT (decoder-only), BERT (encoder-only), T5 (enc-dec)
- [ ] LLaMA / Mistral / Gemma / Qwen architecture differences
- [ ] GQA (Grouped Query Attention) — KV cache savings
- [ ] Sliding Window Attention (Mistral)
- [ ] MoE (Mixture of Experts) — active vs total params
- [ ] Flash Attention — why it's faster
- [ ] KV-cache — what it stores, why it grows
- [ ] Pre-training vs fine-tuning vs in-context learning
- [ ] Scaling laws: Kaplan vs Chinchilla (20 tokens/param)
- [ ] Context extension: RoPE interpolation → NTK → YaRN
- [ ] Decoding: greedy / beam / temp / top-k / top-p / contrastive
- [ ] Hallucination: types + causes + RAG-centric mitigation
- [ ] Read: The Illustrated Transformer (jalammar.github.io)
- [ ] Watch: Karpathy tokenization + attention episodes
- [ ] Project: embed Journally notes, semantic search, no framework

## Month 1-2 — RAG Systems
- [ ] Naive RAG pipeline (chunk → embed → retrieve → generate)
- [ ] Advanced RAG (pre/retrieval/post improvements)
- [ ] Modular RAG (composable modules, routers)
- [ ] Agentic RAG (agent decides retrieval)
- [ ] Self-RAG / CRAG (self-correction, critique)
- [ ] GraphRAG (knowledge graph traversal)
- [ ] Multimodal RAG (text + images)
- [ ] Speculative / Iterative RAG
- [ ] Chunking: fixed-size — pros/cons
- [ ] Chunking: recursive — pros/cons
- [ ] Chunking: semantic — pros/cons
- [ ] Chunking: hierarchical / parent-child
- [ ] Chunking: proposition-based
- [ ] Vector DB: FAISS (library)
- [ ] Vector DB: ChromaDB (embedded)
- [ ] Vector DB: Pinecone (managed)
- [ ] Vector DB: Weaviate / Qdrant / Milvus
- [ ] Vector DB: pgvector (Postgres)
- [ ] Vector DB: LanceDB
- [ ] Embeddings: OpenAI / Cohere / Voyage / Jina
- [ ] Embeddings: BGE / E5 / GTE / Instructor (open)
- [ ] Sparse retrieval: BM25
- [ ] Dense retrieval: cosine similarity
- [ ] Hybrid retrieval: BM25 + dense + RRF
- [ ] Multi-vector: ColBERT (late interaction)
- [ ] Reranking: cross-encoders
- [ ] Reranking: Cohere Rerank / rankGPT
- [ ] Query transformation: HyDE
- [ ] Query transformation: multi-query
- [ ] Query transformation: step-back prompting
- [ ] Query transformation: query decomposition
- [ ] Indexing: multi-representation / RAPTOR
- [ ] Evaluation: RAGAS (faithfulness, context precision)
- [ ] Evaluation: TruLens / ARES / DeepEval
- [ ] Failure mode: lost-in-the-middle
- [ ] Failure mode: retrieval misses / wrong chunk
- [ ] Failure mode: hallucination from weak context
- [ ] Read: RAG 101 for AI Engineers (paulserban.eu)
- [ ] Read: Production RAG architecture (ragnight.com)
- [ ] Cert: Start HuggingFace NLP Course
- [ ] Project #1: Production RAG on your docs (hybrid + rerank + citations + RAGAS eval)

## Month 3 — Agents & Tool Use
- [ ] ReAct (reason + act loop)
- [ ] Plan-and-Execute
- [ ] Tree of Thoughts
- [ ] Reflexion (self-critique)
- [ ] AutoGPT-style autonomous loops
- [ ] Planning: task decomposition
- [ ] Planning: replanning on failure
- [ ] Memory: short-term (history)
- [ ] Memory: long-term (vector store)
- [ ] Memory: working / scratchpad
- [ ] Memory: episodic
- [ ] Function calling / tool schemas
- [ ] Tool error handling + composition
- [ ] MCP (Model Context Protocol)
- [ ] Multi-agent: debate / collaboration / hierarchical / voting
- [ ] Frameworks: LangGraph vs CrewAI vs AutoGen vs Semantic Kernel
- [ ] Agent evaluation: tool selection accuracy
- [ ] Agent evaluation: plan quality / task completion
- [ ] Reliability: retries / fallbacks / guardrails / HITL
- [ ] Safety: prompt injection (direct + indirect)
- [ ] Safety: tool misuse / sandboxing
- [ ] Read: Memory Architecture for AI Agents (ememisaac.com)
- [ ] Project #2: Agent calling RAG + calculator + server-status tool, eval harness 20+ cases

## Month 3-4 — Fine-tuning
- [ ] Full fine-tuning vs PEFT (when to use which)
- [ ] LoRA (low-rank adaptation, mergeable)
- [ ] QLoRA (4-bit NF4 training)
- [ ] AdaLoRA / DoRA / IA³
- [ ] SFT (supervised fine-tuning)
- [ ] Instruction tuning
- [ ] RLHF (reward model + PPO) — know it exists
- [ ] DPO (direct preference optimization) — use this
- [ ] KTO / ORPO (simpler alignment)
- [ ] Constitutional AI / RLAIF
- [ ] Data: dataset creation + formatting
- [ ] Data: synthetic generation (Self-Instruct / Evol-Instruct)
- [ ] Data: quality filtering + dedup (MinHash/LSH)
- [ ] Data: decontamination (eval not in train)
- [ ] Quantization: GGUF vs GPTQ vs AWQ vs bitsandbytes
- [ ] Model merging: SLERP / TIES / DARE
- [ ] Infra: Unsloth (start here)
- [ ] Infra: Axolotl / HF TRL / torchtune
- [ ] Benchmarks: MMLU / HumanEval / MT-Bench / AlpacaEval
- [ ] Domain adaptation vs general capability
- [ ] Continual pre-training
- [ ] Catastrophic forgetting + mitigation
- [ ] Cost: 16 bytes/param rule, build-vs-buy
- [ ] Project #3: Fine-tune small model (Unsloth/Colab), serve via FastAPI, before/after eval

## Month 4-5 — MLOps / LLMOps
- [ ] Serving: vLLM (PagedAttention, continuous batching)
- [ ] Serving: TGI / Triton / Ollama / llama.cpp
- [ ] Quantization for deploy: AWQ/GPTQ 4-bit
- [ ] Prompt management: versioning + registries + A/B
- [ ] Eval pipelines: offline / online / human / LLM-as-judge
- [ ] Monitoring: TTFT / TPOT / throughput / token cost
- [ ] Drift detection (quality + data)
- [ ] Guardrails: input validation / output filter / PII redaction
- [ ] Caching: exact / semantic (GPTCache/Redis) / prefix-KV
- [ ] Routing: cascade / cost-based / failover
- [ ] Observability: LangSmith / LangFuse / Helicone / W&B
- [ ] CI/CD for LLM apps (eval gate before deploy)
- [ ] Security: prompt injection / jailbreak / data leakage
- [ ] Cost opt: batching / distillation / speculative decoding
- [ ] Deploy patterns: serverless vs dedicated / streaming
- [ ] Project: Docker Compose all services + Prometheus + Grafana + GitHub Actions CI/CD

## Month 5-6 — Polish & Apply
- [ ] Pick ONE depth specialization from job postings
- [ ] Write blog post #1 (RAG from scratch)
- [ ] Write blog post #2 (fine-tuning on your data)
- [ ] Write blog post #3 (agent eval harness)
- [ ] GitHub READMEs: architecture diagrams + live demos
- [ ] Cert: Finish HuggingFace NLP Course
- [ ] Cert: AWS AI Practitioner (optional)
- [ ] Apply to 5-10 roles/week (Razorpay/Freshworks/Postman/Zoho/remote)
- [ ] System design practice: "RAG for 1M docs"
- [ ] Mock interviews (record yourself answering)
- [ ] Final cert if budget: Databricks GenAI Engineer

## Books (tick as read)
- [ ] AI Engineering — Chip Huyen
- [ ] LLM Engineer's Handbook — Iusztin & Labonne
- [ ] The RAG Book (free, modules 1-8)
- [ ] Building LLMs for Production — Towards AI
- [ ] LLM Engineering In Action (free online)
- [ ] The Developer's Guide to AI — No Starch
