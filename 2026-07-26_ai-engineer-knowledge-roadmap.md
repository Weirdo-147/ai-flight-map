# AI Engineer Knowledge Roadmap — 6 Months to Job-Ready

> **For Hermes:** Reference roadmap. Knowledge maps are separate files. Pair with hands-on projects (see plan v2 if needed).

**Goal:** Build the conceptual foundation + portfolio to switch from full-stack/tech-support to AI Engineer in 6 months.

**Architecture:** 5 deep-dive knowledge maps (RAG, Agents, Fine-tuning, LLM Fundamentals, MLOps) + curated books/articles/certs + a phased 6-month plan that interleaves reading with building.

---

## The 5 Knowledge Maps (read in this order)

| # | Topic | File | Size | Read when |
|---|---|---|---|---|
| 1 | LLM Fundamentals & Architectures | `~/llm-fundamentals-knowledge-map.md` | 36K | Month 1, Week 1-2 |
| 2 | RAG Systems | `~/rag-systems-knowledge-map.md` | 63K | Month 1, Week 3 → Month 2 |
| 3 | AI Agents & Tool Use | `~/agents-knowledge-map.md` | 31K | Month 3 |
| 4 | Fine-tuning & Model Customization | `~/finetuning-knowledge-map.md` | 11K | Month 3-4 |
| 5 | MLOps / LLMOps & Production AI | `~/mlops-knowledge-map.md` | 32K | Month 4-5 |

Each map is concepts-only — no code. They tell you WHAT exists and WHY. The projects tell you HOW.

---

## Books (ranked by value for an AI Engineer switcher)

### Tier 1 — Must read (buy or find PDF)

1. **AI Engineering** — Chip Huyen (O'Reilly, 2025)
   The single best book for this exact transition. Covers the full lifecycle: should-you-build-it, evaluation, RAG, agents, fine-tuning, cost/latency/security. Fundamentals over tools. Read cover to cover.
   - Free resources: github.com/chiphuyen/aie-book (supporting materials, paper links)

2. **LLM Engineer's Handbook** — Paul Iusztin & Maxime Labonne (2024)
   Builds an "LLM Twin" end-to-end: RAG, fine-tuning, quantization, deployment, LLMOps. Practical, opinionated, production-focused. The companion repo is a portfolio template.

3. **The RAG Book** — (free, 646 pages, 17 modules)
   theragbook.com — completely free. Ten-day path from "what is RAG" to multi-agent systems with guardrails. Engineer track has runnable code; you only need the concepts. Read Modules 1-8 for the knowledge, skip code if you prefer.

### Tier 2 — Strong supplements

4. **Building LLMs for Production** — Towards AI (2024)
   End-to-end: prompting → RAG → fine-tuning → deployment. Colab notebooks included.

5. **LLM Engineering In Action** — mshojaei77.github.io/book (free online)
   Mirrors real 2026 job postings: RAG, agents, fine-tuning, LLMOps, evaluation, security, cloud. Project-based.

6. **The Developer's Guide to AI** — No Starch Press (2026)
   From prompts to agents, sequenced build. Good if you want the "senior dev moving to AI" framing.

### Tier 3 — Deep reference (dip as needed)

7. **Transformers and Large Language Models: A Hands-On Guide to RAG and Agentic AI** — Springer (2026)
   Good for the architecture deep-dive (RoPE, MoE, knowledge distillation) if you want more theory.

8. **Building AI Agents with LLMs, RAG, and Knowledge Graphs** — Packt (2025)
   If you go deep on GraphRAG or knowledge-graph agents.

---

## Articles / Blogs (read alongside the maps)

### RAG
- **RAG 101 for AI Engineers** — paulserban.eu/blog (naive → production pipeline, failure modes)
- **Production RAG architecture: from chunking to reranking** — ragnight.com (2026 technical choices, pgvector/HNSW, RAGAS)
- **The 'brain' of RAG: embeddings & vector databases** — learnwithparam.com
- **RAG LLM Systems: A Production Architecture Guide** — idealogic.io
- **Agentic RAG: Let the Agent Search** — towardsdatascience.com

### Agents
- **Memory Architecture for AI Agents** — ememisaac.com (short/long/episodic memory)
- **Building a RAG Agent from scratch** — ememisaac.com
- **Building Agentic RAG Pipelines with Deep Thinking** — ai.plainenglish.io (multi-agent, MCP, context engineering)

### Fundamentals
- **The Illustrated Transformer** — jalammar.github.io (best visual explainer of attention)
- **Karpathy: Zero to Hero** — YouTube (building GPT from scratch; watch the tokenization + attention episodes)

### Evaluation (critical, most-skipped skill)
- **RAGAS documentation** — docs.ragas.io
- **DeepEval** — github.com/confident-ai/deepeval
- **LLM-as-Judge** papers — search "Judging LLM-as-a-Judge" (LMSYS)

### Roadmaps
- **AI Engineer Roadmap 2026** — dataskew.io/roadmaps/ai-engineering (13 steps, mirrors Chip Huyen's framing)
- **How to Become an AI Engineer in India in 2026** — clarup.com (salary ranges, company list, certs that signal)

---

## Certifications (honest take)

For an AI Engineer switcher in India, certs are SECONDARY to a shipped portfolio. But two free ones add real signal:

| Cert | Cost | Value | When |
|---|---|---|---|
| **HuggingFace NLP Course** | Free | Directly relevant, hands-on, verifiable | Month 2-3 |
| **DeepLearning.AI: GenAI with LLMs** | Free | Covers RAG, fine-tuning, deployment | Month 1-2 |
| **DeepLearning.AI: LLM Fine-tuning / Prompt Eng / Evals (short courses)** | Free | Pick 3-4 relevant ones | Spread across months |
| **Databricks Generative AI Engineer Associate** | ~$200 | RAG + vector DBs + agents; valued by enterprises | Month 5 if budget allows |
| **AWS Certified AI Practitioner** | ~$75 | Entry-level, shows cloud AI literacy | Month 5 |
| **Google Cloud Professional ML Engineer** | ~$200 | Broader, more MLOps | Skip unless targeting GCP shops |

**Skip:** Microsoft Azure AI Engineer (AI-102 is retired as of Dec 2025). IIT/BITS paid programs (₹96K-1.65L) — only if your employer pays; your portfolio + free certs are enough.

**India-specific signal:** A shipped RAG app on GitHub + 1-2 HuggingFace fine-tunes + DeepLearning.AI certs = accepted path at Razorpay, Freshworks, Postman, AI-native startups (per clarup.com 2026 analysis).

---

## 6-Month Phased Plan

### Month 1 — Foundations (read + light build)
- **Weeks 1-2:** Read LLM Fundamentals map. Book: AI Engineering ch. 1-4. Article: Illustrated Transformer. Watch Karpathy tokenization + attention episodes.
- **Weeks 3-4:** Read RAG map sections 1-4 (types, chunking, vector DBs, embeddings). Book: The RAG Book modules 1-4. Start a private notes repo summarizing each concept in your own words.
- **Build:** A script that embeds your Journally notes and does semantic search (no framework). Goal: understand embeddings viscerally.

### Month 2 — RAG Deep Dive (read + project 1)
- **Read:** RAG map sections 5-11 (retrieval, reranking, query transformation, evaluation, failure modes, SOTA).
- **Book:** LLM Engineer's Handbook RAG chapters.
- **Cert:** Start HuggingFace NLP Course + DeepLearning.AI GenAI with LLMs.
- **Build (Portfolio #1):** Production-grade RAG over your own documents. Hybrid search + reranker + citations + eval set with RAGAS. Deploy to rag.dheerguy.fyi.

### Month 3 — Agents + Fine-tuning (read + project 2)
- **Read:** Agents map + Fine-tuning map.
- **Book:** AI Engineering agents + fine-tuning chapters.
- **Build (Portfolio #2):** An agent that calls your RAG app + a calculator + your server status tool. Eval harness with 20+ test cases.
- **Build (Portfolio #3, lighter):** Fine-tune a small model (Unsloth, Colab) on a task from your domain. Serve it via FastAPI. Before/after eval.

### Month 4 — MLOps (read + productionize)
- **Read:** MLOps map.
- **Build:** Docker Compose your entire stack (RAG + agent + fine-tuned API + Prometheus + Grafana). CI/CD via GitHub Actions: evals must pass before deploy. Add semantic caching + cost tracking.
- **Cert:** Finish HF course. Optionally AWS AI Practitioner.

### Month 5 — Specialization + Polish
- Pick ONE depth area from job postings you see (RAG-at-scale, agents, or fine-tuning). Go deeper.
- Write 3 blog posts (one per project). Cross-post to LinkedIn.
- Tighten GitHub: READMEs with architecture diagrams, live demos, "what I learned."
- Apply to 5-10 roles/week. Target: Razorpay, Freshworks, Postman, Zoho, AI-native startups, remote US contracts.

### Month 6 — Interview Prep
- Practice system design: "Design RAG for 1M docs", "Design an agent for X"
- Record yourself answering: "How do you reduce hallucinations?", "How do you evaluate an agent?"
- Mock interviews with peers / Pramp.
- Final cert if budget allows (Databricks or GCP).
- Keep applying. First offers usually land Month 5-6.

---

## Weekly Rhythm (10 hrs/week on top of Cognizant)

| Day | Block | Activity |
|---|---|---|
| Mon | 45 min | Read one concept from a map |
| Tue | 1 hr | Code the current project |
| Wed | 1 hr | Debug / test / improve |
| Thu | 1.5 hr | Build next piece |
| Fri | 1.5 hr | Continue building |
| Sat | 3 hrs | Deep work — finish week's task, commit, deploy |
| Sun | 30 min | Plan next week, update learning log |

---

## What NOT to do

1. Don't start with math/PyTorch from scratch — you're an AI Engineer, not an ML researcher.
2. Don't buy a ₹1L+ course — free books + maps + projects are enough.
3. Don't build generic tutorial projects (IMDB sentiment). Use YOUR data.
4. Don't wait to apply — start Month 4.
5. Don't skip evaluation — it's the #1 underrated skill and the most-asked interview topic.

---

## Open Question for You

Chennai-based companies only, or open to remote/Bangalore/Hyderabad? Changes which projects to emphasize (enterprise RAG vs startup agents) and which companies to target Month 5.
