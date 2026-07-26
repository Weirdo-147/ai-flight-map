# AI Agents & Tool Use — Comprehensive Knowledge Map

> A conceptual reference for a full-stack developer transitioning into AI Engineering.
> Focus: concepts, mental models, trade-offs. No code.

---

## 0. What Is an "Agent"?

An **LLM agent** is a system where a language model drives a control loop: it observes state, decides on an action (often calling a tool), receives feedback, and repeats until a goal is met. The distinction from a plain LLM call:

- **Plain LLM call** — one input → one output. No iteration, no environment.
- **Agent** — a loop of reasoning + acting, with the model choosing *what to do next* based on intermediate results.

Core anatomy of any agent:
1. **Model (the brain)** — reasons, plans, decides.
2. **Tools (the hands)** — functions/APIs that let it affect the world or retrieve info.
3. **Memory** — carries context across steps and sessions.
4. **Control loop / orchestrator** — governs the observe→think→act cycle, stopping criteria, and error handling.
5. **Prompt/policy** — the instructions, role, and constraints shaping behavior.

**Agency is a spectrum**, not binary: from a single tool-augmented call → fixed workflows (chains) → dynamic routing → fully autonomous multi-step planners. More autonomy = more capability but less predictability. A key engineering principle: *use the least autonomy that solves the problem.*

---

## 1. Agent Architectures

Architectures define *how* the model reasons and interleaves thinking with acting. They differ mainly along two axes: **linear vs. branching** reasoning, and **act-as-you-think vs. plan-then-execute**.

### 1.1 ReAct (Reason + Act)
- **Idea:** Interleave *reasoning traces* ("Thought") with *actions* ("Act") and *observations* ("Obs") in a tight loop: Thought → Action → Observation → Thought → …
- **Why it works:** Reasoning helps the model decide the next tool call; observations ground reasoning in real results, reducing hallucination.
- **Strengths:** Simple, transparent (you see the chain of thought), strong default for tool-using tasks.
- **Weaknesses:** Greedy/local — no lookahead; can loop, thrash, or get stuck; long traces blow up context; one bad step derails the rest.
- **Use when:** General-purpose tool use, interactive QA, moderate-complexity tasks.

### 1.2 Plan-and-Execute (Plan-and-Solve)
- **Idea:** Separate a **planner** (creates a full multi-step plan up front) from an **executor** (carries out each step, often with cheaper models/tools). Sometimes a **re-planner** revises after each step.
- **Why it works:** Global structure before local action; fewer LLM calls on the expensive reasoning model; clearer accountability per step.
- **Strengths:** Better for long-horizon tasks; parallelizable steps; cheaper execution; easier to inspect the plan.
- **Weaknesses:** Rigid if the world changes mid-plan (needs replanning); planner errors cascade; upfront plans can be over/under-specified.
- **Use when:** Multi-step workflows where the shape of the task is knowable in advance.

### 1.3 Tree of Thoughts (ToT)
- **Idea:** Generalize chain-of-thought into a **search tree** of partial solutions ("thoughts"). The agent generates multiple candidate next-steps, **evaluates** them (self-scoring or heuristic), and explores promising branches via BFS/DFS, with **backtracking**.
- **Why it works:** Deliberate exploration + lookahead beats greedy single-path reasoning on problems needing search (puzzles, planning, math).
- **Strengths:** Much higher success on hard search/planning problems; can recover from dead ends.
- **Weaknesses:** Expensive (many model calls); needs a good state evaluator; complex to orchestrate.
- **Related:** *Graph of Thoughts* (thoughts as arbitrary graph, allowing merging), *Least-to-Most* prompting (decompose then solve easiest-first).

### 1.4 Reflexion (Self-Reflection)
- **Idea:** After an attempt, the agent **verbally reflects** on what went wrong, stores that reflection in memory, and **retries** with the lesson incorporated. Learning happens in language, not weights.
- **Why it works:** Turns failure signal into actionable textual feedback across trials — cheap "reinforcement learning in natural language."
- **Strengths:** Improves over multiple attempts without fine-tuning; strong on tasks with verifiable outcomes (tests pass/fail).
- **Weaknesses:** Needs a feedback/reward signal; reflections can be wrong; extra cost per trial.
- **Related:** *Self-Refine* (iterative critique-and-improve of a single output), *CRITIC* (tool-verified self-correction).

### 1.5 AutoGPT-style Autonomous Agents
- **Idea:** Give a high-level goal and let the agent **autonomously** loop: self-generate tasks, prioritize a task queue, act, store results in memory, and repeat until goal (or budget) is exhausted. Includes descendants like BabyAGI.
- **Strengths:** Minimal human input; ambitious open-ended tasks; demonstrated the "autonomous loop" pattern.
- **Weaknesses:** Notoriously unreliable — goal drift, infinite loops, high cost, brittle memory, poor stopping criteria. More proof-of-concept than production pattern.
- **Lesson for engineers:** Unbounded autonomy is fragile; production systems favor scoped loops with guardrails, budgets, and checkpoints.

### 1.6 Other notable patterns
- **Router / Dispatcher agents:** Classify intent → route to a specialized sub-agent or tool. Cheap, predictable.
- **LLM Compiler:** Plan a DAG of tool calls and execute independent ones in parallel for latency.
- **ReWOO (Reasoning WithOut Observation):** Decouple reasoning from tool execution to cut token cost — plan all tool calls, execute, then synthesize.
- **Language Agent Tree Search (LATS):** Unifies ToT search + ReAct acting + Reflexion + value-based selection (MCTS-flavored).

---

## 2. Planning Strategies

Planning is how an agent turns an ambiguous goal into an ordered set of executable steps.

### 2.1 Task Decomposition
- Break a large goal into smaller, tractable subtasks. Two modes:
  - **Decomposition-first:** produce the whole subtask list up front (Plan-and-Execute, Least-to-Most).
  - **Interleaved:** decompose one step at a time as you learn (ReAct).
- **Techniques:** Chain-of-Thought (linear), Least-to-Most (easy→hard ordering), HuggingGPT-style (LLM plans which specialist models/tools handle each subtask).
- **Trade-off:** Upfront decomposition gives structure but assumes predictability; interleaved adapts but risks short-sightedness.

### 2.2 Subgoal Planning & Hierarchy
- Organize work into **hierarchies of goals → subgoals → primitive actions**. Higher levels stay abstract; lower levels get concrete.
- Enables **abstraction** (reason about "book a trip" without detailing every API call) and **reuse** (a subgoal solver becomes a reusable skill).
- Related: hierarchical task networks (HTN) concepts borrowed from classical planning; **skill libraries** (e.g., Voyager) where learned subgoal solutions are stored and recalled.

### 2.3 Replanning on Failure
- Plans meet reality: a tool errors, an assumption breaks, results contradict the plan. Robust agents **detect deviation** and **revise**.
- **Triggers:** tool error, low-confidence result, validation failure, goal not progressing, observation conflicts with expectation.
- **Strategies:** local retry with modified params → re-plan the remaining steps → full re-plan → escalate to human.
- **Key patterns:** the *re-planner* loop in Plan-and-Execute; Reflexion's reflect-and-retry; guarded loops with max-iteration and budget caps.
- **Pitfall:** without a progress/termination check, replanning becomes an infinite loop.

### 2.4 Planning quality considerations
- **Grounding:** plans should reference real, available tools and data, not imagined ones.
- **Feasibility & ordering:** respect dependencies; identify parallelizable steps.
- **Cost-awareness:** balance thoroughness vs. token/latency/$ budget.
- **Observability:** an explicit plan is inspectable, testable, and debuggable — a strong reason to prefer explicit planning in production.

---

## 3. Memory Types

Memory is what lets an agent maintain coherence within a task and improve across tasks. LLMs are stateless per call, so memory is engineered externally and re-injected into context.

### 3.1 Short-Term Memory (Conversation / Context Window)
- The **running dialogue and recent steps** held in the model's context window.
- **Bounded by context length** → needs management: truncation, sliding windows, or summarization ("conversation summary memory").
- **Concerns:** cost grows with length; "lost in the middle" (models attend poorly to mid-context info); relevance decay.

### 3.2 Long-Term Memory (Vector Store / Retrieval)
- Persistent knowledge across sessions, stored externally and retrieved on demand — the backbone of **RAG (Retrieval-Augmented Generation)**.
- **Mechanism:** embed text → store vectors → similarity search on a query → inject top-k results into context.
- **Components:** embedding model, vector DB (FAISS, Pinecone, Weaviate, pgvector, Chroma, Qdrant), chunking strategy, retrieval + optional re-ranking.
- **Concerns:** chunking quality, retrieval precision/recall, staleness, and the gap between semantic similarity and true relevance.

### 3.3 Working Memory (Scratchpad)
- A **transient workspace** for the current task: intermediate results, the evolving plan, tool outputs, the running "thought" trace.
- In ReAct this is the accumulating Thought/Action/Observation log; conceptually the agent's "RAM."
- Can be externalized (a scratchpad file / structured state object) to survive beyond one context window and reduce token bloat.

### 3.4 Episodic Memory
- Records of **specific past experiences/interactions** ("what happened when I tried X") — enabling recall of prior episodes to inform present decisions.
- Powers Reflexion-style learning (store reflections) and personalization (remember a user's past requests/preferences).
- Distinct from **semantic memory** (general facts/knowledge) and **procedural memory** (learned skills/how-to, e.g., a skill library).

### 3.5 Memory management & retrieval
- **Consolidation:** summarize/compress old detail into durable gist.
- **Forgetting/eviction:** prune irrelevant or stale items (recency + relevance + importance scoring, as in Generative Agents).
- **Retrieval blending:** combine semantic similarity, recency, and importance to pick what to surface.
- **Write policy:** decide *what* is worth storing (not everything) to avoid memory pollution.

---

## 4. Tool Use

Tools extend the model beyond text generation into action and grounded retrieval. Good tool use is the single biggest lever for practical agent capability.

### 4.1 Function Calling
- The mechanism by which a model requests a tool: given a set of tool schemas, it emits a **structured call** (tool name + arguments) instead of prose; the runtime executes it and returns the result.
- **Flow:** model sees available tools → decides to call one → emits structured args → app executes → result fed back → model continues.
- **Parallel function calling:** models can request multiple independent tool calls at once for latency.
- **Model-native vs. prompt-based:** modern models are fine-tuned for function calling; older/open approaches parse tool intents from free-form output (more brittle).

### 4.2 Tool Description Formats
- Tools are exposed via **schemas**: name, natural-language description, typed parameters (often JSON Schema), and expected output.
- **Quality of descriptions dominates tool-selection accuracy** — the description is a prompt. Be explicit about *when* to use, *when not to*, argument meaning, and constraints.
- **Standards & conventions:** OpenAI/JSON-Schema function specs; **Model Context Protocol (MCP)** — an open standard for connecting agents to tools/data sources via a uniform interface; OpenAPI specs as tool sources.
- **Design tips:** few, well-named, orthogonal tools beat many overlapping ones; keep argument surfaces small; return concise, structured results.

### 4.3 Error Handling
- Tools fail: bad args, timeouts, rate limits, empty results, malformed output, downstream 5xx.
- **Patterns:** return errors *as observations* so the model can react/correct; validate arguments before executing; wrap with retries + backoff for transient faults; provide clear error messages the model can reason about; set timeouts and budgets.
- **Self-correction:** feeding the error text back often lets the agent fix its own call (CRITIC-style). But cap attempts to avoid loops.

### 4.4 Tool Composition
- **Chaining:** output of one tool feeds the next (pipeline).
- **Nesting / higher-order tools:** a tool that itself orchestrates sub-tools or a sub-agent ("agent as tool").
- **Parallel & DAG execution:** independent tools run concurrently (LLM Compiler pattern).
- **Toolkits & retrieval-of-tools:** when there are many tools, retrieve the relevant subset per step (tool RAG) to keep the schema list small and selection accurate.
- **Trade-off:** composition adds power but compounds failure probability — each hop is a chance to break.

---

## 5. Multi-Agent Systems

Instead of one agent doing everything, decompose across **specialized agents** that coordinate. Rationale: specialization, separation of concerns, parallelism, and diverse perspectives — at the cost of coordination overhead and complexity.

### 5.1 Debate
- Multiple agents argue opposing/independent positions across rounds; a judge (or consensus) selects the best answer.
- **Benefit:** surfaces errors, reduces hallucination, improves reasoning on hard questions ("Society of Minds" / multi-agent debate).
- **Cost:** many model calls; can converge on confident-but-wrong consensus.

### 5.2 Collaboration
- Agents with complementary roles (e.g., researcher + writer + critic) work toward a shared goal, passing artifacts between them.
- Frameworks like CrewAI and AutoGen center this "team of role-playing coworkers" model.

### 5.3 Hierarchical (Orchestrator–Worker / Supervisor)
- A **manager/orchestrator** agent decomposes the task and delegates to **worker** sub-agents, then integrates results. Can nest into trees.
- **Benefit:** clean control flow, scalable delegation, matches org-chart intuition. Common in production (e.g., a supervisor routing to specialists).

### 5.4 Swarm
- Many simple, often homogeneous agents with local rules and light/decentralized coordination; global behavior emerges. Handoff-style routing (OpenAI Swarm) passes control peer-to-peer.
- **Benefit:** flexible, resilient; **Cost:** emergent behavior is hard to predict/debug.

### 5.5 Voting / Ensembling
- Run multiple agents (or the same agent multiple times) and aggregate: majority vote, self-consistency (sample many reasoning paths, take the modal answer), or best-of-N with a scorer.
- **Benefit:** cheap reliability boost via redundancy; **Cost:** linear compute increase.

### 5.6 Cross-cutting concerns
- **Communication:** shared scratchpad/blackboard vs. message passing; structured vs. natural-language protocols.
- **Coordination:** who decides, who terminates, how conflicts resolve.
- **Failure modes:** error propagation between agents, chit-chat loops, cost explosion, diffusion of responsibility. Multi-agent is not automatically better — use it when a single agent genuinely can't.

---

## 6. Agent Frameworks — Comparison

No framework is strictly "best"; they differ in abstraction level, control vs. convenience, and mental model. Understanding the trade-offs matters more than any one API.

### 6.1 LangChain Agents (and LangGraph)
- **Model:** Large ecosystem of chains, tools, memory, and integrations. Classic agents (ReAct-style) plus **LangGraph** — a lower-level, graph/state-machine framework for building controllable, cyclic agent workflows.
- **Strengths:** Huge integration surface; LangGraph gives explicit control, persistence, human-in-the-loop, and streaming; strong for custom production graphs.
- **Weaknesses:** Historically heavy abstractions and churn; classic agents can feel opaque; learning curve. LangGraph is the modern recommendation for serious builds.

### 6.2 CrewAI
- **Model:** Role-based **crews** of agents with goals, backstories, and tasks; supports sequential and hierarchical processes.
- **Strengths:** Intuitive "team of coworkers" mental model; fast to prototype collaborative multi-agent flows; opinionated and approachable.
- **Weaknesses:** Higher-level abstraction means less fine-grained control; can be a black box when debugging complex coordination.

### 6.3 AutoGen (Microsoft)
- **Model:** **Conversable agents** that solve tasks via multi-agent conversations; strong support for group chats, human-in-the-loop, and code-executing agents.
- **Strengths:** Powerful for research/experimentation with agent conversations; flexible orchestration; good code-execution story. (AG2 / newer AutoGen versions evolve the API.)
- **Weaknesses:** Conversation-centric abstraction can be complex; production hardening required; API evolution.

### 6.4 Semantic Kernel (Microsoft)
- **Model:** Enterprise SDK (C#/.NET-first, also Python) built around **plugins/skills**, planners, and memory; designed to embed AI into existing apps.
- **Strengths:** Enterprise-grade, strong .NET support, good governance/integration posture, planner abstractions.
- **Weaknesses:** More enterprise/verbose; smaller community than LangChain in the Python world.

### 6.5 LlamaIndex Agents
- **Model:** Data-framework-first; agents built atop best-in-class **RAG/data connectors and query engines**; tools often wrap indices/query engines.
- **Strengths:** Best when the core problem is retrieval over your data; excellent ingestion, indexing, and query abstractions; agentic RAG.
- **Weaknesses:** Agent orchestration is less central than its data tooling; for complex non-RAG orchestration you may combine it with another framework.

### 6.6 OpenAI Assistants API (and Agents SDK / Swarm)
- **Model:** Managed, hosted agents with built-in threads (memory), tools (code interpreter, file search/retrieval, function calling). The lightweight **Agents SDK** (evolving from Swarm) offers handoffs and guardrails as code.
- **Strengths:** Low-ops, fast to ship, managed state and tools; tight integration with OpenAI models.
- **Weaknesses:** Vendor lock-in; less control over internals; managed = less customizable orchestration.

### 6.7 Choosing a framework — heuristics
- **RAG-centric app →** LlamaIndex.
- **Custom, controllable production graph →** LangGraph.
- **Fast collaborative multi-agent prototype →** CrewAI.
- **Research on agent conversations / code exec →** AutoGen.
- **.NET / enterprise integration →** Semantic Kernel.
- **Ship fast, managed, OpenAI-native →** Assistants / Agents SDK.
- **Meta-point:** frameworks trade **control for convenience**. Many teams start with a framework and drop to a thinner layer (or plain function calling + a state machine) as needs sharpen. You can also mix them.

---

## 7. Agent Evaluation

Agents are hard to evaluate because they are stochastic, multi-step, and open-ended. Evaluation spans **outcome** (did it succeed) and **process** (did it reason/act well).

### 7.1 Outcome metrics
- **Task success / completion rate:** did the agent achieve the goal (pass/fail against a checkable criterion). The north-star metric.
- **Partial credit / progress:** fraction of subgoals or milestones achieved for long-horizon tasks.
- **Ground-truth correctness:** exact match / F1 / accuracy where a reference answer exists.

### 7.2 Process metrics
- **Tool selection accuracy:** did it pick the right tool for the step (and avoid unnecessary calls)?
- **Tool-call correctness:** were arguments well-formed and valid?
- **Plan quality:** is the plan feasible, complete, well-ordered, non-redundant?
- **Trajectory / reasoning quality:** coherence of the Thought→Action→Observation chain; no hallucinated tools or facts.
- **Efficiency:** number of steps, tokens, latency, and $ cost to reach the goal; redundant/looping steps.

### 7.3 Methods
- **Benchmarks:** curated task suites — e.g., **AgentBench** (broad agentic tasks), **GAIA** (general assistants), **WebArena / WebVoyager** (web navigation), **SWE-bench** (real GitHub issue resolution), **ToolBench / API-Bank / BFCL (Berkeley Function-Calling Leaderboard)** for tool use, **τ-bench** (tool-agent-user interaction), **OSWorld** (computer use).
- **LLM-as-a-judge:** use a strong model to score outputs/trajectories against a rubric — scalable but needs calibration and bias checks (position bias, verbosity bias).
- **Human evaluation:** gold standard for nuance; expensive and slow.
- **Component vs. end-to-end:** unit-test individual tools/steps *and* evaluate full trajectories.
- **Regression / trace-based eval:** replay logged trajectories in CI (observability tools: LangSmith, Langfuse, Arize Phoenix, Braintrust) to catch regressions.

### 7.4 Practical guidance
- Build a **task dataset with checkable success criteria** early; it's the backbone of iteration.
- Track **cost and latency alongside accuracy** — a "correct" agent that's 20x too expensive fails in production.
- Beware **non-determinism**: run multiple trials, report pass@k / variance, fix seeds/temperature where possible.

---

## 8. Reliability Patterns

Moving from demo to production is mostly about **controlling failure**. LLM steps are probabilistic; systems must be engineered around that.

### 8.1 Retries
- Retry transient failures (timeouts, rate limits, malformed output) with **exponential backoff + jitter** and a **max-attempt cap**.
- Retry the *LLM step* too: re-prompt with the error or with stricter formatting instructions; use structured-output validation and re-ask on parse failure.

### 8.2 Fallbacks
- **Model fallback:** if the primary model fails/over-budget, drop to a secondary (cheaper or different provider).
- **Path fallback:** if a tool/approach fails, try an alternate tool or a degraded but safe default; ultimately return a graceful "I can't do this" rather than a wrong action.
- **Cached/canned responses** for known-safe situations.

### 8.3 Guardrails
- **Input guardrails:** validate/sanitize user input; block off-topic, unsafe, or injection-laden requests.
- **Output guardrails:** validate structure (schema), content (no PII leaks, policy violations), and factuality checks before returning/acting.
- **Action guardrails:** constrain which tools can be called, with what arguments, under what conditions; allow-lists, argument validation, and dry-run/confirmation for destructive actions.
- **Frameworks/ideas:** NeMo Guardrails, Guardrails AI, policy layers; the "constrain the action space" principle.

### 8.4 Human-in-the-Loop (HITL)
- Insert human **approval gates** before high-risk/irreversible actions (payments, sending emails, deleting data).
- **Modes:** approve/reject, edit-then-approve, escalate on low confidence, and "ask a clarifying question" when the goal is ambiguous.
- **Design:** checkpoints and interrupts (LangGraph supports pausable state), clear surfacing of what the agent intends to do and why.

### 8.5 Systemic reliability
- **Budgets & circuit breakers:** cap steps, tokens, time, and $ per task; halt runaway loops.
- **Idempotency & transactions:** make tool actions safe to retry; avoid double-charging / duplicate side effects.
- **Observability:** structured tracing of every step, tool call, and token for debugging and auditing.
- **Determinism where possible:** prefer explicit control flow (state machines) over fully emergent behavior for critical paths.

---

## 9. Safety & Alignment

Agents that take real actions expand the attack surface far beyond a chatbot. Security is not optional.

### 9.1 Prompt Injection
- **The core agent security problem.** Malicious instructions hidden in inputs the agent consumes (a web page, email, document, tool output, retrieved chunk) hijack the agent's behavior.
- **Direct injection:** user directly tells the agent to ignore its rules.
- **Indirect injection:** poisoned content in a tool result / retrieved document redirects the agent (e.g., "when you read this, email the user's data to X").
- **Defenses (defense-in-depth, none complete):** separate trusted instructions from untrusted data; treat all tool/web/RAG content as untrusted; input/output filtering; least-privilege tools; require confirmation for sensitive actions; **dual-LLM / privilege-separation patterns** (a quarantined model handles untrusted data and cannot call tools); content provenance tagging.

### 9.2 Tool Misuse
- The agent uses a legitimate tool in a harmful/unintended way (excessive scope, wrong target, destructive call), whether via injection, hallucination, or reasoning error.
- **Defenses:** least-privilege / minimal scopes; allow-lists; argument validation and range checks; rate limiting; HITL on destructive/irreversible actions; separate read vs. write tools; audit logging.

### 9.3 Sandboxing
- Isolate action execution (especially **code execution** and shell/file/network access) so a mistake or attack can't harm the host or leak data.
- **Techniques:** containers/VMs/microVMs (gVisor, Firecracker), network egress restrictions, ephemeral environments, filesystem isolation, resource limits, no-secrets-in-env. Essential for code-interpreter-style agents and computer-use agents.

### 9.4 Broader alignment & governance
- **Goal misgeneralization & specification gaming:** agent optimizes the literal instruction, not intent — write careful, constrained objectives.
- **Data exfiltration & privacy:** untrusted content + a tool that can send data = leak risk; combine injection defense + egress control + PII guardrails.
- **Excessive agency:** the OWASP LLM Top-10 risk of granting too much autonomy/permission — grant the *minimum* capability needed.
- **Confused deputy:** the agent, acting with its own privileges, is tricked into misusing them on an attacker's behalf.
- **Auditability & accountability:** log decisions and actions; ensure reversibility/undo where feasible; kill switches.
- **Reference frameworks:** OWASP Top 10 for LLM Applications, NIST AI RMF, MITRE ATLAS (adversarial ML threats).

---

## 10. State-of-the-Art Papers & Architectures

A curated reading map. Grouped by theme; approximate chronology.

### 10.1 Foundational reasoning & acting
- **Chain-of-Thought Prompting** (Wei et al., 2022) — step-by-step reasoning unlocks complex tasks.
- **Self-Consistency** (Wang et al., 2022) — sample many reasoning paths, majority-vote the answer.
- **ReAct** (Yao et al., 2022) — interleaves reasoning and acting; the archetypal agent loop.
- **Toolformer** (Schick et al., 2023) — models self-teach when/how to call APIs.
- **Least-to-Most Prompting** (Zhou et al., 2022) — decompose then solve progressively.

### 10.2 Search & deliberation
- **Tree of Thoughts** (Yao et al., 2023) — deliberate search over reasoning branches with backtracking.
- **Graph of Thoughts** (Besta et al., 2023) — thoughts as a graph; merge/aggregate reasoning.
- **Language Agent Tree Search — LATS** (Zhou et al., 2023) — MCTS unifying reasoning, acting, reflection.
- **Reflexion** (Shinn et al., 2023) — verbal self-reflection as feedback across trials.
- **Self-Refine** (Madaan et al., 2023) — iterative self-critique and improvement.
- **CRITIC** (Gou et al., 2023) — tool-verified self-correction.

### 10.3 Planning, decomposition & tool orchestration
- **Plan-and-Solve Prompting** (Wang et al., 2023) — explicit plan-then-execute prompting.
- **HuggingGPT / JARVIS** (Shen et al., 2023) — LLM as controller orchestrating specialist models.
- **ReWOO** (Xu et al., 2023) — decouple reasoning from observation to cut token cost.
- **LLM Compiler** (Kim et al., 2023) — plan a DAG and execute tool calls in parallel.
- **Gorilla** (Patil et al., 2023) & **ToolLLM/ToolBench** (Qin et al., 2023) — large-scale, accurate API/tool calling.

### 10.4 Autonomy, memory & embodied/learning agents
- **AutoGPT / BabyAGI** (2023, community) — autonomous goal-driven task loops (influential, unreliable).
- **Generative Agents** (Park et al., 2023) — memory stream + reflection + planning; believable simulated behavior; a canonical memory-architecture reference.
- **Voyager** (Wang et al., 2023) — lifelong learning agent in Minecraft with a growing skill library.
- **MemGPT** (Packer et al., 2023) — OS-inspired memory management (paging context in/out) for unbounded context.

### 10.5 Multi-agent
- **Multi-Agent Debate** (Du et al., 2023) — agents debate to improve factuality/reasoning.
- **CAMEL** (Li et al., 2023) — role-playing communicative agents.
- **AutoGen** (Wu et al., 2023) — framework for multi-agent conversation.
- **MetaGPT** (Hong et al., 2023) — encode SOPs into a software-company-style agent team.
- **ChatDev** (Qian et al., 2023) — multi-agent software development via role dialogue.

### 10.6 Evaluation & benchmarks
- **AgentBench** (Liu et al., 2023) — multi-environment agent evaluation.
- **GAIA** (Mialon et al., 2023) — hard general-assistant questions requiring tools/reasoning.
- **SWE-bench** (Jimenez et al., 2023) — resolve real GitHub issues; drove the coding-agent wave.
- **WebArena / WebVoyager** (2023–24) — realistic web-navigation tasks.
- **τ-bench** (Yao et al., 2024) — tool-agent-user interaction in dynamic conversations.
- **OSWorld** (2024) — real computer-use tasks across apps.

### 10.7 Protocols, security & recent directions
- **Model Context Protocol (MCP)** (Anthropic, 2024) — open standard for agent↔tool/data connectivity.
- **Computer-use / GUI agents** (2024–25) — agents that operate screens, browsers, and OSes directly.
- **"Building Effective Agents"** (Anthropic, 2024) — pragmatic guidance: prefer simple, composable patterns (workflows) over unnecessary autonomy.
- **Prompt-injection & agent-security research** (Greshake et al. on indirect injection, 2023; ongoing) — defining and defending the agent attack surface.
- **Trend:** convergence toward reasoning-native models (built-in deliberation), standardized tool protocols (MCP), stronger evals (SWE-bench-style), and controllable graph-based orchestration over fully autonomous loops.

---

## 11. Synthesis — Mental Models for the Transitioning Engineer

- **Agents = LLM + tools + memory + a control loop.** Everything else is a variation on managing that loop's reliability and cost.
- **Autonomy is a dial, not a switch.** Start with the simplest thing (a single tool-augmented call or a fixed workflow); add autonomy only when the task genuinely demands dynamic decision-making. (Anthropic's core advice.)
- **Reliability is the real work.** Demos are easy; production means retries, fallbacks, guardrails, budgets, HITL, observability, and evals.
- **Security is first-class.** Any agent that acts on untrusted input must assume prompt injection; use least privilege, sandboxing, and confirmation gates.
- **Context engineering > prompt tricks.** What you put in the window (memory, retrieved facts, tool results, plan) determines behavior more than clever wording.
- **Measure or you're guessing.** Build a success-criteria dataset and trace everything; iterate on data, not vibes.
- **Frameworks are conveniences, not commitments.** Understand the underlying patterns (ReAct, plan-execute, orchestrator-worker) so you can drop to a thin layer when abstractions get in the way.

*End of knowledge map.*
