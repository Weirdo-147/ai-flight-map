# AI Engineer Transition — Learning Log & Portfolio

> 6-month plan to switch from full-stack/tech-support to AI Engineer.
> Knowledge maps live in the repo root (`*-knowledge-map.md`). Study checklist: `CHECKLIST.md`.

## Structure

```
ai-learning-roadmap/
├── CHECKLIST.md                 # Tick-off study tracker (concepts)
├── learning-log/                # Weekly notes, one file per week
│   └── TEMPLATE.md
├── projects/                    # Portfolio builds
│   ├── 01-rag/                  # Portfolio #1: production RAG
│   ├── 02-agent/                # Portfolio #2: tool-use agent
│   └── 03-finetune/             # Portfolio #3: fine-tuned model
├── knowledge-maps/              # The 5 deep-dive maps (copied here for portability)
└── README.md
```

## Knowledge Maps (read in order)

1. `llm-fundamentals-knowledge-map.md` — transformers, attention, tokenization, model families
2. `rag-systems-knowledge-map.md` — 11 RAG types, chunking, vector DBs, eval
3. `agents-knowledge-map.md` — ReAct, memory, tools, multi-agent, safety
4. `finetuning-knowledge-map.md` — LoRA/QLoRA, DPO, data, quantization, merging
5. `mlops-knowledge-map.md` — serving, eval, monitoring, guardrails, cost

## How to use this repo

- Study a map section → tick it in `CHECKLIST.md` → write a note in `learning-log/`.
- Build a project → commit to its `projects/` folder with a README.
- Each project README needs: problem, architecture diagram, how to run, what you learned, live demo link.

## Study rhythm (10 hrs/week)

| Day | Block |
|---|---|
| Mon | 45m read concept |
| Tue | 1h code project |
| Wed | 1h debug/improve |
| Thu | 1.5h build |
| Fri | 1.5h build |
| Sat | 3h deep work + commit + deploy |
| Sun | 30m plan next week |
