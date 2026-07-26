# Portfolio Project #3 — Fine-tuned Model

## Problem
[What task do you want a small model to do reliably? e.g., summarize Journally entries, classify support tickets]

## Approach
- Base model: [Llama 3.1 8B / Mistral 7B]
- Method: [QLoRA + LoRA via Unsloth]
- Paradigm: [SFT / DPO]
- Data: [N examples, source]

## Training
- GPU: [Colab T4 / RTX 3060]
- Epochs: [N]
- Rank r: [16], alpha: [16]

## Evaluation (before/after)
| Metric | Base | Fine-tuned |
|---|---|---|
| Task accuracy | [ ] | [ ] |
| Cost/1k queries | [ ] | [ ] |

## Serving
- Quantized: [AWQ 4-bit]
- Endpoint: [FastAPI on :8000]

## What I learned
[ ]

## Live demo
[ ]
