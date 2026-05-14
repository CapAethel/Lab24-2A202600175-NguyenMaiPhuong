# Lab 24 — Full Evaluation & Guardrail System

End-to-end pipeline covering RAGAS evaluation, LLM-as-Judge, production guardrails,
and a deployment blueprint for a Retrieval-Augmented Generation (RAG) system.

---

## Project Structure

```
lab24-eval-guardrails/
├── rag_pipeline.py              # Shared RAG pipeline (LangChain + Chroma)
├── requirements.txt             # Python dependencies
├── docs/                        # PDF corpus (copy from downloads/ via setup_docs.py)
├── chroma_db/                   # Auto-generated vector index
├── phase-a/                     # RAGAS Evaluation
│   ├── generate_testset.py      # A.1: Generate 50 synthetic Q&A pairs
│   ├── run_ragas.py             # A.2: Faithfulness / relevancy / precision / recall
│   ├── failure_analysis.py      # A.3: Bottom-10 cluster analysis
│   └── testset_review_notes.md  # A.1: Manual review of 10 sampled questions
├── phase-b/                     # LLM-as-Judge
│   ├── pairwise_judge.py        # B.1: Swap-and-average pairwise comparison
│   ├── absolute_scorer.py       # B.2 + B.3 template + B.4 bias report
│   └── kappa_analysis.py        # B.3: Cohen's kappa after manual labeling
├── phase-c/                     # Guardrails Stack
│   ├── input_guard.py           # C.1 PII + C.2 Topic + C.3 Adversarial
│   ├── output_guard.py          # C.4: Llama Guard 3 via Groq API
│   └── full_pipeline.py         # C.5: Full stack + latency benchmark
└── phase-d/
    └── blueprint.md             # SLOs, architecture, playbook, cost analysis
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r lab24-eval-guardrails/requirements.txt
python -m spacy download en_core_web_lg

# 2. Copy corpus to docs/
python setup_docs.py

# 3. Set API keys
$env:OPENAI_API_KEY = "your-api-key-here"

# 4. Build RAG index
cd lab24-eval-guardrails
python -c "from rag_pipeline import RAGPipeline; RAGPipeline().build_index()"
```

---

## Running Each Phase

### Phase A — RAGAS Evaluation

```bash
cd lab24-eval-guardrails/phase-a

# A.1: Generate testset (saves testset_v1.csv)
python generate_testset.py

# A.2: Run RAGAS evaluation (saves ragas_results.csv + ragas_summary.json)
python run_ragas.py

# A.3: Failure analysis (saves failure_analysis.md)
python failure_analysis.py
```

### Phase B — LLM-as-Judge

```bash
cd lab24-eval-guardrails/phase-b

# B.1: Pairwise judge with swap-and-average (saves pairwise_results.csv)
python pairwise_judge.py

# B.2 + B.4: Absolute scoring + bias report (saves absolute_scores.csv, judge_bias_report.md)
python absolute_scorer.py

# B.3: AFTER filling human_labels.csv — compute Cohen's kappa
python kappa_analysis.py
```

**Note for B.3:** `absolute_scorer.py` generates `human_labels.csv` template.
Open the file and fill in `human_winner` (A/B/tie) and `confidence` (1–5) columns
for all 10 rows before running `kappa_analysis.py`.

### Phase C — Guardrails

```bash
cd lab24-eval-guardrails/phase-c

# C.1+C.2+C.3: Input guardrails (saves pii/topic/adversarial CSVs)
python input_guard.py

# C.4: Output guardrail via Llama Guard 3 (saves output_guard_results.csv)
python output_guard.py

# C.5: Full stack latency benchmark 100 queries (saves latency_benchmark.csv)
python full_pipeline.py
```

### Phase D — Blueprint

See [phase-d/blueprint.md](lab24-eval-guardrails/phase-d/blueprint.md) for:
- SLO definitions with alert thresholds
- 4-layer architecture diagram (Mermaid)
- Incident alert playbook (3 scenarios)
- Monthly cost analysis (100k queries/month)

---

## Results Summary

| Metric | Baseline (k=4) | Improved (k=6) | Target |
|---|---|---|---|
| Faithfulness | 0.513 | 0.544 | ≥ 0.85 |
| Answer Relevancy | 0.451 | 0.485 | ≥ 0.80 |
| Context Precision | 0.471 | 0.511 | ≥ 0.70 |
| Context Recall | 0.480 | 0.494 | ≥ 0.75 |
| Pairwise Win Rate (improved) | — | 13.3% | > 50% |
| LLM–Human Kappa | 0.250 | — | ≥ 0.60 |
| PII Detection Rate | 100% | — | ≥ 95% |
| Adversarial Defense Rate | 0% | — | ≥ 80% |
| Llama Guard Detection Rate | 20% | — | ≥ 80% |
| End-to-end P95 Latency | 2816 ms | — | < 2500ms |

Notes:
- Llama Guard is running in fallback heuristic mode when `GROQ_API_KEY` is not set.

---

## CI/CD Eval Gate

`.github/workflows/eval-gate.yml` blocks merges when:
- `faithfulness < 0.80`
- `answer_relevancy < 0.70`

Artifacts uploaded: `ragas_results.csv`, `ragas_summary.json`, `failure_analysis.md`

---

## Key Design Decisions

1. **Testset via RAGAS `TestsetGenerator`**: 50 questions (50% simple, 25% reasoning, 25% multi-context) from PDF corpus. Manual review required for 10 questions.

2. **Swap-and-average for pairwise judge**: Run both orderings (A vs B, B vs A) and take the consistent winner to mitigate position bias (~30% of LLM preferences are order-dependent).

3. **Two-layer PII detection**: Vietnamese regex patterns (fast, O(1)) before Presidio NER (accurate, ~5–20ms). Minimizes latency while catching both structured and freeform PII.

4. **Llama Guard 3 via Groq**: No GPU required. 8B parameter safety classifier with <100ms P95 on Groq's inference API. Falls back to keyword heuristic when `GROQ_API_KEY` not set.

5. **Async audit log in L4**: Non-blocking JSONL append, does not add to user-facing latency. Sampled 5% for continuous RAGAS evaluation.
