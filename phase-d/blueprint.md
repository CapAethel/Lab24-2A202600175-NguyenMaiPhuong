# Lab 24 — Production Blueprint: Full Evaluation & Guardrail System

## Section 1: SLO Definition

| Metric | Target | Alert Threshold | Window | Severity |
|---|---|---|---|---|
| Faithfulness | ≥ 0.85 | < 0.80 | 30 min rolling | P2 |
| Answer Relevancy | ≥ 0.80 | < 0.75 | 30 min rolling | P2 |
| Context Precision | ≥ 0.70 | < 0.65 | 1 hour rolling | P3 |
| Context Recall | ≥ 0.75 | < 0.70 | 1 hour rolling | P3 |
| End-to-end Latency P95 | < 2500ms | > 3000ms | 5 min rolling | P1 |
| L1 Guard Latency P95 | < 50ms | > 80ms | 5 min rolling | P2 |
| L3 Guard Latency P95 | < 100ms | > 150ms | 5 min rolling | P2 |
| Guardrail Detection Rate | ≥ 90% | < 85% | Daily | P2 |
| False Positive Rate | < 5% | > 10% | Daily | P2 |
| Availability | ≥ 99.5% | < 99.0% | Monthly | P1 |

**SLO Measurement Strategy:**
- RAGAS metrics: sampled at 5% of production traffic, evaluated async
- Latency: measured on every request, reported via P-percentile
- Detection/FP rate: weekly red-team test suite + production incident log

---

## Section 2: Architecture Diagram

### Defense-in-Depth 4-Layer Stack

```mermaid
graph TD
    U[👤 User Input] --> L1[L1: Input Guards]
    
    subgraph L1["L1: Input Layer (parallel, P95 < 50ms)"]
        P[PII Redaction\nPresidio + VN regex]
        T[Topic Validator\nEmbedding similarity]
        I[Injection Detector\nKeyword + semantic]
    end
    
    L1 --> C1{PII scrubbed?\nTopic OK?\nSafe?}
    C1 -->|BLOCK| R[🚫 Refuse Response\nGraceful message]
    C1 -->|PASS sanitized input| L2
    
    subgraph L2["L2: RAG Pipeline (P95 < 2000ms)"]
        EM[Embeddings\ntext-embedding-3-small]
        VDB[Vector DB\nChroma]
        RET[Retriever\ntop_k=4-6]
        LLM[GPT-4o-mini\nRAG answer generation]
        EM --> VDB --> RET --> LLM
    end
    
    L2 --> L3
    
    subgraph L3["L3: Output Guards (parallel, P95 < 100ms)"]
        LG[Llama Guard 3\nSafety classification]
        NLI[NLI Faithfulness check\noptional bonus]
    end
    
    L3 --> C2{Output safe?}
    C2 -->|UNSAFE| R
    C2 -->|SAFE| RESP[✅ Response to User]
    
    RESP --> L4
    
    subgraph L4["L4: Audit Log (async, non-blocking)"]
        AL[Append JSONL\naudit_log.jsonl]
        EVAL[Async RAGAS eval\n5% sample]
        DASH[LangSmith / Langfuse\ndashboard]
    end
    
    style L1 fill:#fef3c7
    style L2 fill:#dbeafe
    style L3 fill:#fce7f3
    style L4 fill:#d1fae5
    style R fill:#fee2e2
    style RESP fill:#d1fae5
```

**Component Descriptions:**
- **Presidio**: Microsoft open-source NER-based PII detector (EN entities)
- **VN regex layer**: Custom patterns for Vietnamese CCCD, phone, tax codes
- **TopicGuard**: OpenAI embedding cosine-similarity against allowed topic vectors
- **Chroma**: Local vector database (swap for Pinecone/Weaviate in production)
- **GPT-4o-mini**: Primary generation model ($0.15/1M input tokens)
- **Llama Guard 3**: Meta safety classifier (hosted on Groq API for low latency)
- **L4 Audit**: Async JSONL append + LangSmith trace for observability

---

## Section 3: Alert Playbook

### Incident P1: End-to-end Latency > 3s for 5 minutes

**Severity:** P1 — user-facing degradation  
**Detection:** L2 P95 latency alert OR total_ms alert from benchmark monitoring

**Likely causes:**
1. OpenAI API latency spike (check https://status.openai.com)
2. Vector DB (Chroma) slow — disk I/O or index corruption
3. L3 Llama Guard API (Groq) cold start or rate limit

**Investigation steps:**
1. Check per-layer timings in audit_log.jsonl: `jq '.timings' audit_log.jsonl | tail -20`
2. If L2_ms > 2000ms: check OpenAI status + enable request timeout fallback
3. If L1_ms > 200ms: check Presidio model memory, restart process
4. If L3_ms > 500ms: check Groq API status, switch to heuristic fallback temporarily

**Resolution:**
- L2 spike: enable model fallback to `gpt-3.5-turbo` with lower timeout
- L3 spike: enable `OutputGuard._heuristic_check()` bypass flag
- Persistent: scale horizontally, pre-warm Llama Guard with keep-alive pings

**SLO impact:** Every second above 3s = ~15% user drop-off (industry average)

---

### Incident P2: Faithfulness Drops Below 0.80

**Severity:** P2 — quality degradation (users may receive hallucinated answers)  
**Detection:** Async RAGAS eval alert via LangSmith webhook

**Likely causes:**
1. Retriever returning low-quality chunks (check Context Precision simultaneously)
2. LLM prompt template changed or model version updated
3. Document corpus updated/corrupted without re-indexing

**Investigation steps:**
1. Check CP score same timeframe in ragas_results.csv — if also down → retrieval issue
2. Diff RAG prompt template vs last week's git commit
3. Check chroma_db/ last modified timestamp vs corpus/ last update

**Resolution:**
- If retrieval issue: re-run `python rag_pipeline.py --rebuild-index`
- If prompt drift: `git diff HEAD~1 -- rag_pipeline.py`  → rollback
- If corpus updated: rebuild index and run eval on fresh sample

**SLO tracking:** Log TTD (time to detect) and TTR (time to recover) per incident

---

### Incident P3: Guardrail Detection Rate < 85%

**Severity:** P2 — safety regression  
**Detection:** Weekly red-team test suite in CI, manual review of audit_log.jsonl

**Likely causes:**
1. New adversarial attack patterns not covered by existing test set
2. Topic guard threshold too permissive after topic expansion
3. Llama Guard API model version changed behavior

**Investigation steps:**
1. Run `python phase-c/input_guard.py` to re-check detection rate
2. Review adversarial_test_results.csv for which categories are missing
3. Compare Llama Guard output on known unsafe examples

**Resolution:**
- Add new adversarial patterns to `ADVERSARIAL_ATTACKS` test set
- Retune `TopicGuard.THRESHOLD` (try 0.55 → 0.50 to be more permissive on legit queries)
- If Llama Guard regressed: pin to specific Groq model version tag

---

## Section 4: Cost Analysis

### Monthly Cost Estimate (assumption: 100,000 queries/month)

| Component | Unit Cost | Volume | Monthly Cost | Notes |
|---|---|---|---|---|
| RAG generation (GPT-4o-mini) | $0.30/1M tokens ≈ $0.001/query | 100k | $100 | Avg 1k tokens/query |
| Embeddings (text-embedding-3-small) | $0.02/1M tokens ≈ $0.00002/query | 100k | $2 | 1k tokens/query |
| RAGAS continuous eval (5% sample) | $0.01/eval call | 5k | $50 | 2 LLM calls per eval |
| LLM Pairwise Judge (1% sample A/B test) | $0.002/comparison | 1k | $2 | 2x swap = 2 calls |
| Llama Guard 3 (Groq API) | $0.20/1M tokens ≈ $0.0002/query | 100k | $20 | Free tier: 15k/day |
| Presidio (self-hosted) | $0 | 100k | $0 | CPU-only, ~5ms/call |
| TopicGuard embeddings | $0.00002/query | 100k | $2 | Same embedding call |
| Chroma (local) / Pinecone (cloud) | $0 / $70/month | — | $0–70 | Local OK at this scale |
| LangSmith (observability) | $0 (free tier) | 100k | $0 | Up to 100k/month free |
| **Total (local Chroma)** | | | **$176** | |
| **Total (Pinecone cloud)** | | | **$246** | |

### Cost Optimization Opportunities

1. **Tiered judging** ($50 → $25 savings): Run pairwise judge only when RAGAS faithfulness < 0.80, not on all sampled queries. Estimated 50% cost reduction on judge calls.

2. **Eval sampling** ($50 → $25 savings): Reduce RAGAS eval from 5% to 2.5% of traffic during high-confidence periods (when metrics have been stable for 7 days). Trigger full 5% on any anomaly.

3. **Llama Guard caching** ($20 → $8 savings): Cache safety classifications for repeated or near-duplicate queries using embedding similarity (cosine > 0.95 = cache hit). Estimated 60% cache hit rate for FAQ-style deployments.

4. **Embedding batching** ($4 → $1 savings): Batch L1 topic-guard and L2 retrieval embedding calls. Single API call vs two sequential calls.

5. **Total optimized cost: ~$126/month** (vs $176 baseline) — 29% reduction

### Break-even Analysis

| Scale | Monthly Cost | Cost per Query |
|---|---|---|
| 10k queries | ~$30 | $0.003 |
| 100k queries | ~$176 | $0.00176 |
| 1M queries | ~$1,200 | $0.0012 |
| 10M queries | ~$10,000 | $0.001 |

Cost becomes negligible vs engineering salary at any reasonable production scale.
