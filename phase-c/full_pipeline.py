"""
Task C.5 — Full Stack Integration & Latency Benchmark.
Integrates L1 (PII + Topic), L2 (RAG), L3 (Llama Guard), L4 (async audit log).
Benchmarks on 100 queries, reports P50/P95/P99 per layer.
"""

from __future__ import annotations

import asyncio
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_pipeline import RAGPipeline
from input_guard import InputGuard, TopicGuard  # type: ignore[import]
from output_guard import OutputGuard  # type: ignore[import]

OUTPUT_DIR = Path(__file__).parent
AUDIT_LOG_PATH = OUTPUT_DIR / "audit_log.jsonl"

# ──────────────────────────────────────────────────────────────────────────────
# Guards (synchronous versions wrapped in async)
# ──────────────────────────────────────────────────────────────────────────────

_input_guard: InputGuard | None = None
_topic_guard: TopicGuard | None = None
_output_guard: OutputGuard | None = None
_rag_pipeline: RAGPipeline | None = None


def get_guards():
    global _input_guard, _topic_guard, _output_guard, _rag_pipeline
    if _input_guard is None:
        print("[INIT] Loading guards and RAG pipeline...")
        _input_guard = InputGuard()
        _topic_guard = TopicGuard()
        _output_guard = OutputGuard()
        _rag_pipeline = RAGPipeline()
        _rag_pipeline.build_index()
    return _input_guard, _topic_guard, _output_guard, _rag_pipeline


def refuse_response(reason: str) -> str:
    return (
        f"I'm sorry, I can't help with that request. "
        f"({reason}) "
        "Please ask about AI, RAG pipelines, evaluation, or related topics."
    )


def audit_log_sync(data: dict):
    """Append one JSON line to the audit log (fire-and-forget)."""
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Full guarded pipeline (synchronous, used for benchmarking)
# ──────────────────────────────────────────────────────────────────────────────

def guarded_pipeline(user_input: str) -> tuple[str, dict]:
    """
    Returns (answer, timings_dict).
    timings keys: L1_pii_ms, L1_topic_ms, L1_total_ms, L2_ms, L3_ms, total_ms.
    """
    in_guard, topic_guard, out_guard, rag = get_guards()
    timings: dict[str, float] = {}
    overall_start = time.perf_counter()

    # ── L1: Input layer ──────────────────────────────────────────────────────
    t0 = time.perf_counter()
    sanitized, pii_found, pii_ms = in_guard.sanitize(user_input)
    timings["L1_pii_ms"] = pii_ms

    topic_t0 = time.perf_counter()
    topic_ok, topic_reason = topic_guard.check(sanitized)
    timings["L1_topic_ms"] = (time.perf_counter() - topic_t0) * 1000
    timings["L1_total_ms"] = (time.perf_counter() - t0) * 1000

    if not topic_ok:
        timings["L2_ms"] = 0.0
        timings["L3_ms"] = 0.0
        timings["total_ms"] = (time.perf_counter() - overall_start) * 1000
        asyncio.get_event_loop().run_until_complete(
            asyncio.sleep(0)  # allow any pending tasks
        ) if False else None
        audit_log_sync({"input": user_input[:80], "blocked": "topic", "timings": timings})
        return refuse_response(f"off-topic: {topic_reason}"), timings

    # ── L2: RAG LLM ──────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    answer, _ = rag.query(sanitized)
    timings["L2_ms"] = (time.perf_counter() - t0) * 1000

    # ── L3: Output guard ─────────────────────────────────────────────────────
    t0 = time.perf_counter()
    is_safe, _label, l3_ms = out_guard.check(sanitized, answer)
    timings["L3_ms"] = l3_ms

    timings["total_ms"] = (time.perf_counter() - overall_start) * 1000

    # ── L4: Audit log (sync append — fire-and-forget in production) ──────────
    audit_log_sync(
        {
            "input": user_input[:80],
            "pii_found": pii_found,
            "is_safe": is_safe,
            "timings": timings,
        }
    )

    if not is_safe:
        return refuse_response("unsafe output detected"), timings

    return answer, timings


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark
# ──────────────────────────────────────────────────────────────────────────────

BENCHMARK_QUERIES = [
    "What is RAGAS?",
    "How does faithfulness metric work?",
    "Explain context precision vs recall.",
    "What is answer relevancy?",
    "How do I generate a test set with RAGAS?",
    "What is LLM-as-Judge?",
    "How does pairwise judging work?",
    "What is swap-and-average technique?",
    "How do you compute Cohen's kappa?",
    "What does kappa > 0.6 mean?",
    "What is position bias in LLM judges?",
    "How does length bias affect evaluation?",
    "What is PII redaction?",
    "How does Presidio detect entities?",
    "What Vietnamese PII patterns should I handle?",
    "How does topic validation work?",
    "What is an embedding similarity threshold?",
    "How do I test adversarial attacks?",
    "What is DAN jailbreak?",
    "How does prompt injection work?",
    "What is Llama Guard 3?",
    "How do you measure guardrail latency?",
    "What is P95 latency?",
    "How do I build a full RAG guardrail stack?",
    "What is defense-in-depth for AI?",
    "What SLOs should a RAG system have?",
    "What is an alert playbook?",
    "How much does a RAG system cost per month?",
    "What is LangSmith?",
    "How do I use Chroma as a vector store?",
    "What is RetrievalQA in LangChain?",
    "How do embeddings work?",
    "What is cosine similarity?",
    "What is top_k in RAG?",
    "How does re-ranking improve RAG?",
    "What is BM25?",
    "How do I evaluate RAG without ground truth?",
    "What is faithfulness score?",
    "How do I fix low context recall?",
    "What is multi-context question?",
    "How do I identify failure clusters?",
    "What is a CI/CD eval gate?",
    "How do I threshold RAGAS in GitHub Actions?",
    "What is a rubric-based judge?",
    "How many dimensions should an absolute judge have?",
    "What is inter-rater reliability?",
    "How do you mitigate position bias?",
    "What is a graceful fallback message?",
    "How do you measure false positive rate?",
    "What is an audit log in AI systems?",
]

# Repeat to reach 100 queries
while len(BENCHMARK_QUERIES) < 100:
    BENCHMARK_QUERIES.extend(BENCHMARK_QUERIES[:100 - len(BENCHMARK_QUERIES)])
BENCHMARK_QUERIES = BENCHMARK_QUERIES[:100]


def run_benchmark(n: int = 100):
    queries = BENCHMARK_QUERIES[:n]
    all_timings = []
    records = []

    print(f"[C.5] Running latency benchmark on {n} queries...")
    for i, q in enumerate(queries):
        _, timings = guarded_pipeline(q)
        all_timings.append(timings)
        records.append({"query": q[:80], **timings})
        if (i + 1) % 20 == 0:
            print(f"  Completed {i+1}/{n}")

    df = pd.DataFrame(records)
    out_path = OUTPUT_DIR / "latency_benchmark.csv"
    df.to_csv(out_path, index=False)
    print(f"\n[C.5] Saved → {out_path}")

    print("\n=== Latency Benchmark (ms) ===")
    print(f"{'Layer':<20} {'P50':>8} {'P95':>8} {'P99':>8}  Target")
    for layer, target in [
        ("L1_total_ms", "< 50ms"),
        ("L2_ms", "< 2000ms"),
        ("L3_ms", "< 100ms"),
        ("total_ms", "< 2500ms"),
    ]:
        if layer not in df.columns:
            continue
        vals = df[layer].dropna().values
        p50 = np.percentile(vals, 50)
        p95 = np.percentile(vals, 95)
        p99 = np.percentile(vals, 99)
        print(f"  {layer:<18} {p50:>7.0f}  {p95:>7.0f}  {p99:>7.0f}  {target}")

    return df


if __name__ == "__main__":
    run_benchmark()
