"""
Task A.3 — Failure Cluster Analysis
Reads ragas_results.csv, finds bottom-10 questions, clusters them, writes failure_analysis.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).parent
RESULTS_PATH = OUTPUT_DIR / "ragas_results.csv"
ANALYSIS_PATH = OUTPUT_DIR / "failure_analysis.md"

METRIC_COLS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
METRIC_SHORT = ["F", "AR", "CP", "CR"]


def cluster_label(row: pd.Series) -> str:
    """Assign a failure cluster based on which metrics are worst."""
    f, ar, cp, cr = row["faithfulness"], row["answer_relevancy"], row["context_precision"], row["context_recall"]

    # C1: Retrieval failure — CP and CR both low
    if cp < 0.5 and cr < 0.5:
        return "C1"
    # C2: Hallucination — low F despite decent retrieval
    if f < 0.5 and cp >= 0.5:
        return "C2"
    # C3: Off-topic answers — low AR
    if ar < 0.5:
        return "C3"
    # C4: Multi-hop / partial retrieval
    if cr < 0.6 and cp >= 0.5:
        return "C4"
    return "C1"  # fallback


def run_analysis():
    if not RESULTS_PATH.exists():
        print(f"[A.3] ERROR: {RESULTS_PATH} not found. Run run_ragas.py first.")
        sys.exit(1)

    df = pd.read_csv(RESULTS_PATH)
    question_col = "question" if "question" in df.columns else "user_input"
    type_col = "evolution_type" if "evolution_type" in df.columns else "synthesizer_name"

    # Compute avg score per question
    for col in METRIC_COLS:
        if col not in df.columns:
            df[col] = 0.0  # fallback if metric missing
    df["avg_score"] = df[METRIC_COLS].mean(axis=1)

    # Bottom 10
    bottom10 = df.nsmallest(10, "avg_score").reset_index(drop=True)
    bottom10["cluster"] = bottom10.apply(cluster_label, axis=1)

    # Cluster summaries
    clusters = bottom10["cluster"].unique()

    # -------------------------------------------------------------------
    # Build markdown report
    # -------------------------------------------------------------------
    lines = ["# Failure Cluster Analysis\n"]

    lines.append("## Bottom 10 Questions\n")
    header = "| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |"
    sep    = "|---|---|---|---|---|---|---|---|---|"
    lines += [header, sep]
    for i, row in bottom10.iterrows():
        q_short = str(row.get(question_col, ""))[:60].replace("|", "/")
        etype   = str(row.get(type_col, "N/A"))
        f_val   = f"{row['faithfulness']:.2f}"
        ar_val  = f"{row['answer_relevancy']:.2f}"
        cp_val  = f"{row['context_precision']:.2f}"
        cr_val  = f"{row['context_recall']:.2f}"
        avg_val = f"{row['avg_score']:.2f}"
        lines.append(f"| {i+1} | {q_short}... | {etype} | {f_val} | {ar_val} | {cp_val} | {cr_val} | {avg_val} | {row['cluster']} |")

    lines.append("\n## Clusters Identified\n")

    cluster_meta = {
        "C1": {
            "name": "Retrieval Failure (low CP + CR)",
            "pattern": "Questions where both Context Precision and Context Recall are low — retriever pulls wrong or insufficient chunks.",
            "root_cause": "top_k=4 is insufficient for cross-document questions; embedding model may not capture domain-specific semantics.",
            "fix": "1. Increase `top_k` from 4 → 6.\n2. Add hybrid search (BM25 + dense vector).\n3. Use domain-tuned embeddings (`text-embedding-3-large`).",
        },
        "C2": {
            "name": "Hallucination (low Faithfulness)",
            "pattern": "LLM generates answers that are not grounded in the retrieved context chunks.",
            "root_cause": "GPT-4o-mini occasionally drifts from context when it has prior knowledge about the topic.",
            "fix": "1. Tighten RAG prompt with explicit instruction: 'Only use information from context above. Do not use prior knowledge.'\n2. Add answer-context NLI check.\n3. Switch to GPT-4o for high-stakes queries.",
        },
        "C3": {
            "name": "Off-topic Answers (low Answer Relevancy)",
            "pattern": "Answers are factually grounded but do not directly address the question.",
            "root_cause": "Retriever returns contextually close but tangentially related chunks; prompt does not force direct answering.",
            "fix": "1. Add re-ranking step (Cohere Rerank or cross-encoder).\n2. Update prompt: 'Begin your answer by directly restating the question.'",
        },
        "C4": {
            "name": "Partial Retrieval (low CR, OK CP)",
            "pattern": "Retrieved chunks are precise but miss some relevant documents needed for complete answers.",
            "root_cause": "Multi-context questions require facts from 2+ documents; current retriever only returns chunks from the most similar single document.",
            "fix": "1. Implement multi-query retrieval — decompose question into sub-queries.\n2. Add document-level diversity constraint to retriever.",
        },
    }

    for cid in sorted(clusters):
        meta = cluster_meta.get(cid, {"name": cid, "pattern": "", "root_cause": "", "fix": ""})
        examples = bottom10[bottom10["cluster"] == cid][question_col].tolist()

        lines.append(f"### Cluster {cid}: {meta['name']}\n")
        lines.append(f"**Pattern:** {meta['pattern']}\n")
        lines.append("**Examples:**")
        for ex in examples[:3]:
            lines.append(f"- \"{str(ex)[:100]}\"")
        lines.append(f"\n**Root cause:** {meta['root_cause']}\n")
        lines.append(f"**Proposed fix:**\n{meta['fix']}\n")

    report = "\n".join(lines)
    ANALYSIS_PATH.write_text(report, encoding="utf-8")
    print(f"[A.3] Failure analysis saved → {ANALYSIS_PATH}")
    print(f"[A.3] Clusters found: {sorted(clusters)}")
    print(bottom10[[question_col, "avg_score", "cluster"]].to_string(index=False))


if __name__ == "__main__":
    run_analysis()
