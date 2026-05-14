"""
Task A.2 — Run RAGAS 4 Metrics
Reads testset_v1.csv, runs RAG pipeline on each question, evaluates with RAGAS.
Outputs: ragas_results.csv, ragas_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from rag_pipeline import RAGPipeline

OUTPUT_DIR = Path(__file__).parent
TESTSET_PATH = OUTPUT_DIR / "testset_v1.csv"


def run_evaluation(top_k: int = 4, output_suffix: str = ""):
    if not TESTSET_PATH.exists():
        print(f"[A.2] ERROR: {TESTSET_PATH} not found. Run generate_testset.py first.")
        sys.exit(1)

    testset = pd.read_csv(TESTSET_PATH)
    print(f"[A.2] Loaded {len(testset)} questions from testset_v1.csv")

    question_col = None
    for candidate in ["question", "user_input", "query"]:
        if candidate in testset.columns:
            question_col = candidate
            break
    if question_col is None:
        raise KeyError(
            "No question column found. Expected one of: question, user_input, query"
        )

    reference_col = None
    for candidate in ["ground_truth", "reference", "answer"]:
        if candidate in testset.columns:
            reference_col = candidate
            break

    print("[A.2] Building RAG index...")
    pipeline = RAGPipeline(top_k=top_k)
    pipeline.build_index()

    print("[A.2] Running RAG on each question...")
    results_data = []
    for i, row in testset.iterrows():
        question = str(row[question_col])
        ground_truth = str(row.get(reference_col, "")) if reference_col else ""
        try:
            answer, contexts = pipeline.query(question)
        except Exception as exc:
            print(f"  [WARN] q{i} failed: {exc}")
            answer = ""
            contexts = []

        results_data.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": ground_truth,
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
        )
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(testset)}")

    # Build HuggingFace Dataset
    dataset = Dataset.from_list(results_data)

    print("[A.2] Running RAGAS evaluation (this calls OpenAI)...")
    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
    )

    # Save full results
    results_df = scores.to_pandas()
    suffix = output_suffix.strip()
    if suffix and not suffix.startswith("_"):
        suffix = f"_{suffix}"

    results_path = OUTPUT_DIR / f"ragas_results{suffix}.csv"
    results_df.to_csv(results_path, index=False)
    print(f"[A.2] Full results saved → {results_path}")

    # Save summary
    def metric_mean(name: str) -> float:
        if name not in results_df.columns:
            return 0.0
        return float(pd.to_numeric(results_df[name], errors="coerce").dropna().mean())

    summary = {
        "faithfulness": metric_mean("faithfulness"),
        "answer_relevancy": metric_mean("answer_relevancy"),
        "context_precision": metric_mean("context_precision"),
        "context_recall": metric_mean("context_recall"),
    }
    summary_path = OUTPUT_DIR / f"ragas_summary{suffix}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[A.2] Summary saved → {summary_path}")

    print("\n=== RAGAS Summary ===")
    for metric, val in summary.items():
        target = {"faithfulness": 0.85, "answer_relevancy": 0.80,
                  "context_precision": 0.70, "context_recall": 0.75}
        flag = "✓" if val >= target[metric] else "✗ BELOW TARGET"
        print(f"  {metric:<25} {val:.3f}  {flag}")

    return results_df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation.")
    parser.add_argument("--top-k", type=int, default=4, help="Retriever top_k")
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Optional output suffix (e.g., k6)",
    )
    args = parser.parse_args()

    run_evaluation(top_k=args.top_k, output_suffix=args.suffix)
    print("\n[A.2] Done. Next: run failure_analysis.py")
