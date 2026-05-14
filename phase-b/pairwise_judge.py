"""
Task B.1 — Pairwise Judge Pipeline with swap-and-average (position bias mitigation).
Compares baseline RAG vs improved RAG (top_k=6 variant) on 30 questions.
Outputs: pairwise_results.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from rag_pipeline import RAGPipeline

OUTPUT_DIR = Path(__file__).parent
TESTSET_PATH = Path(__file__).parent.parent / "phase-a" / "testset_v1.csv"

JUDGE_PROMPT = PromptTemplate.from_template(
    """You are an impartial evaluator. Compare two answers to the same question.

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Rate based on:
1. Factual accuracy (grounded in context)
2. Relevance to the question
3. Conciseness (no unnecessary padding)

Output JSON only (no markdown fences):
{{"winner": "A" or "B" or "tie", "reason": "one sentence"}}"""
)


def parse_judge_output(text: str) -> dict:
    """Robust JSON parsing with fallback."""
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except json.JSONDecodeError:
        # Try extracting winner keyword
        low = text.lower()
        if '"winner": "a"' in low or "winner: a" in low:
            return {"winner": "A", "reason": "extracted from text"}
        if '"winner": "b"' in low or "winner: b" in low:
            return {"winner": "B", "reason": "extracted from text"}
        return {"winner": "tie", "reason": "parse error"}


def pairwise_judge_with_swap(
    question: str,
    ans1: str,
    ans2: str,
    judge_llm: ChatOpenAI,
) -> tuple[str, str, str]:
    """
    Returns (final_winner, run1_winner, run2_winner).
    Runs comparison twice with swapped order to cancel position bias.
    """
    # Run 1: ans1 = A, ans2 = B
    prompt1 = JUDGE_PROMPT.format(question=question, answer_a=ans1, answer_b=ans2)
    r1 = parse_judge_output(judge_llm.invoke(prompt1).content)
    run1_winner = r1["winner"]  # in original mapping: A=ans1, B=ans2

    # Run 2: swap — ans2 = A, ans1 = B
    prompt2 = JUDGE_PROMPT.format(question=question, answer_a=ans2, answer_b=ans1)
    r2_raw = parse_judge_output(judge_llm.invoke(prompt2).content)
    # Flip winner back to original mapping (A=ans1, B=ans2)
    if r2_raw["winner"] == "A":
        run2_winner = "B"  # ans2 won when listed first → B in original
    elif r2_raw["winner"] == "B":
        run2_winner = "A"  # ans1 won when listed second → A in original
    else:
        run2_winner = "tie"

    # Aggregate: both agree → that winner; disagree → tie
    final = run1_winner if run1_winner == run2_winner else "tie"
    return final, run1_winner, run2_winner


def run_pairwise(n: int = 30):
    if not TESTSET_PATH.exists():
        print(f"[B.1] ERROR: {TESTSET_PATH} not found. Run phase-a/generate_testset.py first.")
        sys.exit(1)

    testset = pd.read_csv(TESTSET_PATH).head(n)
    question_col = "question" if "question" in testset.columns else "user_input"
    print(f"[B.1] Running pairwise judge on {len(testset)} questions...")

    judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    print("[B.1] Building baseline RAG (top_k=4)...")
    baseline = RAGPipeline(top_k=4)
    baseline.build_index()

    print("[B.1] Building improved RAG (top_k=6)...")
    improved = RAGPipeline(top_k=6)
    improved.build_index()

    records = []
    for i, row in testset.iterrows():
        question = str(row[question_col])
        print(f"  [{i+1}/{len(testset)}] {question[:60]}...")

        ans_baseline, _ = baseline.query(question)
        ans_improved, _ = improved.query(question)

        final, r1, r2 = pairwise_judge_with_swap(
            question, ans_baseline, ans_improved, judge_llm
        )
        records.append(
            {
                "question": question,
                "answer_a": ans_baseline,
                "answer_b": ans_improved,
                "run1_winner": r1,
                "run2_winner": r2,
                "winner_after_swap": final,
            }
        )

    df = pd.DataFrame(records)
    out_path = OUTPUT_DIR / "pairwise_results.csv"
    df.to_csv(out_path, index=False)
    print(f"[B.1] Saved {len(df)} rows → {out_path}")

    # Quick stats
    counts = df["winner_after_swap"].value_counts()
    print("\n=== Pairwise Results ===")
    print(counts.to_string())
    print(f"\nImproved RAG (B) wins: {counts.get('B', 0)}/{len(df)} = {counts.get('B', 0)/len(df):.0%}")

    return df


if __name__ == "__main__":
    run_pairwise()
    print("\n[B.1] Done. Next: run absolute_scorer.py")
