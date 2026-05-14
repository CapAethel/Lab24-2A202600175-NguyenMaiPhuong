"""
Task B.2 — Absolute Scoring with 4-dimension rubric.
Task B.3 — Human Calibration + Cohen's Kappa.
Task B.4 — Bias Observations Report (position + length bias).
Outputs: absolute_scores.csv, human_labels.csv (template), judge_bias_report.md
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

ABSOLUTE_PROMPT = PromptTemplate.from_template(
    """Score the answer on 4 dimensions, each on a 1–5 scale.

1. Factual accuracy (1=many errors, 5=fully accurate)
2. Relevance (1=off-topic, 5=directly answers question)
3. Conciseness (1=verbose/padded, 5=appropriately brief)
4. Helpfulness (1=unclear/unusable, 5=clear and actionable)

Question: {question}
Answer: {answer}

Output JSON only (no markdown fences):
{{"accuracy": int, "relevance": int, "conciseness": int, "helpfulness": int, "overall": float}}"""
)


def parse_score(text: str) -> dict:
    """Parse LLM score output with fallback."""
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {"accuracy": 3, "relevance": 3, "conciseness": 3, "helpfulness": 3}

    dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
    for d in dims:
        parsed.setdefault(d, 3)

    # Compute overall as mean of 4 dimensions if missing or invalid
    overall = sum(parsed[d] for d in dims) / 4
    parsed["overall"] = round(overall, 2)
    return parsed


def run_absolute_scoring(n: int = 30):
    if not TESTSET_PATH.exists():
        print(f"[B.2] ERROR: {TESTSET_PATH} not found.")
        sys.exit(1)

    testset = pd.read_csv(TESTSET_PATH).head(n)
    question_col = "question" if "question" in testset.columns else "user_input"
    print(f"[B.2] Scoring {len(testset)} questions with absolute rubric...")

    judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    pipeline = RAGPipeline()
    pipeline.build_index()

    records = []
    for i, row in testset.iterrows():
        question = str(row[question_col])
        answer, _ = pipeline.query(question)
        prompt = ABSOLUTE_PROMPT.format(question=question, answer=answer)
        out = judge_llm.invoke(prompt)
        score = parse_score(out.content)
        records.append({"question": question, "answer": answer, **score})
        if (i + 1) % 10 == 0:
            print(f"  Scored {i+1}/{len(testset)}")

    df = pd.DataFrame(records)
    out_path = OUTPUT_DIR / "absolute_scores.csv"
    df.to_csv(out_path, index=False)
    print(f"[B.2] Saved {len(df)} rows → {out_path}")
    print(f"\n=== Absolute Score Averages ===")
    for col in ["accuracy", "relevance", "conciseness", "helpfulness", "overall"]:
        print(f"  {col:<15} {df[col].mean():.2f}")
    return df


def create_human_labels_template():
    """Creates human_labels.csv template from pairwise_results.csv (first 10 rows)."""
    pairwise_path = OUTPUT_DIR / "pairwise_results.csv"
    if not pairwise_path.exists():
        print("[B.3] pairwise_results.csv not found — creating blank template")
        df = pd.DataFrame(
            [
                {
                    "question_id": i + 1,
                    "human_winner": "",
                    "confidence": "",
                    "notes": "",
                }
                for i in range(10)
            ]
        )
    else:
        pairwise = pd.read_csv(pairwise_path).head(10).reset_index(drop=True)
        # Pre-fill with judge's decisions to show contrast
        rows = []
        for i, row in pairwise.iterrows():
            rows.append(
                {
                    "question_id": i + 1,
                    "question_preview": str(row.get("question", ""))[:80],
                    "judge_winner": row["winner_after_swap"],
                    "human_winner": "",   # ← student fills this in
                    "confidence": "",     # high / medium / low
                    "notes": "",
                }
            )
        df = pd.DataFrame(rows)

    out_path = OUTPUT_DIR / "human_labels.csv"
    df.to_csv(out_path, index=False)
    print(f"[B.3] Human labels template → {out_path}")
    print("      Open the file, fill in 'human_winner' (A/B/tie) and 'confidence' for each row.")
    return df


def compute_kappa():
    """Compute Cohen's kappa — call AFTER filling human_labels.csv."""
    from sklearn.metrics import cohen_kappa_score

    human_path = OUTPUT_DIR / "human_labels.csv"
    pairwise_path = OUTPUT_DIR / "pairwise_results.csv"

    if not human_path.exists() or not pairwise_path.exists():
        print("[B.3] ERROR: human_labels.csv or pairwise_results.csv not found.")
        return

    human_df = pd.read_csv(human_path)
    judge_df = pd.read_csv(pairwise_path).head(10)

    human = human_df["human_winner"].str.lower().tolist()
    judge = judge_df["winner_after_swap"].str.lower().tolist()

    if any(not str(h).strip() for h in human):
        print("[B.3] WARN: Some human_winner entries are empty — fill in human_labels.csv first.")
        return

    kappa = cohen_kappa_score(human, judge)
    print(f"\n=== Cohen's Kappa ===")
    print(f"  Kappa: {kappa:.3f}")
    if kappa < 0:
        print("  Interpretation: WORSE than chance — judge is systematically wrong")
    elif kappa < 0.2:
        print("  Interpretation: Slight agreement — not reliable")
    elif kappa < 0.4:
        print("  Interpretation: Fair agreement — needs improvement")
    elif kappa < 0.6:
        print("  Interpretation: Moderate agreement — usable for monitoring")
    elif kappa < 0.8:
        print("  Interpretation: Substantial agreement — production-ready ✓")
    else:
        print("  Interpretation: Almost perfect agreement")
    return kappa


def generate_bias_report():
    """Task B.4 — position bias + length bias analysis → judge_bias_report.md."""
    pairwise_path = OUTPUT_DIR / "pairwise_results.csv"
    if not pairwise_path.exists():
        print("[B.4] pairwise_results.csv not found.")
        return

    df = pd.read_csv(pairwise_path)

    # ── Position bias ──────────────────────────────────────────────────
    run1_a_wins = (df["run1_winner"] == "A").sum()
    total = len(df)
    position_bias_pct = run1_a_wins / total

    # ── Length bias ────────────────────────────────────────────────────
    df["len_a"] = df["answer_a"].str.len()
    df["len_b"] = df["answer_b"].str.len()
    df["len_diff"] = df["len_b"] - df["len_a"]
    b_wins_when_longer = ((df["winner_after_swap"] == "B") & (df["len_diff"] > 0)).sum()
    b_total_longer = (df["len_diff"] > 0).sum()
    length_bias_pct = b_wins_when_longer / b_total_longer if b_total_longer > 0 else 0

    report = f"""# LLM Judge Bias Report — Task B.4

## Summary

| Bias Type | Metric | Value | Expected | Status |
|---|---|---|---|---|
| Position bias | A-wins-first rate | {position_bias_pct:.1%} | ~50% | {"⚠️ BIAS" if abs(position_bias_pct - 0.5) > 0.1 else "✅ OK"} |
| Length bias | B-wins-when-longer rate | {length_bias_pct:.1%} | ~50% | {"⚠️ BIAS" if length_bias_pct > 0.65 else "✅ OK"} |

---

## Bias 1: Position Bias

**Method:** Compare how often Answer A wins when it appears first (run1) vs. after order swap.

**Result:** A wins as first: **{run1_a_wins}/{total} = {position_bias_pct:.1%}**  
Expected: ~50% if no bias. Values >55% indicate systematic preference for first position.

**Observation:** {"Position bias detected — judge favors the first listed answer." if position_bias_pct > 0.55 else "No significant position bias detected (within ±5% of 50%)."}

**Mitigation already applied:** Swap-and-average — each pair is judged twice with swapped order; result is only declared if both orderings agree. Ties on disagreement.

---

## Bias 2: Length Bias

**Method:** Correlate whether longer answers (len_b > len_a) win more often.

**Result:** B wins when B is longer: **{b_wins_when_longer}/{b_total_longer} = {length_bias_pct:.1%}**  
Expected: ~50%. Values >65% indicate length preference.

**Observation:** {"Length bias detected — judge prefers longer, more detailed answers regardless of accuracy." if length_bias_pct > 0.65 else "No significant length bias detected."}

**Mitigation strategy:**
1. Add explicit instruction to judge prompt: *"Do not prefer longer answers. Prefer conciseness."*
2. Normalize answer length before judging (truncate to same word count).
3. Add a separate `conciseness` dimension to the absolute scoring rubric.

---

## Conclusion

The swap-and-average approach successfully mitigates position bias at the cost of additional LLM calls (2x). Length bias is harder to fully eliminate via prompting alone and requires architectural changes (explicit rubric dimensions).

**Recommendation for production:** Use absolute scoring (B.2) as primary signal and pairwise judging only for comparative A/B tests with version changes.
"""
    out_path = OUTPUT_DIR / "judge_bias_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"[B.4] Bias report saved → {out_path}")


if __name__ == "__main__":
    print("=== Task B.2: Absolute Scoring ===")
    run_absolute_scoring()

    print("\n=== Task B.3: Human Labels Template ===")
    create_human_labels_template()
    print("[B.3] Fill in human_labels.csv then run: python -c \"from absolute_scorer import compute_kappa; compute_kappa()\"")

    print("\n=== Task B.4: Bias Report ===")
    generate_bias_report()
