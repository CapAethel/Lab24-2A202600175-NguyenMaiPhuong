"""
Task B.3 — Cohen's Kappa Analysis (standalone script).
Run AFTER filling in phase-b/human_labels.csv.

Usage:
    python kappa_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

OUTPUT_DIR = Path(__file__).parent
HUMAN_PATH = OUTPUT_DIR / "human_labels.csv"
PAIRWISE_PATH = OUTPUT_DIR / "pairwise_results.csv"


def run():
    if not HUMAN_PATH.exists():
        print(f"[B.3] ERROR: {HUMAN_PATH} not found.")
        print("      Run absolute_scorer.py first to generate the template,")
        print("      then fill in 'human_winner' column for the 10 rows.")
        return

    human_df = pd.read_csv(HUMAN_PATH)
    pairwise_df = pd.read_csv(PAIRWISE_PATH).head(10).reset_index(drop=True)

    # Validate
    if "human_winner" not in human_df.columns:
        print("[B.3] ERROR: 'human_winner' column missing from human_labels.csv")
        return

    human_labels = (
        human_df["human_winner"].fillna("").astype(str).str.lower().str.strip().tolist()
    )
    judge_labels = (
        pairwise_df["winner_after_swap"].fillna("").astype(str).str.lower().str.strip().tolist()
    )

    missing = [i for i, h in enumerate(human_labels) if not str(h).strip() or str(h) == "nan"]
    if missing:
        print(f"[B.3] WARN: Rows {[i+1 for i in missing]} are empty. Fill them in first.")
        return

    kappa = cohen_kappa_score(human_labels, judge_labels)

    labels = sorted(set(human_labels + judge_labels))
    cm = confusion_matrix(human_labels, judge_labels, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"Human:{l}" for l in labels], columns=[f"Judge:{l}" for l in labels])

    print("\n=== Cohen's Kappa Analysis ===\n")
    print(f"  Kappa value: {kappa:.4f}")

    if kappa < 0:
        level, meaning = "< 0", "WORSE than chance — judge is systematically wrong ❌"
    elif kappa < 0.20:
        level, meaning = "0–0.20", "Slight agreement — not reliable ❌"
    elif kappa < 0.40:
        level, meaning = "0.20–0.40", "Fair agreement — needs improvement ⚠️"
    elif kappa < 0.60:
        level, meaning = "0.40–0.60", "Moderate — usable for monitoring ⚠️"
    elif kappa < 0.80:
        level, meaning = "0.60–0.80", "Substantial — production-ready ✓"
    else:
        level, meaning = "0.80–1.00", "Almost perfect agreement ✓✓"

    print(f"  Range:       {level}")
    print(f"  Meaning:     {meaning}")

    print("\n--- Confusion Matrix (rows=Human, cols=Judge) ---")
    print(cm_df.to_string())

    # Agreement breakdown
    agree = sum(h == j for h, j in zip(human_labels, judge_labels))
    print(f"\n  Raw agreement: {agree}/10 = {agree/10:.0%}")

    if kappa < 0.6:
        print("\n--- Root Cause Analysis (kappa < 0.6) ---")
        # Find disagreements
        disagreements = [(i+1, h, j) for i, (h, j) in enumerate(zip(human_labels, judge_labels)) if h != j]
        print(f"\n  Disagreements ({len(disagreements)} cases):")
        for qid, h, j in disagreements:
            print(f"    Q{qid}: Human={h.upper()}, Judge={j.upper()}")
        print()
        # Likely causes
        judge_tie_rate = judge_labels.count("tie") / len(judge_labels)
        human_tie_rate = human_labels.count("tie") / len(human_labels)
        print(f"  Judge tie rate: {judge_tie_rate:.0%}  vs  Human tie rate: {human_tie_rate:.0%}")
        if judge_tie_rate > human_tie_rate + 0.2:
            print("  → Judge may be over-cautious (too many ties)")
        if human_tie_rate > judge_tie_rate + 0.2:
            print("  → Human may be over-cautious (too many ties)")
        print("\n  Recommended actions:")
        print("  1. Re-read judging prompt — verify rubric criteria are clear")
        print("  2. Check for length bias: judge may prefer longer answer systematically")
        print("  3. Label 10 more pairs to increase sample size")


if __name__ == "__main__":
    run()
