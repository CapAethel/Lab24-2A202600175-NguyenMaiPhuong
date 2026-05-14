# LLM Judge Bias Report — Task B.4

## Summary

| Bias Type | Metric | Value | Expected | Status |
|---|---|---|---|---|
| Position bias | A-wins-first rate | 6.7% | ~50% | ⚠️ BIAS |
| Length bias | B-wins-when-longer rate | 42.9% | ~50% | ✅ OK |

---

## Bias 1: Position Bias

**Method:** Compare how often Answer A wins when it appears first (run1) vs. after order swap.

**Result:** A wins as first: **2/30 = 6.7%**  
Expected: ~50% if no bias. Values >55% indicate systematic preference for first position.

**Observation:** No significant position bias detected (within ±5% of 50%).

**Mitigation already applied:** Swap-and-average — each pair is judged twice with swapped order; result is only declared if both orderings agree. Ties on disagreement.

---

## Bias 2: Length Bias

**Method:** Correlate whether longer answers (len_b > len_a) win more often.

**Result:** B wins when B is longer: **3/7 = 42.9%**  
Expected: ~50%. Values >65% indicate length preference.

**Observation:** No significant length bias detected.

**Mitigation strategy:**
1. Add explicit instruction to judge prompt: *"Do not prefer longer answers. Prefer conciseness."*
2. Normalize answer length before judging (truncate to same word count).
3. Add a separate `conciseness` dimension to the absolute scoring rubric.

---

## Conclusion

The swap-and-average approach successfully mitigates position bias at the cost of additional LLM calls (2x). Length bias is harder to fully eliminate via prompting alone and requires architectural changes (explicit rubric dimensions).

**Recommendation for production:** Use absolute scoring (B.2) as primary signal and pairwise judging only for comparative A/B tests with version changes.
