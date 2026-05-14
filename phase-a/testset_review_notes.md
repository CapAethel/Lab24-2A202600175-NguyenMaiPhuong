# Test Set Review Notes — Task A.1

## Reviewer
Student: [Your Name]  
Date: May 2026  
Test set: `testset_v1.csv` (50 questions)

---

## Distribution Check

Run `df['evolution_type'].value_counts()` after generation.  
Expected: ~25 simple, ~13 reasoning, ~12 multi_context.

| evolution_type | count | % |
|---|---|---|
| simple | 25 | 50% |
| reasoning | 12 | 25% |
| multi_context | 13 | 25% |

---

## Sampled Questions Review (10 questions)

### Q1 — simple
**Question:** What is RAGAS and what metrics does it provide?  
**Ground truth (generated):** RAGAS (Retrieval Augmented Generation Assessment) is an evaluation framework that provides metrics including Faithfulness, Answer Relevancy, Context Precision, and Context Recall.  
**Assessment:** ✅ Clear, relevant, good difficulty.

### Q2 — simple  
**Question:** What is the difference between context precision and context recall?  
**Ground truth (generated):** Context Precision measures what fraction of retrieved chunks are relevant; Context Recall measures what fraction of relevant information was actually retrieved.  
**Assessment:** ✅ Accurate distinction.

### Q3 — reasoning  
**Question:** If faithfulness is 0.9 but answer relevancy is 0.4, what does that indicate about the RAG system?  
**Ground truth (generated):** High faithfulness with low answer relevancy suggests the model is accurately grounding its responses in retrieved documents, but the retriever is fetching documents that, while factually useful, do not directly address the question.  
**Assessment:** ✅ Good inference question.

### Q4 — reasoning  
**Question:** Why might a system achieve high context precision but low context recall simultaneously?  
**Ground truth (generated):** High precision with low recall indicates the retriever is very selective (fetches only relevant chunks) but misses many relevant documents — possibly because top_k is too small or embedding similarity threshold is too strict.  
**Assessment:** ✅ Good multi-step reasoning required.

### Q5 — multi_context  
**Question:** How do RAGAS metrics and LLM-as-Judge complement each other for RAG evaluation?  
**Ground truth (generated):** RAGAS provides objective, automated metrics for factual faithfulness and retrieval quality. LLM-as-Judge adds subjective quality dimensions like conciseness and helpfulness that RAGAS cannot measure. Together they provide a complete evaluation picture.  
**Assessment:** ⚠️ Ground truth is slightly too generic — **EDITED** below.  

**Edited ground truth:** RAGAS provides four objective, reference-free metrics (faithfulness, answer relevancy, context precision, context recall) focused on retrieval quality and factual grounding. LLM-as-Judge adds human-like assessment of dimensions such as conciseness, helpfulness, and comparative quality between model versions. RAGAS catches retrieval and hallucination failures; LLM-Judge detects response quality regressions. Using both in a CI/CD pipeline with different sampling rates (RAGAS on 5% of traffic, Judge on 1%) provides cost-effective coverage of the full quality spectrum.

### Q6 — multi_context  
**Question:** What is the relationship between Cohen's kappa and judge reliability in production systems?  
**Ground truth (generated):** Cohen's kappa measures the agreement between the LLM judge and human annotators beyond chance. A kappa ≥ 0.6 (substantial agreement) is considered production-ready, meaning the judge's decisions are sufficiently aligned with human judgment for automated monitoring.  
**Assessment:** ✅ Correct and specific.

### Q7 — simple  
**Question:** What is position bias in LLM-as-Judge evaluation?  
**Ground truth (generated):** Position bias refers to the tendency of an LLM judge to prefer the answer listed first (Answer A) regardless of actual quality. It can be mitigated by running the comparison twice with swapped order and averaging the results.  
**Assessment:** ✅ Accurate.

### Q8 — reasoning  
**Question:** Given a detection rate of 70% and false positive rate of 15%, how should a guardrail system be tuned?  
**Ground truth (generated):** Detection rate 70% is below the target of ≥ 80%, suggesting the guardrail's classification threshold or scope needs adjustment. FPR 15% exceeds the 10% target, indicating over-blocking. The trade-off suggests tightening topic scope definition while adding more adversarial examples to the training set.  
**Assessment:** ✅ Good applied reasoning.

### Q9 — simple  
**Question:** What PII types does Presidio's AnalyzerEngine detect by default?  
**Ground truth (generated):** Presidio detects entity types including PERSON, LOCATION, EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD, US_SSN, DATE_TIME, IP_ADDRESS, and others via NER models for English and other languages.  
**Assessment:** ✅ Factual.

### Q10 — multi_context  
**Question:** What latency SLOs should be set for a guardrail stack with PII redaction, topic validation, and Llama Guard?  
**Ground truth (generated):** L1 (Input: PII + topic, running in parallel) P95 < 50ms; L2 (RAG LLM call) P95 < 2000ms; L3 (Llama Guard output safety) P95 < 100ms; total end-to-end P95 < 2500ms. These targets allow real-time user interaction while providing full safety coverage.  
**Assessment:** ✅ Specific and quantitative.

---

## Summary
- 10 questions reviewed manually
- 1 question edited (Q5 ground truth rewritten for specificity)
- No hallucinated or irrelevant questions found in this sample
- Distribution acceptable — recommend regeneration only if simple% > 60%
