# Failure Cluster Analysis

## Bottom 10 Questions

| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |
|---|---|---|---|---|---|---|---|---|
| 1 | What is the significance of Mononoke-hime in fantasy narrati... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 2 | In the context of the media mix project involving Morisawa Y... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 3 | What role does Nozawa Masako play in a violent context withi... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 4 | What connection exists between Guilmon and the alien police ... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 5 | Who is Hirano Masato in the context of the cast, and what ro... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 6 | What roles did Nogami Yukana play in different casts, and ho... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 7 | Who is Sanpei Yuuko in the cast and what roles does she play... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 8 | What roles did Asou Miyoko play in the different Japanese pr... | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1 |
| 9 | What roles does Igarashi Rei play in both contexts provided,... | N/A | 0.00 | 0.00 | 0.25 | 0.00 | 0.06 | C1 |
| 10 | What role does Nozawa Masako play in the context of the Comi... | N/A | 0.00 | 0.00 | 0.00 | 0.25 | 0.06 | C1 |

## Clusters Identified

### Cluster C1: Retrieval Failure (low CP + CR)

**Pattern:** Questions where both Context Precision and Context Recall are low — retriever pulls wrong or insufficient chunks.

**Examples:**
- "What is the significance of Mononoke-hime in fantasy narratives?"
- "In the context of the media mix project involving Morisawa Yuu, how does the character Guilmon relat"
- "What role does Nozawa Masako play in a violent context within the cast of characters, and how does t"

**Root cause:** top_k=4 is insufficient for cross-document questions; embedding model may not capture domain-specific semantics.

**Proposed fix:**
1. Increase `top_k` from 4 → 6.
2. Add hybrid search (BM25 + dense vector).
3. Use domain-tuned embeddings (`text-embedding-3-large`).
