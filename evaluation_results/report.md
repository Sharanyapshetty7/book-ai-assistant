# RAG evaluation report

Run on 2026-12-18 with gemini-3.5-flash-lite, sentence-transformers/all-MiniLM-L6-v2, chunks 1000/200, mmr search, top-k 6, minimum similarity 0.25.

## Retrieval (no LLM calls)

| Run | Chunk size | Reranker | Neighbours | Page hit rate | Evidence hit rate | MRR | Chunks sent | Unanswerable |
|---|---|---|---|---|---|---|---|---|
| baseline | 1000 | False | 0 | 0.56 | 0.33 | 0.33 | 6.0 | 1/1 |
| chunks600 | 600 | True | 1 | 0.78 | 0.44 | 0.49 | 10.0 | 1/1 |
| full | 1000 | True | 1 | 0.78 | 0.44 | 0.61 | 9.9 | 1/1 |
| n2 | 1000 | True | 2 | 0.78 | 0.67 | 0.61 | 10.0 | 1/1 |
| rerank | 1000 | True | 0 | 0.67 | 0.33 | 0.59 | 6.0 | 1/1 |

## RAGAS averages

| Metric | Mean |
|---|---|
| Context Precision | not run |
| Context Recall | not run |
| Faithfulness | not run |
| Answer Relevance | not run |
| Answer Correctness | not run |

## Per question

| Question | Status | Context Precision | Context Recall | Faithfulness | Answer Relevance | Answer Correctness |
|---|---|---|---|---|---|---|
| What is Olive's research about? | not run | - | - | - | - | - |
| Who does Olive email to ask about joining his lab, and at which university? | not run | - | - | - | - | - |
| Why did Olive tell Anh she was on a date? | not run | - | - | - | - | - |
| Why does Adam agree to fake date Olive? | not run | - | - | - | - | - |
| Why is Adam considered a flight risk? | not run | - | - | - | - | - |
| What deadline do Olive and Adam set for the fake relationship, and why? | not run | - | - | - | - | - |
| Where was Adam born? | not run | - | - | - | - | - |
| Which drink does Adam dislike? | not run | - | - | - | - | - |
| What does Olive order for herself and for Adam at the coffee shop on the second fake-dating Wednesday? | not run | - | - | - | - | - |
| Who won the 2011 Cricket World Cup? | not run | n/a | n/a | n/a | n/a | n/a |

A dash means that metric has not been run or failed. Small samples are noisy: compare changes, not single numbers.