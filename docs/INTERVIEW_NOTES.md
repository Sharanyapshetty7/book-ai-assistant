# Interview notes

## 60-second pitch
"I built a book assistant that answers questions from a PDF with page citations. It is a
RAG system: hybrid vector and keyword retrieval, a cross-encoder reranker, a LangGraph
workflow that rewrites follow-ups, retries weak searches and checks answers against the text,
and a small Gemini agent with tools for summaries and keyword search. It runs behind a
FastAPI backend with a Streamlit front end, and I evaluated retrieval with my own metrics and
RAGAS instead of trusting how it looked in demos."

## Decisions and the evidence for them
| Decision | Why | Measured |
|---|---|---|
| Hybrid search (vector + BM25) | Embeddings missed exact words such as "research" | Fixed a failing question on the real book |
| Cross-encoder reranker | The right page was found but ranked low | MRR 0.33 to 0.59 |
| Neighbour chunks (2) | Answers cross chunk and page edges | Evidence hit 0.33 to 0.67 |
| Keep chunk size 1000 | Tested 600 | 600 was worse (evidence 0.44, MRR 0.49) |
| One Chroma collection per book | Isolation and clean deletion | Tested with two books |
| Rewrite follow-ups only when history exists | Saves a Gemini call on the first question | Fewer calls on a small free quota |

## The story to tell
I first measured a baseline (page hit 0.56, evidence hit 0.33), looked at each failing
question in the PDF, found that some failures were page-boundary problems and some were
vocabulary mismatches, and fixed the first kind. I did not relabel questions after seeing
results. Two questions still fail, and I know why.

## Honest weaknesses (say these before they ask)
- Evaluation is small: 9 questions, one novel, RAGAS on 2 questions.
- Settings were tuned on the same questions I studied, so results may not generalise.
- Summaries are not fact-checked and sample long books.
- No authentication or scanned-PDF support; the vector store allows one writer.
- Docker files are written and statically checked, but I have not built the image.

## Likely questions
- **Why not just put the whole book in the prompt?** Cost, limits and quality; also citations
  need retrieval. A summary tool does sample large parts of the book.
- **How do you stop hallucinations?** The prompt restricts the model to the context, a second
  check tests whether the answer is supported, and an unsupported answer is replaced by a
  fallback. It tests support, not completeness.
- **How would you improve retrieval next?** Query expansion for vocabulary gaps, contextual
  chunk headers, and a larger, separate test set to avoid tuning on what I studied.
- **How would you deploy it?** The Docker setup is ready; it needs about a gigabyte or more
  of memory for the models, so small free tiers do not fit. Add authentication and a persistent
  volume first.
- **Why LangGraph?** Branching, a bounded retry loop and a verification step are easier to
  reason about, test and show as a graph than as nested function calls.
