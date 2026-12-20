# Book AI Assistant

Upload a PDF book and chat with it. A retrieval-augmented generation (RAG) system built with
LangChain, LangGraph, Gemini, ChromaDB, FastAPI and Streamlit, with a measured evaluation
of what works and what does not.

> The repository does not include any book. Bring your own PDF. The evaluation set in
> `app/evaluation/dataset.py` was written for one specific novel; replace it for yours.

## What it does

- **Chat with a book**: answers cite page numbers, with the supporting passages shown.
- **Follow-up questions**: "What are its applications?" is rewritten into a standalone search.
- **Summaries**: whole book, one chapter (detected from headings) or a page range.
- **Agent with tools**: Gemini picks `search_book`, `summarize`, `keyword_search` or `document_info`.
- **Grounding check**: an answer not supported by the retrieved text is replaced by a fallback.
- **REST API** with Swagger docs, plus a Streamlit interface that uses only that API.
- **Evaluation pipeline**: retrieval metrics (no LLM calls) and RAGAS scores, with resumable runs.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI -->|HTTP| API[FastAPI backend]
    API --> RAG[RAG workflow and agent]
    RAG --> VS[("ChromaDB: one collection per book")]
    RAG --> EMB["MiniLM embeddings and cross-encoder reranker"]
    RAG --> LLM[Gemini API]
```

### One question, step by step

```mermaid
flowchart TD
    Q[Question and chat history] --> R{Agent mode}
    R -->|on| T[choose tool]
    T --> S[search_book]
    T --> SU[summarize]
    T --> K[keyword_search]
    T --> I[document_info]
    R -->|off| A
    S --> A[analyze]
    A -->|has history| W[rewrite follow-up]
    A -->|first question| RT[retrieve]
    W --> RT
    RT --> C{relevant chunks}
    C -->|none, retry once| RF[refine query]
    RF --> RT
    C -->|found| G[generate answer]
    G -->|not found, retry once| RF
    G --> V[grounding check]
    V --> F[answer and sources]
    C -->|none, no retries left| F
```

### Retrieval

1. Vector search (MMR) and BM25 keyword search run side by side.
2. Results are merged by reciprocal rank fusion and de-duplicated.
3. A cross-encoder reranks the 30 best candidates and the top 6 are kept.
4. The chunks next to the top 3 are added (answers often cross a chunk or page edge), up to 10 in total.

## Results

Measured on 9 answerable questions about one novel (plus 1 unanswerable). Retrieval runs use
no LLM calls. "Evidence hit" means a retrieved chunk contains a short phrase that proves the
answer; "page hit" only needs a chunk from the right page.

| Run | Chunk size | Reranker | Neighbours | Page hit | Evidence hit | MRR | Chunks sent |
|---|---|---|---|---|---|---|---|
| Baseline | 1000 | off | 0 | 0.56 | 0.33 | 0.33 | 6.0 |
| + reranker | 1000 | on | 0 | 0.67 | 0.33 | 0.59 | 6.0 |
| + 1 neighbour | 1000 | on | 1 | 0.78 | 0.44 | 0.61 | 9.9 |
| **+ 2 neighbours (default)** | 1000 | on | 2 | 0.78 | **0.67** | 0.61 | 10.0 |
| Smaller chunks | 600 | on | 1 | 0.78 | 0.44 | 0.49 | 10.0 |

Smaller chunks were worse, so chunk size stays at 1000. The unanswerable question was
correctly refused in every run.

RAGAS scores from the first run (answers generated with the baseline retrieval, only 2
questions scored, not yet re-run): context precision 0.17, context recall 0.50,
faithfulness 1.00, answer relevance 0.81, answer correctness 0.45.

**Read these carefully.** Nine questions is a small sample (one question moves a rate by
0.11), and the retrieval settings were chosen after studying these same questions, so the
numbers show what helped on this book, not a general result. See [Limitations](#limitations).

## Quick start

Needs Python 3.12 or newer and a Gemini API key.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # Windows: copy .env.example .env  (then add your key)
```

Run the API and the interface in two terminals:

```bash
uvicorn app.backend.main:app --port 8000      # docs: http://127.0.0.1:8000/docs
streamlit run app/frontend/streamlit_app.py   # app:  http://localhost:8501
```

Run the tests: `python -m pytest -q`

### Docker

```bash
cp .env.example .env              # add GOOGLE_API_KEY
docker compose up --build
```

The Docker files are included and pass static checks, but the image has not been built on
the author's machine yet. Treat them as untested until you build them.

## API

| Endpoint | Purpose |
|---|---|
| `POST /upload` | Upload a PDF and get a document ID (201 new, 200 already uploaded) |
| `POST /chat` | Ask a question about one document; earlier turns go in `history` |
| `POST /summarize` | Summarise the whole book, a chapter or a page range |
| `GET /documents` | List documents |
| `GET /documents/{id}` | Document details |
| `GET /documents/{id}/chapters` | Detected chapter headings |
| `DELETE /documents/{id}` | Delete a document and its vectors |
| `GET /health` | Liveness check |

Each document has its own Chroma collection, so books never mix. Uploading the same file
twice adds nothing. Errors return clear codes (413, 415, 422, 429 for Gemini rate limits).

## Evaluate it yourself

```bash
python -m app.evaluation.evaluate retrieval --pdf "book.pdf" --tag baseline --rerank off --neighbors 0
python -m app.evaluation.evaluate retrieval --pdf "book.pdf" --tag full
python -m app.evaluation.evaluate generate  --pdf "book.pdf" --limit 3
python -m app.evaluation.evaluate score --limit 2
python -m app.evaluation.evaluate report
```

Each step saves its results in `evaluation_results/` and resumes where it stopped, so a
rate limit never loses work. The report shows only what was measured.

## Project layout

```
app/
  backend/      FastAPI: routes, schemas, services
  frontend/     Streamlit app, API client, helpers
  rag/          processing, vector store, retrieval, graph, agent, tools
  evaluation/   dataset and evaluation pipeline
tests/          111 tests
docs/           demo script and interview notes
```

## Testing

111 automated tests with 92% line coverage. They cover document processing, text splitting,
retrieval, every API endpoint, error handling, the LangGraph workflow, the agent tools and
the Streamlit interface (running against the real API code). The tests use fake embeddings
and a fake LLM, so they prove the logic, not the quality of real model answers. Quality is
what the evaluation above measures.

## Limitations

- **Small evaluation.** 9 questions on one novel; RAGAS was scored on only 2 of them.
- **Some questions still fail.** Questions worded very differently from the book's text
  (for example "what does she order" against "I'll have...") are not found reliably.
- **Summaries are not fact-checked.** Long books are sampled, so details can be missed or
  slightly embellished. Spot-check them.
- **Answers can be incomplete.** The grounding check tests support, not completeness.
- **Free Gemini limits.** The free tier allowed only about 20 requests per day on one model, so
  evaluation was run in small batches.
- **Not production-ready.** No authentication, one API process (the vector database is not
  safe for several writers), no OCR for scanned PDFs, and files are limited to 25 MB.
- **Docker not verified** on the author's machine.

## Tech stack

Python 3.12, LangChain Core, LangGraph, Google Gemini, sentence-transformers (all-MiniLM-L6-v2
and a cross-encoder reranker), ChromaDB, FastAPI, Pydantic, Streamlit, RAGAS, pytest, Docker.

## Documents

- [Demo script](docs/DEMO.md)
- [Interview notes](docs/INTERVIEW_NOTES.md)
