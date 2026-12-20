"""Evaluation pipeline. Run from the project root:

    python -m app.evaluation.evaluate retrieval --pdf book.pdf   (no LLM calls)
    python -m app.evaluation.evaluate generate  --pdf book.pdf --limit 3
    python -m app.evaluation.evaluate score --limit 2
    python -m app.evaluation.evaluate report

Every step saves its results in evaluation_results/ and skips work already done,
so a rate limit never loses progress. The report shows only measured values.
"""
import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from app import config
from app.evaluation.dataset import DATASET, EvalItem
from app.rag import chains, embeddings, graph, ingest, retriever

RESULTS = Path("evaluation_results")
METRICS = {   # short name -> (RAGAS column, report label)
    "precision": ("llm_context_precision_with_reference", "Context Precision"),
    "recall": ("context_recall", "Context Recall"),
    "faithfulness": ("faithfulness", "Faithfulness"),
    "relevancy": ("answer_relevancy", "Answer Relevance"),
    "correctness": ("answer_correctness", "Answer Correctness"),
}


def load(name: str, default):
    path = RESULTS / name
    return json.loads(path.read_text("utf-8")) if path.exists() else default


def save(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")


def settings() -> dict:
    return {"date": str(date.today()), "llm": config.GEMINI_MODEL,
            "embeddings": config.EMBEDDING_MODEL, "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP, "search_type": config.SEARCH_TYPE,
            "top_k": config.TOP_K, "min_similarity": config.MIN_SIMILARITY,
            "rerank": config.RERANK, "neighbors": config.NEIGHBORS}


def retrieval_options() -> dict:
    return {"search_type": config.SEARCH_TYPE, "k": config.TOP_K,
            "min_similarity": config.MIN_SIMILARITY}


# ---- 1. retrieval (free) --------------------------------------------------------

def normalise(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").replace("“", '"').replace("”", '"').split())


def evaluate_retrieval(store, dataset: list[EvalItem]) -> dict:
    rows = []
    for item in dataset:
        docs = retriever.retrieve(store, item.question, **retrieval_options())
        pages = [d.metadata["page"] + 1 for d in docs]
        row = {"id": item.id, "retrieved_pages": pages, "returned": len(docs)}
        if item.answerable:
            rank = next((i + 1 for i, p in enumerate(pages) if p in item.pages), None)
            row |= {"hit": rank is not None, "rank": rank}
            if item.evidence:     # stricter: the retrieved text itself must hold the evidence
                text = " ".join(normalise(d.page_content) for d in docs)
                row["evidence_hit"] = any(p in text for p in item.evidence)
        else:
            row["correctly_empty"] = not docs
        rows.append(row)
    answerable = [r for r in rows if "hit" in r]
    summary = {
        "questions": len(answerable),
        "avg_chunks": sum(r["returned"] for r in answerable) / max(len(answerable), 1),
        "hit_rate": sum(r["hit"] for r in answerable) / max(len(answerable), 1),
        "mrr": sum(1 / r["rank"] for r in answerable if r["rank"]) / max(len(answerable), 1),
    }
    checked = [r for r in answerable if "evidence_hit" in r]
    if checked:
        summary["evidence_hit_rate"] = sum(r["evidence_hit"] for r in checked) / len(checked)
    empty = [r for r in rows if "correctly_empty" in r]
    if empty:
        summary["unanswerable_correct"] = f"{sum(r['correctly_empty'] for r in empty)}/{len(empty)}"
    return {"settings": settings(), "summary": summary, "rows": rows}


# ---- 2. generate answers --------------------------------------------------------

def generate(store, get_llm, dataset: list[EvalItem], limit: int | None = None) -> dict:
    answers = load("answers.json", {"settings": settings(), "items": {}})
    todo = [i for i in dataset if i.id not in answers["items"]][:limit]
    previous, config.GROUNDING_CHECK = config.GROUNDING_CHECK, False   # saves calls
    try:
        for item in todo:
            try:
                result = graph.ask(store, get_llm, [], item.question, **retrieval_options())
            except Exception as e:
                if chains.is_rate_limit(e):
                    print("Rate limit reached. Progress is saved; run again later.")
                    break
                raise
            answers["items"][item.id] = {
                "answer": result["answer"], "status": result["status"],
                "contexts": [d.page_content for d in result["docs"]],
                "pages": [d.metadata["page"] + 1 for d in result["docs"]],
                "steps": result["steps"],
            }
            save("answers.json", answers)
            print(f"answered: {item.id} ({result['status']})")
    finally:
        config.GROUNDING_CHECK = previous
    return answers


# ---- 3. RAGAS scores ------------------------------------------------------------

class CallCounter(BaseCallbackHandler):
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1

    def on_llm_start(self, *args, **kwargs):
        self.calls += 1


def build_metrics(names: list[str], strictness: int = 1) -> list:
    from ragas.metrics import (AnswerCorrectness, Faithfulness,
                               LLMContextPrecisionWithReference, LLMContextRecall,
                               ResponseRelevancy)
    factory = {"precision": LLMContextPrecisionWithReference, "recall": LLMContextRecall,
               "faithfulness": Faithfulness, "correctness": AnswerCorrectness,
               "relevancy": lambda: ResponseRelevancy(strictness=strictness)}
    return [factory[n]() for n in names]


def run_ragas(sample: dict, names: list[str], llm, embedding_model, strictness: int) -> dict:
    """Score one question. Returns {ragas column: value}; NaN means the call failed."""
    import warnings
    warnings.filterwarnings("ignore")
    from ragas import EvaluationDataset, RunConfig, evaluate
    data = EvaluationDataset.from_list([sample])
    result = evaluate(data, build_metrics(names, strictness), llm=llm,
                      embeddings=embedding_model, show_progress=False,
                      run_config=RunConfig(max_workers=1, max_retries=3, timeout=180))
    row = result.to_pandas().iloc[0].to_dict()
    return {METRICS[n][0]: row.get(METRICS[n][0], math.nan) for n in names}


def score(dataset: list[EvalItem], names: list[str], limit: int | None = None,
          strictness: int = 1, llm=None, embedding_model=None) -> dict:
    answers = load("answers.json", {"items": {}})["items"]
    scores = load("scores.json", {"settings": settings(), "items": {}})
    llm = llm or chains.get_llm()
    embedding_model = embedding_model or embeddings.get_embeddings()
    counter = CallCounter()
    llm.callbacks = [counter]
    done = 0
    for item in dataset:
        saved = scores["items"].setdefault(item.id, {})
        missing = [n for n in names if METRICS[n][0] not in saved]
        if not item.answerable or item.id not in answers or not missing:
            continue
        if limit is not None and done >= limit:
            break
        answer = answers[item.id]
        sample = {"user_input": item.question, "response": answer["answer"],
                  "reference": item.reference, "retrieved_contexts": answer["contexts"]}
        values = run_ragas(sample, missing, llm, embedding_model, strictness)
        good = {k: float(v) for k, v in values.items() if not math.isnan(v)}
        saved.update(good)            # failed metrics are not saved, so they rerun
        save("scores.json", scores)
        print(f"scored {item.id}: {len(good)}/{len(missing)} metrics")
        done += 1
        if not good:
            print("Every metric failed, probably the rate limit. Stopping; run again later.")
            break
    print(f"Judge LLM calls this run: {counter.calls}")
    return scores


# ---- 4. report ------------------------------------------------------------------

def mean(values: list[float]) -> str:
    return f"{sum(values) / len(values):.2f} (n={len(values)})" if values else "not run"


def build_report(dataset: list[EvalItem], retrievals: dict, answers: dict, scores: dict) -> str:
    first = next(iter(retrievals.values()), {})
    meta = answers.get("settings") or first.get("settings") or settings()
    lines = ["# RAG evaluation report", "",
             f"Run on {meta['date']} with {meta['llm']}, {meta['embeddings']}, "
             f"chunks {meta['chunk_size']}/{meta['chunk_overlap']}, {meta['search_type']} "
             f"search, top-k {meta['top_k']}, minimum similarity {meta['min_similarity']}.", ""]
    if retrievals:
        lines += ["## Retrieval (no LLM calls)", "",
                  "| Run | Chunk size | Reranker | Neighbours | Page hit rate | Evidence hit rate | MRR | Chunks sent | Unanswerable |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for tag, run in retrievals.items():
            s, st = run["summary"], run.get("settings", {})
            evidence = f"{s['evidence_hit_rate']:.2f}" if "evidence_hit_rate" in s else "-"
            lines.append(
                f"| {tag} | {st.get('chunk_size', '?')} | {st.get('rerank', '?')} | "
                f"{st.get('neighbors', '?')} | "
                f"{s['hit_rate']:.2f} | {evidence} | {s['mrr']:.2f} | "
                f"{s.get('avg_chunks', 0):.1f} | {s.get('unanswerable_correct', '-')} |")
        lines.append("")
    items = scores.get("items", {})
    lines += ["## RAGAS averages", "", "| Metric | Mean |", "|---|---|"]
    for key, (column, label) in METRICS.items():
        values = [v[column] for v in items.values() if column in v]
        lines.append(f"| {label} | {mean(values)} |")
    lines += ["", "## Per question", "",
              "| Question | Status | " + " | ".join(m[1] for m in METRICS.values()) + " |",
              "|---|---|" + "---|" * len(METRICS)]
    for item in dataset:
        answer = answers.get("items", {}).get(item.id)
        status = answer["status"] if answer else "not run"
        if not item.answerable:
            ok = "refused correctly" if status == "not_found" else status
            lines.append(f"| {item.question} | {ok} |" + " n/a |" * len(METRICS))
            continue
        cells = [f"{items[item.id][c]:.2f}" if c in items.get(item.id, {}) else "-"
                 for c, _ in METRICS.values()]
        lines.append(f"| {item.question} | {status} | " + " | ".join(cells) + " |")
    lines += ["", "A dash means that metric has not been run or failed. "
              "Small samples are noisy: compare changes, not single numbers."]
    return "\n".join(lines)


# ---- command line ---------------------------------------------------------------

def open_book(pdf: str):
    path = Path(pdf)
    store, info = ingest.ingest_pdf(
        path.read_bytes(), path.name, embeddings.get_embeddings(),
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    print(f"Book ready: {info}")
    return store


def main(argv=None):
    RESULTS.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["retrieval", "generate", "score", "report"])
    parser.add_argument("--pdf")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tag", default="current", help="name for this retrieval run")
    parser.add_argument("--rerank", choices=["on", "off"], help="override config.RERANK")
    parser.add_argument("--neighbors", type=int, help="override config.NEIGHBORS")
    parser.add_argument("--chunk-size", type=int, help="builds a separate index for this size")
    parser.add_argument("--chunk-overlap", type=int, help="override config.CHUNK_OVERLAP")
    parser.add_argument("--metrics", default=",".join(METRICS),
                        help="comma list from: " + ", ".join(METRICS))
    parser.add_argument("--strictness", type=int, default=1,
                        help="answer relevance repeats; 3 is RAGAS default, costs more calls")
    args = parser.parse_args(argv)

    if args.step in ("retrieval", "generate") and not args.pdf:
        sys.exit("--pdf is required for this step")
    if args.rerank:
        config.RERANK = args.rerank == "on"
    if args.neighbors is not None:
        config.NEIGHBORS = args.neighbors
    if args.chunk_size:
        config.CHUNK_SIZE = args.chunk_size
        config.CHUNK_OVERLAP = args.chunk_overlap if args.chunk_overlap is not None \
            else args.chunk_size // 5
    if args.step == "retrieval":
        result = evaluate_retrieval(open_book(args.pdf), DATASET)
        save(f"retrieval_{args.tag}.json", result)
        print(args.tag, result["summary"])
    elif args.step == "generate":
        generate(open_book(args.pdf), chains.get_llm, DATASET, args.limit)
    elif args.step == "score":
        names = [n.strip() for n in args.metrics.split(",")]
        unknown = [n for n in names if n not in METRICS]
        if unknown:
            sys.exit(f"Unknown metrics: {unknown}")
        score(DATASET, names, args.limit, args.strictness)
    else:
        runs = {p.stem.removeprefix("retrieval_"): json.loads(p.read_text("utf-8"))
                for p in sorted(RESULTS.glob("retrieval_*.json"))}
        text = build_report(DATASET, runs,
                            load("answers.json", {}), load("scores.json", {}))
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "report.md").write_text(text, "utf-8")
        print(text)


if __name__ == "__main__":
    main()
