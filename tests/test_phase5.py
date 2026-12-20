import math

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.evaluation import evaluate as ev
from app.evaluation.dataset import DATASET, EvalItem
from app.rag import chains, ingest
from tests.test_phase1 import FakeEmbeddings, PAGES, make_pdf
from tests.test_phase2 import ScriptedLLM

QUESTIONS = [
    EvalItem("dl", "deep learning neural networks", "Neural networks.", (1,),
             evidence=("many layers",)),
    EvalItem("gd", "gradient descent weights loss", "Weights are updated.", (3,)),
    EvalItem("none", "zebra volcano submarine", answerable=False),
]


@pytest.fixture(autouse=True)
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS", tmp_path / "results")


@pytest.fixture
def store(tmp_path):
    return ingest.ingest_pdf(make_pdf(PAGES), "b.pdf", FakeEmbeddings(),
                             db_path=str(tmp_path / "db"))[0]


def test_dataset_is_well_formed():
    assert len({i.id for i in DATASET}) == len(DATASET)
    answerable = [i for i in DATASET if i.answerable]
    assert len(answerable) >= 5
    assert all(i.reference and i.pages and all(p > 0 for p in i.pages) for i in answerable)
    assert all(i.evidence and all(p == p.lower() for p in i.evidence) for i in answerable)
    assert any(not i.answerable for i in DATASET)


def test_retrieval_metrics(store):
    result = ev.evaluate_retrieval(store, QUESTIONS)
    assert result["summary"]["hit_rate"] == 1.0
    assert result["summary"]["unanswerable_correct"] == "1/1"
    assert result["rows"][0]["rank"] == 1
    assert result["rows"][0]["evidence_hit"] is True        # "many layers" is on page 1
    assert result["summary"]["evidence_hit_rate"] == 1.0
    assert "evidence_hit" not in result["rows"][1]          # no evidence listed


def test_evidence_miss_is_reported(store):
    item = EvalItem("dl", "deep learning neural networks", "x", (1,), evidence=("not there",))
    row = ev.evaluate_retrieval(store, [item])["rows"][0]
    assert row["hit"] is True and row["evidence_hit"] is False


def test_generate_resumes_and_skips_done(store):
    llm = ScriptedLLM("first", "second")
    ev.generate(store, lambda: llm, QUESTIONS, limit=1)
    assert list(ev.load("answers.json", {})["items"]) == ["dl"]
    ev.generate(store, lambda: llm, QUESTIONS)
    items = ev.load("answers.json", {})["items"]
    assert items["dl"]["answer"] == "first" and items["gd"]["answer"] == "second"
    assert "check_grounding" not in items["dl"]["steps"]


def test_generate_stops_cleanly_on_rate_limit(store):
    llm = ScriptedLLM("first", RuntimeError("429 RESOURCE_EXHAUSTED"))
    ev.generate(store, lambda: llm, QUESTIONS)
    assert list(ev.load("answers.json", {})["items"]) == ["dl"]


def test_score_saves_only_successful_metrics(store, monkeypatch):
    ev.generate(store, lambda: ScriptedLLM("a", "b"), QUESTIONS)
    calls = iter([{"faithfulness": 0.5, "context_recall": math.nan},
                  {"faithfulness": 0.25, "context_recall": 1.0},
                  {"context_recall": 0.75}])
    monkeypatch.setattr(ev, "run_ragas", lambda *a, **k: next(calls))
    llm = FakeListChatModel(responses=["x"])
    ev.score(QUESTIONS, ["faithfulness", "recall"], llm=llm, embedding_model=object())
    saved = ev.load("scores.json", {})["items"]
    assert saved["dl"] == {"faithfulness": 0.5}          # NaN is not stored as 0
    assert saved["gd"] == {"faithfulness": 0.25, "context_recall": 1.0}
    ev.score(QUESTIONS, ["faithfulness", "recall"], llm=llm, embedding_model=object())
    assert ev.load("scores.json", {})["items"]["dl"]["context_recall"] == 0.75


def test_report_shows_only_measured_values(store):
    retrieval = ev.evaluate_retrieval(store, QUESTIONS)
    answers = {"settings": ev.settings(), "items": {
        "dl": {"answer": "a", "status": "answered"},
        "none": {"answer": chains.NOT_FOUND, "status": "not_found"}}}
    scores = {"items": {"dl": {"faithfulness": 0.8}}}
    text = ev.build_report(QUESTIONS, {"baseline": retrieval}, answers, scores)
    assert "| Faithfulness | 0.80 (n=1) |" in text
    assert "| Context Recall | not run |" in text
    assert "refused correctly" in text and "not run |" in text
    assert "| baseline |" in text and "Chunks sent" in text
    assert "Evidence hit rate" in text and "| 1.00 |" in text


def test_call_counter_counts_judge_calls():
    llm = FakeListChatModel(responses=["x"])
    counter = ev.CallCounter()
    llm.callbacks = [counter]
    llm.invoke("hi")
    llm.invoke("again")
    assert counter.calls == 2


def test_ragas_metrics_can_be_built():
    assert len(ev.build_metrics(list(ev.METRICS))) == 5


def test_open_book_uses_current_chunk_settings(monkeypatch, tmp_path):
    from app import config
    seen = {}
    monkeypatch.setattr(ev.embeddings, "get_embeddings", lambda: None)
    monkeypatch.setattr(ev.ingest, "ingest_pdf",
                        lambda data, name, emb, **kw: (seen.update(kw) or ("store", {})))
    pdf = tmp_path / "b.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(config, "CHUNK_SIZE", 600)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 120)
    ev.open_book(str(pdf))
    assert seen == {"chunk_size": 600, "chunk_overlap": 120}
