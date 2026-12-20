import sys
import types

import pytest
from langchain_core.documents import Document

from app.rag import ingest, retriever
from tests.test_phase1 import FakeEmbeddings, PAGES, make_pdf


class FakeCrossEncoder:
    def predict(self, pairs):
        return [text.lower().count("photosynthesis") for _, text in pairs]


@pytest.fixture
def store(tmp_path):
    return ingest.ingest_pdf(make_pdf(PAGES), "b.pdf", FakeEmbeddings(),
                             db_path=str(tmp_path))[0]


@pytest.fixture(autouse=True)
def fresh_reranker(monkeypatch):
    monkeypatch.setattr(retriever, "_reranker", {"model": None, "failed": False})


def docs(*texts):
    return [Document(page_content=t, metadata={}, id=str(i)) for i, t in enumerate(texts)]


def test_reranker_reorders(monkeypatch):
    retriever._reranker["model"] = FakeCrossEncoder()
    result = retriever.rerank("q", docs("nothing", "photosynthesis here"))
    assert result[0].page_content == "photosynthesis here"
    assert "rerank_score" in result[0].metadata


def test_reranker_failure_keeps_order(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("offline")
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(CrossEncoder=broken))
    original = docs("a", "b")
    assert retriever.rerank("q", original) == original
    assert retriever._reranker["failed"]


def test_retrieve_can_use_reranker(store):
    retriever._reranker["model"] = FakeCrossEncoder()
    result = retriever.retrieve(store, "photosynthesis plants food", min_similarity=-1,
                                rerank_results=True)
    assert result[0].metadata["page"] == 1


def test_neighbours_are_added_and_marked(store):
    result = retriever.retrieve(store, "gradient descent weights loss", neighbors=1)
    assert result[0].metadata["page"] == 2 and not result[0].metadata.get("neighbor")
    neighbours = [d for d in result if d.metadata.get("neighbor")]
    assert {d.metadata["page"] for d in neighbours} <= {1, 3} and neighbours


def test_neighbours_respect_page_range_and_cap(store):
    result = retriever.retrieve(store, "gradient descent weights loss", neighbors=1,
                                page_range=(3, 3))
    assert {d.metadata["page"] for d in result} == {2}
    edge = retriever.retrieve(store, "deep learning neural networks", neighbors=3)
    assert len(edge) <= 10 and len({d.id for d in edge}) == len(edge)
