"""Offline tests: fake embeddings and fake LLM, real Chroma and real PDFs."""
import hashlib
import io
import math
import re

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from app.rag import chains, document_processor as dp, ingest, retriever


class FakeEmbeddings(Embeddings):
    """Word-count vectors: texts sharing words are similar."""
    def embed_query(self, text):
        v = [0.0] * 100_003
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 100_003] += 1
        norm = math.sqrt(sum(x * x for x in v)) or 1
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeLLM:
    def invoke(self, prompt):
        last = prompt.to_messages()[-1].content
        if "SUPPORTED or UNSUPPORTED" in prompt.to_messages()[0].content:
            return AIMessage(content="SUPPORTED")
        if last.startswith("Latest question: "):      # rewrite call: keep as is
            return AIMessage(content=last.removeprefix("Latest question: "))
        return AIMessage(content=[{"type": "text", "text": "ok (Page 1)"}])


def make_pdf(pages):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        if text:
            c.drawString(72, 800, "My Book Header")
            c.drawString(72, 700, text)
        c.showPage()
    c.save()
    return buf.getvalue()


PAGES = [
    "Deep learning uses neural networks with many layers.",
    "Photosynthesis lets green plants make food from sunlight.",
    "Gradient descent updates weights to reduce the loss.",
    "The French Revolution started in the year 1789.",
]


@pytest.fixture
def book(tmp_path):
    return ingest.ingest_pdf(make_pdf(PAGES), "b.pdf", FakeEmbeddings(), db_path=str(tmp_path))


def test_cleaning():
    assert dp.clean_text("learn-\ning   is  fun") == "learning is fun"


def test_headers_removed_and_metadata(book):
    store, info = book
    data = store.get()
    assert info["pages"] == 4 and info["chunks"] == 4
    assert not any("My Book Header" in d for d in data["documents"])
    assert sorted(m["page"] for m in data["metadatas"]) == [0, 1, 2, 3]


def test_splitting_respects_size():
    pages = [Document(page_content="word " * 1000, metadata={"page": 0})]
    chunks, _ = dp.process_pages(pages, "x", "x.pdf", 400, 50)
    assert len(chunks) > 1 and all(len(c.page_content) <= 400 for c in chunks)


def test_reupload_adds_nothing(tmp_path):
    args = (make_pdf(PAGES), "b.pdf", FakeEmbeddings())
    _, first = ingest.ingest_pdf(*args, db_path=str(tmp_path))
    store, second = ingest.ingest_pdf(*args, db_path=str(tmp_path))
    assert first["added"] == 4 and second["added"] == 0
    assert len(store.get()["ids"]) == 4


def test_books_are_isolated(tmp_path, book):
    other, _ = ingest.ingest_pdf(make_pdf(["Cooking rice needs water and heat."]),
                                 "c.pdf", FakeEmbeddings(), db_path=str(tmp_path))
    assert len(other.get()["ids"]) == 1


@pytest.mark.parametrize("mode", ["mmr", "similarity"])
def test_retrieval_and_relevance(book, mode):
    store, _ = book
    docs = retriever.retrieve(store, "deep learning neural networks", search_type=mode)
    assert docs[0].metadata["page"] == 0
    assert retriever.retrieve(store, "zebra volcano submarine", search_type=mode) == []


def test_page_filter(book):
    store, _ = book
    docs = retriever.retrieve(store, "neural networks", min_similarity=-1, page_range=(2, 3))
    assert docs and {d.metadata["page"] for d in docs} <= {1, 2}


def test_dedup():
    docs = [Document(page_content="a b c"), Document(page_content="A  b c")]
    assert len(retriever.deduplicate(docs)) == 1


@pytest.mark.parametrize("data", [b"not a pdf", make_pdf([""])])
def test_bad_files_rejected(tmp_path, data):
    with pytest.raises(ValueError):
        ingest.ingest_pdf(data, "bad.pdf", FakeEmbeddings(), db_path=str(tmp_path))


def test_answering():
    assert chains.answer_question(None, "q", []) == chains.NOT_FOUND
    docs = [Document(page_content="text", metadata={"page": 0})]
    assert chains.answer_question(FakeLLM(), "q", docs) == "ok (Page 1)"
