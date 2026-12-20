import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app.rag import agent, chains, ingest, tools
from tests.test_phase1 import FakeEmbeddings, make_pdf


class ToolLLM:
    """First reply picks a tool; later replies are plain text."""
    def __init__(self, name, args, *replies):
        self.call = {"name": name, "args": args, "id": "1"} if name else None
        self.replies, self.calls = list(replies), 0

    def bind_tools(self, tools):
        return self

    def invoke(self, prompt):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[self.call] if self.call else [])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply)


PAGES = ["Chapter One\nDeep learning uses neural networks.",
         "Gradient descent updates the weights.",
         "Chapter Two\nPlants make food from sunlight."]


@pytest.fixture
def book(tmp_path):
    # no running header here, so the chapter headings stay on the first line
    from reportlab.pdfgen import canvas
    path = tmp_path / "b.pdf"
    c = canvas.Canvas(str(path))
    for page in PAGES:
        for i, line in enumerate(page.split("\n")):
            c.drawString(72, 800 - 20 * i, line)
        c.showPage()
    c.save()
    store, info = ingest.ingest_pdf(path.read_bytes(), "b.pdf", FakeEmbeddings(),
                                    db_path=str(tmp_path / "db"))
    return store, {"name": "b.pdf", **info}


def run(book, llm, question="q", messages=()):
    return agent.ask(book[0], lambda: llm, book[1], list(messages), question)


def test_chapters_and_numbers(book):
    found = tools.find_chapters(tools.load_chunks(book[0]))
    assert found == [("Chapter One", 1, 2), ("Chapter Two", 3, 3)]
    assert tools.normalise_chapter("Chapter 21") == "twenty-one"


def test_keyword_search_uses_one_call(book):
    llm = ToolLLM("keyword_search", {"term": "weights"})
    result = run(book, llm)
    assert "1 page(s): 2" in result["answer"] and llm.calls == 1


def test_document_info(book):
    assert "3 pages" in run(book, ToolLLM("document_info", {}))["answer"]


def test_chapter_summary(book):
    llm = ToolLLM("summarize", {"chapter": "2"}, "Plants.")
    result = run(book, llm)
    assert result["answer"] == "Plants." and llm.calls == 2


def test_missing_chapter(book):
    llm = ToolLLM("summarize", {"chapter": "9"})
    assert "could not find that chapter" in run(book, llm)["answer"]


def test_search_goes_through_rag_graph(book):
    llm = ToolLLM("search_book", {"question": "deep learning neural networks"},
                  "answer", "SUPPORTED")
    result = run(book, llm, "what is it?")
    assert result["query"] == "deep learning neural networks"
    assert result["steps"][:2] == ["choose_tool", "search_book"]
    assert result["status"] == "answered" and result["docs"]


def test_no_tool_call_still_searches_the_book(book):
    llm = ToolLLM(None, None, "answer", "SUPPORTED")
    assert run(book, llm, "gradient descent weights")["steps"][1] == "search_book"


def test_rate_limit_on_check_keeps_answer(book):
    llm = ToolLLM("search_book", {"question": "gradient descent weights"},
                  "answer", RuntimeError("429 RESOURCE_EXHAUSTED"))
    answer = run(book, llm)["answer"]
    assert answer.startswith("answer") and "Not verified" in answer


def test_tool_errors(book):
    llm = ToolLLM("summarize", {}, RuntimeError("boom"))
    assert "could not complete" in run(book, llm)["answer"]
    with pytest.raises(RuntimeError):
        run(book, ToolLLM("summarize", {}, RuntimeError("429")))
