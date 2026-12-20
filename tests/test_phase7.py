import httpx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.backend.main import create_app
from app.backend.services.documents import DocumentService
from app.frontend import api_client, helpers
from app.frontend.api_client import ApiClient, ApiError, ApiUnavailable
from tests.test_phase1 import FakeEmbeddings, PAGES, make_pdf
from tests.test_phase2 import ScriptedLLM
from tests.test_phase4 import ToolLLM
from tests.test_phase6 import pdf_with_chapters

BOOK = make_pdf(PAGES)


def backend(tmp_path, llm):
    service = DocumentService(str(tmp_path / "db"), embeddings=FakeEmbeddings(),
                              llm_factory=lambda: llm)
    return TestClient(create_app(service), raise_server_exceptions=False)


# ---- helpers -----------------------------------------------------------------------
@pytest.mark.parametrize("answer,expected", [
    ("Answer (Page 3).", {3}), ("See (Pages 45–46).", {45, 46}),
    ("(Page 3, Page 7)", {3, 7}), ("Pages 10 and 12", {10, 12}),
    ("pages 5-7", {5, 6, 7}), ("No citations here, 1999 was a year.", set()),
    ("Pages 1-900", set())])
def test_cited_pages(answer, expected):
    assert helpers.cited_pages(answer) == expected


def test_split_sources_puts_cited_first_and_dedupes():
    s = lambda page, text="text": {"page": page, "text": text}
    cited, other = helpers.split_sources([s(45), s(45), s(9), s(46)], "Yes (Pages 45–46)")
    assert [x["page"] for x in cited] == [45, 46] and [x["page"] for x in other] == [9]
    assert helpers.split_sources([s(9)], "no pages cited") == ([], [s(9)])


def test_history_payload_is_trimmed():
    messages = [{"role": "user", "content": "x" * 5000, "sources": [1]}] * 10
    payload = helpers.history_payload(messages)
    assert len(payload) == 6 and set(payload[0]) == {"role", "content"}
    assert len(payload[0]["content"]) == 4000


@pytest.mark.parametrize("error,fragment", [
    (ApiUnavailable("x"), "Cannot reach"), (ApiError(429, "x"), "rate limit"),
    (ApiError(404, "x"), "no longer exists"), (ApiError(500, "x"), "server had a problem"),
    (ApiError(415, "Only PDF files are accepted."), "Only PDF")])
def test_friendly_errors(error, fragment):
    assert fragment in helpers.friendly_error(error)


# ---- API client against the real backend -------------------------------------------
def test_client_full_round_trip(tmp_path):
    client = ApiClient(client=backend(tmp_path, ScriptedLLM("Deep learning (Page 1).", "SUPPORTED")))
    assert client.health() is True
    result = client.upload("b.pdf", BOOK)
    doc_id = result["document"]["id"]
    assert helpers.upload_message(result).startswith("Processed 4 pages")
    assert helpers.upload_message(client.upload("b.pdf", BOOK)).startswith("This book was already")
    assert [d["id"] for d in client.list_documents()] == [doc_id]
    answer = client.chat(doc_id, "deep learning neural networks", [], use_agent=False)
    assert answer["status"] == "answered" and answer["sources"]
    client.delete_document(doc_id)
    assert client.list_documents() == []


def test_client_errors(tmp_path):
    client = ApiClient(client=backend(tmp_path, None))
    with pytest.raises(ApiError) as missing:
        client.chapters("a" * 64)
    assert missing.value.status == 404
    with pytest.raises(ApiError) as bad:
        client.upload("notes.txt", b"hello")
    assert bad.value.status == 415
    with pytest.raises(ApiError) as invalid:
        client.chat("not-an-id", "hi", [])
    assert invalid.value.status == 422 and "match" in invalid.value.detail.lower()


def test_client_reports_unreachable_api():
    def refuse(request):
        raise httpx.ConnectError("refused")
    broken = httpx.Client(base_url="http://x", transport=httpx.MockTransport(refuse))
    with pytest.raises(ApiUnavailable):
        ApiClient(client=broken).health()


# ---- the whole interface, running against the real backend ------------------------
@pytest.fixture
def ui(tmp_path, monkeypatch):
    llm = ScriptedLLM("Deep learning uses neural networks (Page 1).", "SUPPORTED",
                      "Plants make food (Page 3).")
    server = backend(tmp_path, llm)
    api = ApiClient(client=server)
    monkeypatch.setattr(api_client, "ApiClient", lambda: api)
    st.cache_resource.clear()
    return api, server


def widget(elements, label):
    return next(e for e in elements if e.label == label)


def run_app():
    at = AppTest.from_file("../app/frontend/streamlit_app.py", default_timeout=60)
    return at.run()


def test_ui_without_books_shows_upload_hint(ui):
    at = run_app()
    assert not at.exception and any("No books yet" in i.value for i in at.info)


def test_ui_chat_shows_answer_and_cited_sources(ui):
    api, _ = ui
    api.upload("b.pdf", BOOK)
    at = run_app()
    assert not at.exception
    at.toggle[0].set_value(False).run()                       # plain RAG, no tool routing
    at.chat_input[0].set_value("deep learning neural networks").run()
    assert not at.exception and not at.error
    reply = [m for m in at.chat_message if m.name == "assistant"][0]
    assert "neural networks" in reply.markdown[0].value
    assert any("Sources: page 1" in e.label for e in at.expander)
    assert any(c.value.startswith("Path:") for c in at.caption)


def test_ui_clear_conversation(ui):
    api, _ = ui
    api.upload("b.pdf", BOOK)
    at = run_app()
    at.toggle[0].set_value(False).run()
    at.chat_input[0].set_value("deep learning neural networks").run()
    assert len(at.chat_message) == 2
    [b for b in at.button if b.label == "Clear conversation"][0].click().run()
    assert len(at.chat_message) == 0


def test_ui_summaries_view_uses_chapters(tmp_path, monkeypatch):
    server = backend(tmp_path, ScriptedLLM("Plants summary (Page 3)."))
    api = ApiClient(client=server)
    api.upload("c.pdf", pdf_with_chapters(tmp_path))
    monkeypatch.setattr(api_client, "ApiClient", lambda: api)
    st.cache_resource.clear()
    at = run_app()
    widget(at.radio, "View").set_value("📝 Summaries").run()
    widget(at.radio, "What to summarise").set_value("A chapter").run()
    widget(at.selectbox, "Chapter").set_value("Chapter Two").run()
    [b for b in at.button if b.label == "Generate summary"][0].click().run()
    assert not at.exception and not at.error
    assert any("Plants summary" in m.value for m in at.markdown)


def test_ui_shows_friendly_rate_limit_error(tmp_path, monkeypatch):
    server = backend(tmp_path, ScriptedLLM(RuntimeError("429 RESOURCE_EXHAUSTED")))
    api = ApiClient(client=server)
    api.upload("b.pdf", BOOK)
    monkeypatch.setattr(api_client, "ApiClient", lambda: api)
    st.cache_resource.clear()
    at = run_app()
    at.toggle[0].set_value(False).run()
    at.chat_input[0].set_value("deep learning neural networks").run()
    assert not at.exception
    assert any("rate limit" in e.value for e in at.error)
    assert at.session_state["chats"][next(iter(at.session_state["chats"]))] == []   # can retry


def test_ui_explains_when_api_is_down(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused")
    down = ApiClient("http://nowhere", client=httpx.Client(base_url="http://x",
                                                           transport=httpx.MockTransport(refuse)))
    monkeypatch.setattr(api_client, "ApiClient", lambda: down)
    st.cache_resource.clear()
    at = run_app()
    assert not at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)
    assert any("uvicorn app.backend.main:app" in c.value for c in at.code)


def test_ui_follow_up_keeps_sources_for_every_answer(tmp_path, monkeypatch):
    llm = ScriptedLLM("Deep learning uses networks (Page 1).", "SUPPORTED",
                      "gradient descent weights loss",           # rewritten follow-up
                      "Weights are updated (Page 3).", "SUPPORTED")
    api = ApiClient(client=backend(tmp_path, llm))
    api.upload("b.pdf", BOOK)
    monkeypatch.setattr(api_client, "ApiClient", lambda: api)
    st.cache_resource.clear()
    at = run_app()
    at.toggle[0].set_value(False).run()
    at.chat_input[0].set_value("deep learning neural networks").run()
    at.chat_input[0].set_value("What does it do?").run()
    assert not at.exception and not at.error
    replies = [m for m in at.chat_message if m.name == "assistant"]
    assert len(replies) == 2
    assert any("Searched for: gradient descent weights loss" in c.value for c in at.caption)
    labels = [e.label for e in at.expander]
    assert "📖 Sources: page 1" in labels and "📖 Sources: page 3" in labels   # both persist


def test_ui_agent_mode_uses_tools(tmp_path, monkeypatch):
    api = ApiClient(client=backend(tmp_path, ToolLLM("document_info", {})))
    api.upload("b.pdf", BOOK)
    monkeypatch.setattr(api_client, "ApiClient", lambda: api)
    st.cache_resource.clear()
    at = run_app()                                   # agent mode is on by default
    at.chat_input[0].set_value("how many pages?").run()
    assert not at.exception and not at.error
    assert "4 pages" in at.session_state["chats"][next(iter(at.session_state["chats"]))][-1]["content"]
    assert any("choose_tool → document_info" in c.value for c in at.caption)
