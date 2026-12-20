import pytest
from fastapi.testclient import TestClient

from app import config
from app.backend.main import create_app
from app.backend.services.documents import DocumentService
from tests.test_phase1 import FakeEmbeddings, PAGES, make_pdf
from tests.test_phase2 import ScriptedLLM
from tests.test_phase4 import ToolLLM, PAGES as CHAPTER_PAGES

OTHER = ["Cooking rice needs water and gentle heat.", "Bread rises when yeast makes gas."]


def pdf_with_chapters(tmp_path):
    from reportlab.pdfgen import canvas
    path = tmp_path / "c.pdf"
    c = canvas.Canvas(str(path))
    for page in CHAPTER_PAGES:
        for i, line in enumerate(page.split("\n")):
            c.drawString(72, 800 - 20 * i, line)
        c.showPage()
    c.save()
    return path.read_bytes()


def make_client(tmp_path, llm=None):
    service = DocumentService(str(tmp_path / "db"), embeddings=FakeEmbeddings(),
                              llm_factory=lambda: llm)
    return TestClient(create_app(service), raise_server_exceptions=False)


BOOK = make_pdf(PAGES)          # built once: PDFs embed timestamps, so each build differs


def upload(client, data=None, name="b.pdf"):
    data = BOOK if data is None else data
    return client.post("/upload", files={"file": (name, data, "application/pdf")})


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path, ScriptedLLM("answer", "SUPPORTED"))


def test_upload_list_get(client):
    first = upload(client)
    assert first.status_code == 201
    body = first.json()
    assert body["already_existed"] is False and body["document"]["status"] == "ready"
    doc_id = body["document"]["id"]
    assert len(doc_id) == 64 and body["document"]["pages"] == 4

    again = upload(client)                          # duplicate file
    assert again.status_code == 200 and again.json()["already_existed"] is True
    assert len(client.get("/documents").json()) == 1
    assert client.get(f"/documents/{doc_id}").json()["name"] == "b.pdf"


@pytest.mark.parametrize("data,name,code", [
    (make_pdf(PAGES), "notes.txt", 415),
    (b"", "empty.pdf", 400),
    (b"not a pdf at all", "fake.pdf", 400),
    (make_pdf(["", ""]), "blank.pdf", 422),         # no readable text, like a scan
])
def test_upload_validation(client, data, name, code):
    response = upload(client, data, name)
    assert response.status_code == code and "detail" in response.json()


def test_upload_too_large(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_FILE_MB", 0.0001)
    assert upload(client).status_code == 413


def test_unknown_and_malformed_ids(client):
    assert client.get("/documents/" + "a" * 64).status_code == 404
    assert client.get("/documents/not-an-id").status_code == 422
    assert client.delete("/documents/" + "a" * 64).status_code == 404


def test_chat_returns_answer_and_sources(client):
    doc_id = upload(client).json()["document"]["id"]
    response = client.post("/chat", json={
        "document_id": doc_id, "question": "deep learning neural networks",
        "use_agent": False})
    body = response.json()
    assert response.status_code == 200 and body["answer"] == "answer"
    assert body["status"] == "answered" and body["sources"][0]["page"] == 1
    assert "retrieve" in body["steps"]


def test_chat_agent_with_follow_up_history(tmp_path):
    llm = ToolLLM("search_book", {"question": "deep learning neural networks"},
                  "answer", "SUPPORTED")
    client = make_client(tmp_path, llm)
    doc_id = upload(client).json()["document"]["id"]
    body = client.post("/chat", json={
        "document_id": doc_id, "question": "What is it?",
        "history": [{"role": "user", "content": "What is deep learning?"},
                    {"role": "assistant", "content": "Neural networks."}]}).json()
    assert body["search_query"] == "deep learning neural networks"
    assert body["steps"][:2] == ["choose_tool", "search_book"]


@pytest.mark.parametrize("payload", [
    {"question": ""}, {"question": "   "}, {"question": "x" * 1001},
    {"question": "ok", "top_k": 0}, {"question": "ok", "page_range": [5, 2]},
    {"question": "ok", "history": [{"role": "robot", "content": "hi"}]},
])
def test_chat_validation(client, payload):
    doc_id = upload(client).json()["document"]["id"]
    assert client.post("/chat", json={"document_id": doc_id, **payload}).status_code == 422


def test_chat_unknown_document(client):
    response = client.post("/chat", json={"document_id": "b" * 64, "question": "hi"})
    assert response.status_code == 404


def test_rate_limit_becomes_429(tmp_path):
    client = make_client(tmp_path, ScriptedLLM(RuntimeError("429 RESOURCE_EXHAUSTED")))
    doc_id = upload(client).json()["document"]["id"]
    response = client.post("/chat", json={"document_id": doc_id, "use_agent": False,
                                          "question": "deep learning neural networks"})
    assert response.status_code == 429 and "rate limit" in response.json()["detail"]


def test_unexpected_error_hides_details(tmp_path):
    client = make_client(tmp_path, ScriptedLLM(RuntimeError("secret internal detail")))
    doc_id = upload(client).json()["document"]["id"]
    response = client.post("/chat", json={"document_id": doc_id, "use_agent": False,
                                          "question": "deep learning neural networks"})
    assert response.status_code == 500 and "secret" not in response.text


def test_documents_are_isolated(client):
    first = upload(client).json()["document"]["id"]
    second = upload(client, make_pdf(OTHER), "o.pdf").json()["document"]["id"]
    body = client.post("/chat", json={
        "document_id": first, "question": "cooking rice water heat", "use_agent": False,
        "min_similarity": 0}).json()
    assert all("rice" not in s["text"] for s in body["sources"])
    assert first != second and len(client.get("/documents").json()) == 2


def test_summarize(tmp_path):
    client = make_client(tmp_path, ToolLLM(None, None, "Plants summary."))
    doc_id = upload(client, pdf_with_chapters(tmp_path), "c.pdf").json()["document"]["id"]
    # the tool is called directly, so the LLM only needs the summary reply
    llm = ScriptedLLM("Plants summary.")
    client = make_client(tmp_path, llm)
    ok = client.post("/summarize", json={"document_id": doc_id, "chapter": "2"})
    assert ok.status_code == 200 and ok.json() == {"summary": "Plants summary.", "status": "summary"}
    missing = client.post("/summarize", json={"document_id": doc_id, "chapter": "9"}).json()
    assert "could not find that chapter" in missing["summary"]


@pytest.mark.parametrize("payload", [
    {"chapter": "1", "first_page": 1}, {"first_page": 5, "last_page": 2}, {"first_page": 0}])
def test_summarize_validation(client, payload):
    doc_id = upload(client).json()["document"]["id"]
    assert client.post("/summarize", json={"document_id": doc_id, **payload}).status_code == 422


def test_delete_removes_document_and_vectors(tmp_path):
    client = make_client(tmp_path, ScriptedLLM("x"))
    kept = upload(client).json()["document"]["id"]
    gone = upload(client, make_pdf(OTHER), "o.pdf").json()["document"]["id"]
    service = client.app.state.service
    store = service.store(gone)
    assert client.delete(f"/documents/{gone}").status_code == 204
    assert client.get(f"/documents/{gone}").status_code == 404
    assert len(service.store(kept).get()["ids"]) == 4        # the other book is untouched
    with pytest.raises(Exception):
        store._collection.count()                            # deleted collection


def test_registry_survives_restart(tmp_path):
    first = make_client(tmp_path, None)
    doc_id = upload(first).json()["document"]["id"]
    second = make_client(tmp_path, None)                     # new service, same folder
    assert second.get(f"/documents/{doc_id}").status_code == 200


def test_health_and_openapi(client):
    assert client.get("/health").json() == {"status": "ok"}
    paths = client.get("/openapi.json").json()["paths"]
    for path in ("/upload", "/chat", "/summarize", "/documents", "/documents/{document_id}"):
        assert path in paths
    assert client.get("/docs").status_code == 200


def test_root_redirects_to_docs_and_examples_are_usable(client):
    root = client.get("/", follow_redirects=False)
    assert root.status_code == 307 and root.headers["location"] == "/docs"
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    example = schemas["ChatRequest"]["examples"][0]
    assert set(example) == {"document_id", "question", "use_agent"}   # no placeholder history
    # the example body is valid; it only fails because that document does not exist
    assert client.post("/chat", json=example).status_code == 404
    summary = schemas["SummarizeRequest"]["examples"][0]
    assert client.post("/summarize", json=summary).status_code == 404


def test_chapters_endpoint(tmp_path):
    client = make_client(tmp_path, None)
    doc_id = upload(client, pdf_with_chapters(tmp_path), "c.pdf").json()["document"]["id"]
    assert client.get(f"/documents/{doc_id}/chapters").json() == [
        {"title": "Chapter One", "first_page": 1, "last_page": 2},
        {"title": "Chapter Two", "first_page": 3, "last_page": 3}]
    plain = upload(client).json()["document"]["id"]                # no headings
    assert client.get(f"/documents/{plain}/chapters").json() == []
    assert client.get("/documents/" + "c" * 64 + "/chapters").status_code == 404
