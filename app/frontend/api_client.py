"""Small client for the backend API. The Streamlit app talks to the API only."""
import os

import httpx

DEFAULT_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


class ApiUnavailable(Exception):
    """The API could not be reached."""


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
    except Exception:
        return response.reason_phrase or "Request failed"
    if isinstance(detail, list):                    # FastAPI validation errors
        return "; ".join(str(item.get("msg", item)) for item in detail)
    return str(detail)


class ApiClient:
    def __init__(self, base_url: str = DEFAULT_URL, client: httpx.Client | None = None,
                 timeout: float = 300):
        # a ready-made client (for example a test client) can be passed in
        self.base_url = base_url
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs):
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TransportError as e:
            raise ApiUnavailable(str(e)) from e
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        return response

    def health(self) -> bool:
        return self._request("GET", "/health").json()["status"] == "ok"

    def list_documents(self) -> list[dict]:
        return self._request("GET", "/documents").json()

    def upload(self, name: str, data: bytes) -> dict:
        files = {"file": (name, data, "application/pdf")}
        return self._request("POST", "/upload", files=files).json()

    def delete_document(self, doc_id: str) -> None:
        self._request("DELETE", f"/documents/{doc_id}")

    def chapters(self, doc_id: str) -> list[dict]:
        return self._request("GET", f"/documents/{doc_id}/chapters").json()

    def chat(self, doc_id: str, question: str, history: list[dict], use_agent: bool = True,
             search_type: str = "mmr", top_k: int = 6, min_similarity: float = 0.25,
             page_range: tuple[int, int] | None = None) -> dict:
        body = {"document_id": doc_id, "question": question, "history": history,
                "use_agent": use_agent, "search_type": search_type, "top_k": top_k,
                "min_similarity": min_similarity, "page_range": page_range}
        return self._request("POST", "/chat", json=body).json()

    def summarize(self, doc_id: str, chapter: str | None = None,
                  first_page: int | None = None, last_page: int | None = None) -> dict:
        body = {"document_id": doc_id, "chapter": chapter,
                "first_page": first_page, "last_page": last_page}
        return self._request("POST", "/summarize", json=body).json()
