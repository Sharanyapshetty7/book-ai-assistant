"""Pure helper functions for the Streamlit app (easy to test)."""
import re

from app.frontend.api_client import ApiError, ApiUnavailable

HISTORY_TURNS = 6
_PAGE_REF = re.compile(r"Pages?\s+(\d[\d\s,–\-&]*(?:and\s+\d[\d\s,–\-&]*)*)", re.I)
_NUMBERS = re.compile(r"(\d+)(?:\s*[–\-]\s*(\d+))?")


def cited_pages(answer: str) -> set[int]:
    """Page numbers an answer refers to, e.g. '(Pages 45–46)' or '(Page 3, Page 7)'."""
    pages = set()
    for match in _PAGE_REF.finditer(answer):
        for first, last in _NUMBERS.findall(match.group(1)):
            a, b = int(first), int(last or first)
            if a <= b <= a + 50:
                pages.update(range(a, b + 1))
    return pages


def split_sources(sources: list[dict], answer: str) -> tuple[list[dict], list[dict]]:
    """(cited, other): passages from pages the answer cites, and the rest."""
    cited_set, cited, other, seen = cited_pages(answer), [], [], set()
    for source in sources:
        key = (source["page"], source["text"][:60])
        if key in seen:
            continue
        seen.add(key)
        (cited if source["page"] in cited_set else other).append(source)
    return (cited, other) if cited else ([], other)


def history_payload(messages: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"][:4000]}
            for m in messages[-HISTORY_TURNS:]]


def friendly_error(error: Exception) -> str:
    if isinstance(error, ApiUnavailable):
        return "Cannot reach the API. Is it running?"
    if isinstance(error, ApiError):
        if error.status == 429:
            return "Gemini rate limit reached. Wait a while, then try again."
        if error.status == 404:
            return "That book no longer exists. Refresh the page."
        if error.status >= 500:
            return "The server had a problem. Check the API terminal for details."
        return error.detail
    return "Something went wrong."


def upload_message(result: dict) -> str:
    doc = result["document"]
    if result["already_existed"]:
        return f"This book was already uploaded ({doc['pages']} pages). Nothing was added twice."
    return f"Processed {doc['pages']} pages into {doc['chunks']} searchable chunks."
