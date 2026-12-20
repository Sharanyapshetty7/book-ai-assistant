"""PDF loading, cleaning and chunking."""
import hashlib
import logging
import re
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app import config

logger = logging.getLogger(__name__)
MIN_PAGE_CHARS = 20


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pdf(path: str) -> list[Document]:
    reader = PdfReader(path)
    return [
        Document(page_content=page.extract_text() or "",
                 metadata={"page": i, "page_label": label})
        for i, (page, label) in enumerate(zip(reader.pages, reader.page_labels))
    ]


def _edge_key(line: str) -> str:
    # "Deep Learning 12" and "Deep Learning 13" count as the same header
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_edges(pages: list[str]) -> list[str]:
    """Drop first/last lines that repeat on most pages (headers, footers)."""
    if len(pages) < 4:
        return pages
    split = [p.strip().split("\n") for p in pages]
    counts = [Counter(_edge_key(lines[i]) for lines in split) for i in (0, -1)]
    result = []
    for lines in split:
        if lines and counts[0][_edge_key(lines[0])] > len(pages) * 0.6:
            lines = lines[1:]
        if lines and counts[1][_edge_key(lines[-1])] > len(pages) * 0.6:
            lines = lines[:-1]
        result.append("\n".join(lines))
    return result


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)   # learn-\ning -> learning
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def process_pages(
    pages: list[Document],
    doc_id: str,
    source_name: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> tuple[list[Document], dict]:
    """Return (chunks, info). Raises ValueError if there is no readable text."""
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    texts = remove_repeated_edges([p.page_content for p in pages])
    cleaned = []
    for page, text in zip(pages, texts):
        text = clean_text(text)
        if len(text) < MIN_PAGE_CHARS:
            continue
        number = page.metadata.get("page", 0)
        cleaned.append(Document(page_content=text, metadata={
            "doc_id": doc_id,
            "source": source_name,
            "page": number,
            "page_label": str(page.metadata.get("page_label", number + 1)),
        }))

    if not cleaned:
        raise ValueError("No readable text found. This PDF may be scanned and need OCR.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(cleaned)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    info = {
        "pages": len(pages),
        "skipped_pages": len(pages) - len(cleaned),
        "chunks": len(chunks),
    }
    logger.info("Processed document %s: %s", doc_id[:8], info)
    return chunks, info
