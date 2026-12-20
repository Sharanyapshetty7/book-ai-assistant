"""One Chroma collection per (book, chunk settings)."""
import logging

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app import config

logger = logging.getLogger(__name__)
BATCH_SIZE = 500


def collection_name(doc_id: str, chunk_size: int, chunk_overlap: int) -> str:
    return f"book_{doc_id[:20]}_{chunk_size}_{chunk_overlap}_v1"


def get_store(name: str, embeddings, db_path: str = config.DB_PATH) -> Chroma:
    return Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=db_path,
        collection_metadata={"hnsw:space": "cosine"},
    )


def index_chunks(store: Chroma, chunks: list[Document]) -> int:
    """Embed only chunks that are not stored yet. Returns how many were added."""
    ids = [f"{c.metadata['doc_id']}_{c.metadata['chunk_index']}" for c in chunks]
    existing = set(store.get(ids=ids, include=[])["ids"])
    new = [(i, c) for i, c in zip(ids, chunks) if i not in existing]
    for start in range(0, len(new), BATCH_SIZE):
        batch = new[start:start + BATCH_SIZE]
        store.add_documents([c for _, c in batch], ids=[i for i, _ in batch])
    logger.info("Added %d chunks, %d already indexed", len(new), len(existing))
    return len(new)
