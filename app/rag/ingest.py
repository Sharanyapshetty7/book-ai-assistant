"""PDF bytes -> indexed collection. Shared by the UI and the CLI."""
import os
import tempfile

from app import config
from app.rag import document_processor as dp
from app.rag import vector_store as vs


def ingest_pdf(data: bytes, name: str, embeddings,
               chunk_size: int = config.CHUNK_SIZE,
               chunk_overlap: int = config.CHUNK_OVERLAP,
               db_path: str = config.DB_PATH):
    """Return (store, info)."""
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {config.MAX_FILE_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise ValueError("This file is not a valid PDF.")

    doc_id = dp.file_hash(data)
    fd, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        chunks, info = dp.process_pages(
            dp.load_pdf(path), doc_id, name, chunk_size, chunk_overlap
        )
    finally:
        os.remove(path)

    store = vs.get_store(
        vs.collection_name(doc_id, chunk_size, chunk_overlap), embeddings, db_path
    )
    info["added"] = vs.index_chunks(store, chunks)
    return store, info
