"""Document registry and vector stores. One Chroma collection per document."""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from app import config
from app.rag import document_processor as dp
from app.rag import ingest
from app.rag import vector_store as vs
from app.rag.tools import find_chapters, load_chunks

logger = logging.getLogger(__name__)


class DocumentNotFound(Exception):
    pass


class InvalidDocument(Exception):
    pass


class DocumentService:
    def __init__(self, db_path: str = config.DB_PATH, embeddings=None, llm_factory=None):
        self.db_path = db_path
        self._embeddings = embeddings
        self._llm_factory = llm_factory
        self._llm = None
        self._stores = {}
        self._lock = threading.Lock()
        Path(db_path).mkdir(parents=True, exist_ok=True)
        self._registry = Path(db_path) / "documents.json"

    # lazily created, so the API starts fast and tests can inject fakes
    @property
    def embeddings(self):
        if self._embeddings is None:
            from app.rag.embeddings import get_embeddings
            self._embeddings = get_embeddings()
        return self._embeddings

    def get_llm(self):
        if self._llm is None:
            if self._llm_factory is None:
                from app.rag.chains import get_llm
                self._llm_factory = get_llm
            self._llm = self._llm_factory()
        return self._llm

    # registry file -----------------------------------------------------------
    def _read(self) -> dict:
        if not self._registry.exists():
            return {}
        return json.loads(self._registry.read_text("utf-8"))

    def _write(self, data: dict) -> None:
        temp = self._registry.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2), "utf-8")
        os.replace(temp, self._registry)          # never leaves a half-written file

    # public API ----------------------------------------------------------------
    def list(self) -> list[dict]:
        return sorted(self._read().values(), key=lambda d: d["uploaded_at"])

    def get(self, doc_id: str) -> dict:
        record = self._read().get(doc_id)
        if record is None:
            raise DocumentNotFound(doc_id)
        return record

    def upload(self, data: bytes, name: str) -> tuple[dict, bool]:
        doc_id = dp.file_hash(data)
        with self._lock:                          # one ingestion at a time, no duplicates
            registry = self._read()
            existed = doc_id in registry
            try:
                store, info = ingest.ingest_pdf(data, name, self.embeddings,
                                                db_path=self.db_path)
            except ValueError as e:
                raise InvalidDocument(str(e)) from e
            record = registry.get(doc_id) or {
                "id": doc_id, "name": name, "pages": info["pages"],
                "chunks": info["chunks"], "skipped_pages": info["skipped_pages"],
                "size_bytes": len(data), "status": "ready",
                "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "collection": store._collection.name,
            }
            registry[doc_id] = record
            self._write(registry)
            self._stores[doc_id] = store
        logger.info("Document %s ready (%d chunks, new chunks added: %d)",
                    doc_id[:8], info["chunks"], info["added"])
        return record, existed

    def store(self, doc_id: str):
        record = self.get(doc_id)
        if doc_id not in self._stores:
            self._stores[doc_id] = vs.get_store(record["collection"], self.embeddings,
                                                self.db_path)
        return self._stores[doc_id]

    def chapters(self, doc_id: str) -> list[dict]:
        """Chapter headings found in the book (empty if there are none)."""
        found = find_chapters(load_chunks(self.store(doc_id)))
        return [{"title": t, "first_page": a, "last_page": b} for t, a, b in found]

    def delete(self, doc_id: str) -> None:
        with self._lock:
            registry = self._read()
            if doc_id not in registry:
                raise DocumentNotFound(doc_id)
            store = self.store(doc_id)
            store.delete_collection()             # removes this document's vectors only
            self._stores.pop(doc_id, None)
            del registry[doc_id]
            self._write(registry)
        logger.info("Document %s deleted", doc_id[:8])
