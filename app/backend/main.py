"""FastAPI backend. Run: uvicorn app.backend.main:app   (docs at /docs)"""
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from app import config
from app.backend.routes import chat, documents
from app.backend.services.documents import DocumentNotFound, DocumentService, InvalidDocument
from app.rag.chains import is_rate_limit

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("book_api")


def create_app(service: DocumentService | None = None) -> FastAPI:
    app = FastAPI(title="Book AI Assistant API", version="1.0.0",
                  description="Upload PDF books and chat with them using a RAG workflow.")
    app.state.service = service or DocumentService(config.DB_PATH)

    @app.exception_handler(DocumentNotFound)
    async def not_found(request: Request, exc: DocumentNotFound):
        return JSONResponse({"detail": "Document not found."}, status_code=404)

    @app.exception_handler(InvalidDocument)
    async def invalid(request: Request, exc: InvalidDocument):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        if is_rate_limit(exc):
            return JSONResponse({"detail": "Gemini rate limit reached. Try again later."},
                                status_code=429)
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse({"detail": "Internal server error."}, status_code=500)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health", tags=["system"])
    def health():
        return {"status": "ok"}

    app.include_router(documents.router)
    app.include_router(chat.router)
    return app


app = create_app()
