from fastapi import APIRouter, Depends

from app.backend.dependencies import get_service
from app.backend.schemas import (ChatRequest, ChatResponse, ErrorResponse,
                                 SummarizeRequest, SummarizeResponse)
from app.backend.services import chat as chat_service
from app.backend.services.documents import DocumentService

router = APIRouter(tags=["chat"])
ERRORS = {404: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
          429: {"model": ErrorResponse}}


@router.post("/chat", response_model=ChatResponse, responses=ERRORS)
def chat(request: ChatRequest, service: DocumentService = Depends(get_service)):
    """Ask a question about one document. Send earlier turns in `history` for follow-ups."""
    return chat_service.answer(service, request)


@router.post("/summarize", response_model=SummarizeResponse, responses=ERRORS)
def summarize(request: SummarizeRequest, service: DocumentService = Depends(get_service)):
    """Summarise the whole book, one chapter, or a page range."""
    return chat_service.summarize(service, request)
