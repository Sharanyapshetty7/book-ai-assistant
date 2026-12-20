import re
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Path as PathParam, Response, UploadFile

from app import config
from app.backend.dependencies import get_service
from app.backend.schemas import ChapterInfo, DocumentInfo, ErrorResponse, UploadResponse
from app.backend.schemas.chat import DOC_ID
from app.backend.services.documents import DocumentService

router = APIRouter(tags=["documents"])
ERRORS = {404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}}


def clean_name(filename: str | None) -> str:
    name = re.sub(r"[\x00-\x1f]", "", Path(filename or "").name)[:200]
    return name or "document.pdf"


@router.post("/upload", response_model=UploadResponse, status_code=201,
             responses={200: {"description": "This exact file was already uploaded"},
                        400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                        415: {"model": ErrorResponse}, 422: {"model": ErrorResponse}})
def upload(response: Response, file: UploadFile = File(...),
           service: DocumentService = Depends(get_service)):
    """Upload a PDF, split it, embed it and store its vectors. Returns the document ID."""
    name = clean_name(file.filename)
    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are accepted.")
    limit = int(config.MAX_FILE_MB * 1024 * 1024)
    data = file.file.read(limit + 1)               # never reads more than the limit
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {config.MAX_FILE_MB} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This file is not a valid PDF.")
    record, existed = service.upload(data, name)
    if existed:
        response.status_code = 200
    return UploadResponse(document=DocumentInfo(**record), already_existed=existed)


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents(service: DocumentService = Depends(get_service)):
    """List uploaded documents, oldest first."""
    return [DocumentInfo(**d) for d in service.list()]


@router.get("/documents/{document_id}", response_model=DocumentInfo, responses=ERRORS)
def get_document(document_id: str = PathParam(pattern=DOC_ID),
                 service: DocumentService = Depends(get_service)):
    return DocumentInfo(**service.get(document_id))


@router.get("/documents/{document_id}/chapters", response_model=list[ChapterInfo], responses=ERRORS)
def get_chapters(document_id: str = PathParam(pattern=DOC_ID),
                 service: DocumentService = Depends(get_service)):
    """Chapter headings and page ranges, used to pick a chapter to summarise."""
    return service.chapters(document_id)


@router.delete("/documents/{document_id}", status_code=204, responses=ERRORS)
def delete_document(document_id: str = PathParam(pattern=DOC_ID),
                    service: DocumentService = Depends(get_service)):
    """Delete the document and all of its vectors."""
    service.delete(document_id)
    return Response(status_code=204)
