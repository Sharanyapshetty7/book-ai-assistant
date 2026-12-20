from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    id: str = Field(description="SHA-256 of the file, used as the document ID")
    name: str
    pages: int
    chunks: int
    skipped_pages: int = Field(description="Pages with little or no text")
    size_bytes: int
    status: str = "ready"
    uploaded_at: str


class ChapterInfo(BaseModel):
    title: str
    first_page: int
    last_page: int


class UploadResponse(BaseModel):
    document: DocumentInfo
    already_existed: bool = Field(description="True when this exact file was uploaded before")


class ErrorResponse(BaseModel):
    detail: str
