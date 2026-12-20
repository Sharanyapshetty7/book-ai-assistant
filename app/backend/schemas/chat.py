from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app import config

DOC_ID = r"^[0-9a-f]{64}$"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


PLACEHOLDER_ID = "0" * 64      # replace with the "id" returned by POST /upload


class ChatRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "document_id": PLACEHOLDER_ID,
        "question": "Why is Adam considered a flight risk?",
        "use_agent": False}]})

    document_id: str = Field(pattern=DOC_ID)
    question: str = Field(min_length=1, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20,
                                       description="Earlier turns; the API keeps no state")
    use_agent: bool = Field(True, description="Let Gemini pick a tool (one extra call)")
    search_type: Literal["mmr", "similarity"] = config.SEARCH_TYPE
    top_k: int = Field(config.TOP_K, ge=1, le=10)
    min_similarity: float = Field(config.MIN_SIMILARITY, ge=0, le=1)
    page_range: tuple[int, int] | None = Field(None, description="1-based, inclusive")

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()

    @field_validator("page_range")
    @classmethod
    def valid_range(cls, value):
        if value and not 1 <= value[0] <= value[1]:
            raise ValueError("page_range must be (first, last) with 1 <= first <= last")
        return value


class Source(BaseModel):
    page: int = Field(description="PDF page number")
    page_label: str
    text: str
    similarity: float | None = None
    adjacent: bool = Field(False, description="Added as context next to a best match")


class ChatResponse(BaseModel):
    answer: str
    status: str = Field(description="answered, not_found, unverified, summary or tool_message")
    search_query: str
    steps: list[str]
    sources: list[Source]


class SummarizeRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "document_id": PLACEHOLDER_ID, "chapter": "4"}]})

    document_id: str = Field(pattern=DOC_ID)
    chapter: str | None = Field(None, max_length=60, description="e.g. '4' or 'Prologue'")
    first_page: int | None = Field(None, ge=1)
    last_page: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def one_target(self):
        if self.chapter and (self.first_page or self.last_page):
            raise ValueError("use either chapter or a page range, not both")
        if self.first_page and self.last_page and self.first_page > self.last_page:
            raise ValueError("first_page must not be after last_page")
        return self


class SummarizeResponse(BaseModel):
    summary: str
    status: str
