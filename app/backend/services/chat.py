"""Chat and summary use cases built on the RAG workflow and tools."""
from app.backend.schemas import ChatRequest, ChatResponse, Source, SummarizeRequest, SummarizeResponse
from app.backend.services.documents import DocumentService
from app.rag import agent, graph
from app.rag.tools import make_tools

SNIPPET_CHARS = 500


def _sources(result: dict) -> list[Source]:
    if result["status"] != "answered":
        return []
    return [
        Source(page=d.metadata["page"] + 1, page_label=d.metadata["page_label"],
               text=d.page_content[:SNIPPET_CHARS],
               similarity=d.metadata.get("similarity"),
               adjacent=d.metadata.get("neighbor", False))
        for d in result["docs"]
    ]


def answer(service: DocumentService, request: ChatRequest) -> ChatResponse:
    store = service.store(request.document_id)         # raises DocumentNotFound
    book = service.get(request.document_id)
    messages = [m.model_dump() for m in request.history]
    options = dict(search_type=request.search_type, k=request.top_k,
                   min_similarity=request.min_similarity, page_range=request.page_range)
    if request.use_agent:
        result = agent.ask(store, service.get_llm, book, messages, request.question, **options)
    else:
        result = graph.ask(store, service.get_llm, messages, request.question, **options)
    return ChatResponse(answer=result["answer"], status=result["status"],
                        search_query=result.get("query", request.question),
                        steps=result["steps"], sources=_sources(result))


def summarize(service: DocumentService, request: SummarizeRequest) -> SummarizeResponse:
    store = service.store(request.document_id)
    book = service.get(request.document_id)
    tool = next(t for t in make_tools(store, service.get_llm, book, {}) if t.name == "summarize")
    result = tool.invoke({"chapter": request.chapter or "",
                          "first_page": request.first_page or 0,
                          "last_page": request.last_page or 0})
    return SummarizeResponse(summary=result["answer"], status=result["status"])
