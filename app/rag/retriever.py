"""Retrieval: vector + keyword search, optional reranking, neighbouring chunks."""
import logging

from langchain_core.documents import Document

from app import config
from app.rag.keyword import bm25_rank

logger = logging.getLogger(__name__)
_reranker = {"model": None, "failed": False}


def page_filter(page_range: tuple[int, int] | None) -> dict | None:
    """page_range is 1-based and inclusive; stored pages are 0-based."""
    if page_range is None:
        return None
    first, last = page_range
    return {"$and": [{"page": {"$gte": first - 1}}, {"page": {"$lte": last - 1}}]}


def deduplicate(docs: list[Document]) -> list[Document]:
    kept, seen = [], []
    for doc in docs:
        text = " ".join(doc.page_content.split()).lower()
        if any(text in other for other in seen):
            continue
        seen.append(text)
        kept.append(doc)
    return kept


def keyword_search(store, query: str, limit: int, where: dict | None) -> list[Document]:
    data = store.get(where=where, include=["documents", "metadatas"])
    return [
        Document(id=data["ids"][i], page_content=data["documents"][i],
                 metadata=data["metadatas"][i])
        for i in bm25_rank(query, data["documents"], limit)
    ]


def fuse(*rankings: list[Document]) -> list[Document]:
    """Reciprocal rank fusion: documents ranked high in either list come first."""
    scores, docs = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc.id] = scores.get(doc.id, 0) + 1 / (60 + rank)
            docs.setdefault(doc.id, doc)      # keeps the vector copy with similarity
    return [docs[i] for i in sorted(scores, key=scores.get, reverse=True)]


def rerank(query: str, docs: list[Document]) -> list[Document]:
    """Reorder with a cross-encoder that reads the question and each chunk together.
    If the model cannot load, the original order is kept."""
    if len(docs) < 2 or _reranker["failed"]:
        return docs
    try:
        if _reranker["model"] is None:
            from sentence_transformers import CrossEncoder
            _reranker["model"] = CrossEncoder(config.RERANK_MODEL)
        scores = _reranker["model"].predict([(query, d.page_content) for d in docs])
    except Exception:
        _reranker["failed"] = True
        logger.warning("Reranker unavailable; keeping the fused order", exc_info=True)
        return docs
    order = sorted(range(len(docs)), key=lambda i: -float(scores[i]))
    for i in order:
        docs[i].metadata["rerank_score"] = round(float(scores[i]), 3)
    return [docs[i] for i in order]


def add_neighbors(store, docs: list[Document], span: int, hits: int, cap: int,
                  page_range: tuple[int, int] | None) -> list[Document]:
    """Append the chunks next to the best hits: answers often cross chunk and page edges."""
    if span <= 0 or not docs:
        return docs
    seen = {d.id for d in docs}
    wanted = []
    for doc in docs[:hits]:
        base, doc_id = doc.metadata["chunk_index"], doc.metadata["doc_id"]
        for offset in range(1, span + 1):
            for index in (base - offset, base + offset):
                chunk_id = f"{doc_id}_{index}"
                if index >= 0 and chunk_id not in seen:
                    seen.add(chunk_id)
                    wanted.append(chunk_id)
    data = store.get(ids=wanted, include=["documents", "metadatas"])
    found = {i: (t, m) for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])}
    extra = []
    for chunk_id in wanted:                       # keep the order of the hits
        if chunk_id not in found:
            continue
        text, meta = found[chunk_id]
        if page_range and not page_range[0] <= meta["page"] + 1 <= page_range[1]:
            continue
        extra.append(Document(id=chunk_id, page_content=text,
                              metadata={**meta, "neighbor": True}))
    return docs + extra[:max(cap - len(docs), 0)]


def retrieve(
    store,
    query: str,
    search_type: str = config.SEARCH_TYPE,
    k: int = config.TOP_K,
    fetch_k: int = config.FETCH_K,
    min_similarity: float = config.MIN_SIMILARITY,
    page_range: tuple[int, int] | None = None,
    rerank_results: bool | None = None,
    neighbors: int | None = None,
) -> list[Document]:
    """Return up to k relevant chunks (plus neighbours), or [] if nothing is relevant."""
    where = page_filter(page_range)
    fetch_k = max(fetch_k, k)
    scored = store.similarity_search_with_score(query, k=fetch_k, filter=where)

    relevant = {}
    for doc, distance in scored:
        similarity = 1 - distance           # cosine distance -> similarity
        if similarity >= min_similarity:
            doc.metadata["similarity"] = round(similarity, 3)
            relevant[doc.id] = doc
    if not relevant:
        return []

    docs = list(relevant.values())
    if search_type == "mmr":
        ordered = store.max_marginal_relevance_search(
            query, k=fetch_k, fetch_k=fetch_k,
            lambda_mult=config.LAMBDA_MULT, filter=where,
        )
        docs = [relevant[d.id] for d in ordered if d.id in relevant]

    pool = deduplicate(fuse(docs, keyword_search(store, query, fetch_k, where)))
    pool = pool[:max(config.CANDIDATES, k)]
    if config.RERANK if rerank_results is None else rerank_results:
        pool = rerank(query, pool)
    span = config.NEIGHBORS if neighbors is None else neighbors
    return add_neighbors(store, pool[:k], span, config.NEIGHBOR_HITS,
                         config.MAX_CONTEXT, page_range)
