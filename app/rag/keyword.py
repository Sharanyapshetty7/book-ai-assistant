"""Small BM25 keyword search, to catch exact words that embeddings miss."""
import math
import re
from collections import Counter

STOPWORDS = set("a an the is are was were be been do does did what which who whom why how "
                "when where of to in on for and or it its s he she they him her his their "
                "with from about that this as at by get".split())


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def bm25_rank(query: str, texts: list[str], limit: int) -> list[int]:
    """Indexes of the best matching texts, best first."""
    docs = [Counter(tokens(t)) for t in texts]
    if not docs:
        return []
    average = sum(sum(d.values()) for d in docs) / len(docs) or 1
    scores = [0.0] * len(docs)
    for word in set(tokens(query)):
        found = sum(1 for d in docs if word in d)
        if not found:
            continue
        idf = math.log(1 + (len(docs) - found + 0.5) / (found + 0.5))
        for i, doc in enumerate(docs):
            tf = doc[word]
            if tf:
                length = sum(doc.values()) / average
                scores[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length))
    best = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
    return best[:limit]
