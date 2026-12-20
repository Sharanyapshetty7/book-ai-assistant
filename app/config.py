"""All tunable settings in one place."""
import os

from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("CHROMA_DB_PATH", "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
TEMPERATURE = 0.3
MAX_FILE_MB = 25

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

SEARCH_TYPE = "mmr"       # "mmr" or "similarity"
TOP_K = 6
FETCH_K = 20
LAMBDA_MULT = 0.5
MIN_SIMILARITY = 0.25     # cosine similarity; tune on your own books

HISTORY_MESSAGES = 6      # last 3 question/answer turns
HISTORY_CHARS = 800       # per message

MAX_RETRIES = 1           # retrieval retries with a refined query
GROUNDING_CHECK = True    # one extra Gemini call per answer

# Retrieval v2 (switch off to compare: see "evaluate retrieval --rerank off --neighbors 0")
CANDIDATES = 30           # candidates passed to the reranker
RERANK = True
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NEIGHBORS = 2             # also fetch this many chunks before/after the best hits
NEIGHBOR_HITS = 3
MAX_CONTEXT = 10          # upper limit on chunks sent to Gemini
