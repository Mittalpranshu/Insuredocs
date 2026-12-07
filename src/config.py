"""Central configuration: environment variables, paths and tuning constants.

Everything that you might want to tweak lives here so the rest of the code
has no magic numbers. Values can be overridden in the .env file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a .env file in the project root (if it exists).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- Gemini ---------------------------------------------------------------
# The API key is never hardcoded; it is only read from the environment.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Model names are env vars so a deprecated model can be swapped without code changes.
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))  # 768 is a good size/quality trade-off

# --- Paths ----------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(PROJECT_ROOT / "chroma_db")))
COLLECTION_NAME = "insurance_docs"

# --- Chunking (measured in characters, not tokens, to keep it simple) -------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))  # roughly one policy clause
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))  # so a clause split in two is still findable

# --- Retrieval and graph behaviour -----------------------------------------
TOP_K = int(os.getenv("TOP_K", "5"))
# Cosine similarity (0..1) of the best chunk below which retrieval counts as "weak".
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.55"))
# Model confidence below which we do not trust an answer.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))
# How many times the graph may rewrite the query and retrieve again.
MAX_REWRITES = int(os.getenv("MAX_REWRITES", "1"))
