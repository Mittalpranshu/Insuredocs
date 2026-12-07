"""Retrieval: embed the question and return the top-k most similar chunks."""

import logging
from pathlib import Path

from src import config, llm
from src.ingest import get_collection

logger = logging.getLogger(__name__)


def search(query: str, top_k: int | None = None, chroma_dir: Path | None = None) -> list[dict]:
    """Return chunks sorted from most to least similar.

    Each chunk is a dict: {id, text, source, page, score}, where score is the
    cosine similarity (1 - cosine distance), so higher means more relevant.
    """
    collection = get_collection(chroma_dir)
    if collection.count() == 0:
        logger.warning("The vector store is empty. Run `python -m src.ingest` first.")
        return []

    query_vector = llm.embed([query], kind="query")[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k or config.TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    # Chroma returns one list per query; we sent a single query, hence [0].
    chunks = [
        {
            "id": chunk_id,
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "score": round(1 - distance, 4),
        }
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
    chunks.sort(key=lambda c: c["score"], reverse=True)
    return chunks
