"""Ingestion: PDFs -> page text -> overlapping chunks -> embeddings -> Chroma.

Run it with:  python -m src.ingest

Each chunk gets a deterministic id built from (file, page, chunk index), for
example "policy.pdf::p3::c1". Because the id is stable, re-running ingest
finds the chunks that already exist and skips them, so nothing is duplicated
and nothing is re-embedded (which also saves API calls).
"""

import logging
from pathlib import Path

import chromadb
from pypdf import PdfReader

from src import config, llm

logger = logging.getLogger(__name__)


def get_collection(chroma_dir: Path | None = None):
    """Open (or create) the persistent Chroma collection.

    embedding_function=None because we compute embeddings ourselves with
    Gemini; cosine space so that 1 - distance is a similarity in 0..1.
    """
    client = chromadb.PersistentClient(path=str(chroma_dir or config.CHROMA_DIR))
    return client.get_or_create_collection(
        config.COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


def load_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] with 1-based page numbers."""
    reader = PdfReader(str(path))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split text into windows of `size` characters that overlap by `overlap`.

    The overlap means a sentence cut at a chunk boundary still appears whole
    in the neighbouring chunk.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())  # collapse the messy whitespace PDFs produce
    if not text:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunks.append(text[start : start + size])
        if start + size >= len(text):  # this window already reached the end
            break
    return chunks


def ingest_documents(documents: dict[str, list[tuple[int, str]]], collection) -> int:
    """Chunk, embed and store pre-extracted pages. Returns how many chunks were added.

    `documents` maps a source file name to its [(page_number, text), ...].
    Kept separate from PDF reading so tests can feed in a fake corpus.
    """
    ids, texts, metadatas = [], [], []
    for source, pages in documents.items():
        for page_number, page_text in pages:
            for i, chunk in enumerate(chunk_text(page_text)):
                ids.append(f"{source}::p{page_number}::c{i}")
                texts.append(chunk)
                metadatas.append({"source": source, "page": page_number, "chunk_id": i})

    if not ids:
        return 0

    # Idempotency: only embed chunks whose id is not already stored.
    existing = set(collection.get(ids=ids)["ids"])
    new = [k for k, chunk_id in enumerate(ids) if chunk_id not in existing]
    logger.info("%d chunks total, %d already stored, %d new", len(ids), len(existing), len(new))
    if not new:
        return 0

    # Embed and store one batch at a time, so if the run stops (for example on
    # a quota error) the stored batches are kept and a re-run resumes from there.
    for start in range(0, len(new), llm.EMBED_BATCH_SIZE):
        batch = new[start : start + llm.EMBED_BATCH_SIZE]
        batch_texts = [texts[k] for k in batch]
        collection.upsert(
            ids=[ids[k] for k in batch],
            documents=batch_texts,
            metadatas=[metadatas[k] for k in batch],
            embeddings=llm.embed(batch_texts, kind="document"),
        )
        logger.info("Stored %d/%d new chunks", start + len(batch), len(new))
    return len(new)


def ingest_dir(data_dir: Path | None = None, chroma_dir: Path | None = None) -> int:
    """Ingest every PDF in data_dir. Returns the number of new chunks."""
    data_dir = data_dir or config.DATA_DIR
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        logger.warning("No PDFs found in %s", data_dir)
        return 0
    documents = {pdf.name: load_pdf_pages(pdf) for pdf in pdfs}
    for name, pages in documents.items():
        logger.info("Loaded %s (%d pages)", name, len(pages))
    collection = get_collection(chroma_dir)
    added = ingest_documents(documents, collection)
    logger.info("Done: %d new chunks, %d chunks in the store", added, collection.count())
    return added


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2"):  # the SDK's HTTP client logs every request
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        ingest_dir()
    except llm.MissingAPIKeyError as exc:
        raise SystemExit(f"Error: {exc}")
