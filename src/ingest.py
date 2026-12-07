"""Ingestion: PDFs -> page text -> overlapping chunks -> embeddings -> Chroma.

Run it with:  python -m src.ingest

Each chunk gets a deterministic id built from (file, page, chunk index), for
example "policy.pdf::p3::c1". Because the id is stable, re-running ingest
finds the chunks that already exist and skips them, so nothing is duplicated
and nothing is re-embedded (which also saves API calls).
"""

import logging
import re
from collections import Counter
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


def find_boilerplate(pages: list[tuple[int, str]]) -> set[str]:
    """Lines that repeat on at least half of the pages: page headers and footers.

    Insurer PDFs repeat the company name and address on every page. Left in,
    that text dominates the first chunk of each page and pulls those chunks to
    the top of any search that mentions the insurer.
    """
    if len(pages) < 3:
        return set()
    counts = Counter(line for _, text in pages for line in {x.strip() for x in text.splitlines() if x.strip()})
    return {line for line, n in counts.items() if n >= len(pages) / 2}


def remove_lines(text: str, lines_to_drop: set[str]) -> str:
    return "\n".join(line for line in text.splitlines() if line.strip() not in lines_to_drop)


def document_title(pages: list[tuple[int, str]], boilerplate: set[str], fallback: str) -> str:
    """A short label for the document: the first header line on page 1.

    Some PDFs draw bold text several times, giving "Name Name Name"; the regex
    keeps a single copy of a phrase that is immediately repeated.
    """
    first_page = pages[0][1] if pages else ""
    for line in first_page.splitlines():
        if line.strip() in boilerplate:
            line = " ".join(line.split())
            repeated = re.match(r"(.{10,}?)(?:\s*\1)+", line)
            return (repeated.group(1) if repeated else line)[:80]
    return fallback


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


def ingest_documents(documents: dict[str, list[tuple[int, str]]], collection,
                     titles: dict[str, str] | None = None) -> int:
    """Chunk, embed and store pre-extracted pages. Returns how many chunks were added.

    `documents` maps a source file name to its [(page_number, text), ...].
    `titles` optionally maps a source to a document title that is put in front
    of every chunk, so a chunk from the middle of a page still says which
    policy it comes from (helps both retrieval and the answering model).
    Kept separate from PDF reading so tests can feed in a fake corpus.
    """
    titles = titles or {}
    ids, texts, metadatas = [], [], []
    for source, pages in documents.items():
        for page_number, page_text in pages:
            for i, chunk in enumerate(chunk_text(page_text)):
                ids.append(f"{source}::p{page_number}::c{i}")
                texts.append(f"{titles[source]} | {chunk}" if source in titles else chunk)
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
    documents, titles = {}, {}
    for pdf in pdfs:
        pages = load_pdf_pages(pdf)
        boilerplate = find_boilerplate(pages)
        titles[pdf.name] = document_title(pages, boilerplate, fallback=pdf.stem)
        documents[pdf.name] = [(n, remove_lines(text, boilerplate)) for n, text in pages]
        logger.info("Loaded %s (%d pages, %d header lines removed, title %r)",
                    pdf.name, len(pages), len(boilerplate), titles[pdf.name])
    collection = get_collection(chroma_dir)
    added = ingest_documents(documents, collection, titles)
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
