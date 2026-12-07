# RAG

A retrieval-augmented generation system for querying PDF documents using the Gemini API.

## TODO

- [ ] Define configuration loading (`src/config.py`)
- [ ] Implement Gemini LLM wrapper (`src/llm.py`)
- [ ] Implement PDF ingestion and chunking into Chroma (`src/ingest.py`)
- [ ] Implement retrieval from the vector store (`src/retrieve.py`)
- [ ] Build the RAG pipeline graph (`src/graph.py`)
- [ ] Build the CLI entrypoint (`src/cli.py`)
- [ ] Add evaluation questions and runner (`eval/`)
- [ ] Write tests (`tests/`)
- [ ] Fill in CI workflow (`.github/workflows/ci.yml`)
- [ ] Add dependencies to `requirements.txt`
