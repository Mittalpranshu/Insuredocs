# InsureDocs Agent

A small retrieval-augmented generation (RAG) agent that answers questions about health insurance policy PDFs. It cites the exact file and page for every answer, and it refuses or hands off to a human when the evidence is weak instead of guessing.

Built with **LangGraph** (the workflow), **Gemini** via the official `google-genai` SDK (embeddings, answers, judging), **ChromaDB** (local vector store) and **pypdf**. It has a CLI, a basic Streamlit web page (`app.py`), an evaluation script and offline tests.

## Architecture

```mermaid
flowchart TD
    Q([question]) --> R[retrieve<br/>top-k chunks from Chroma]
    R --> G{grade_retrieval<br/>best score >= threshold?}
    G -- weak, retries left --> W[rewrite_query<br/>Gemini rewrites the search query]
    G -- ok, or no retries left --> A[answer<br/>Gemini JSON answer from chunks only<br/>+ citation check in code]
    W --> R
    A -- confident and cited --> OK([answered])
    A -- no evidence or low confidence, retries left --> W
    A -- no evidence, no retries left --> REF([refused_no_evidence])
    A -- low confidence, no retries left --> H[human_review<br/>no answer, top chunks attached]
    H --> HR([needs_human_review])
```

## Project structure

| Path | What it does |
|------|--------------|
| `src/config.py` | Loads `.env`; all tunable constants (chunk size, top-k, thresholds, model names) |
| `src/llm.py` | Thin Gemini wrapper: `embed()`, `generate()`, `generate_json()` with retry on rate limits |
| `src/ingest.py` | PDF to pages to overlapping chunks to embeddings to Chroma. Idempotent |
| `src/retrieve.py` | Embeds the query and returns the top-k chunks with similarity score, source and page |
| `src/graph.py` | The LangGraph state machine shown above |
| `src/cli.py` | Command line: prints the answer, citations and path through the graph |
| `app.py` | Streamlit web page over the same graph |
| `eval/questions.json` | The evaluation questions |
| `eval/run_eval.py` | Runs the questions through the graph and reports metrics |
| `tests/` | pytest suite with a mocked LLM and a tiny fake corpus, fully offline |
| `data/` | Your PDFs (not committed) |
| `.github/workflows/ci.yml` | Runs the tests on every push and pull request |

### Graph state

`question`, `rewritten_question`, `chunks`, `retrieval_weak`, `answer`, `citations`, `confidence`, `attempts`, `status`, `trace`.
`trace` uses a LangGraph reducer (`operator.add`), so every node appends one log line and the full path of each run is kept. The same lines are also sent to Python's `logging` module.

### Guardrails

- The answer prompt allows **only** the retrieved chunks as evidence and asks for `answerable: false` when they don't contain the answer.
- The model's JSON is validated. If it is invalid, the call is retried once; if it fails again, the result is treated as low confidence.
- **Citations are verified in code.** Every cited chunk id must be one of the chunks actually retrieved. Unknown ids are dropped and each one halves the confidence. An answer left with no valid citation gets confidence 0 and is never returned as `answered`.
- `needs_human_review` never includes a generated answer, only the top evidence chunks.

## Setup

You need Python 3.11+ and a Gemini API key (from Google AI Studio). Put your PDFs in `data/`. They are git-ignored because they are third-party insurer documents.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # then edit .env and set GEMINI_API_KEY
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then edit .env and set GEMINI_API_KEY
```

If PowerShell blocks the activation script, skip it and use `.venv\Scripts\python` in place of `python` (for example `.venv\Scripts\python -m streamlit run app.py`).

**Use it**

```bash
python -m src.ingest                                   # build the vector store (safe to re-run)
python -m src.cli "What is the grace period in the SBI policy?"
python -m src.cli -v "..."                             # same, with step-by-step logs
streamlit run app.py                                   # web page at http://localhost:8501
python -m eval.run_eval                                # run the evaluation (uses the API)
pytest -q                                              # run the offline tests
```

Model names are environment variables (`GEN_MODEL`, default `gemini-3.8-flash`; `EMBED_MODEL`, default `gemini-embedding-2`), so you can switch models without code changes. If `gemini-3.8-flash` returns `503 high demand`, try again later or set `GEN_MODEL=gemini-3.5-flash-lite`.

Delete `chroma_db/` and ingest again whenever you change `EMBED_MODEL` or the chunking settings. Ingest skips chunk ids that already exist, so it won't replace old vectors on its own.

**Free tier note:** the embedding quota is about 30k tokens per minute, so the first ingest takes a few minutes. The code waits for as long as the API asks and stores each batch as soon as it is embedded, so an interrupted run resumes where it stopped.

## Design decisions

- **Chunking: 1,000 characters with 200 overlap, per page.** About one policy clause per chunk. Chunking page by page keeps the page number exact for citations. The overlap means a clause cut at a boundary still appears whole in the next chunk. Characters instead of tokens keeps the code dependency-free and easy to explain.
- **Header removal and document titles.** Lines that repeat on at least half the pages of a PDF (company name, address, UIN) are removed before chunking. Before this, the repeated header dominated the first chunk of every page, so a question mentioning "SBI" retrieved 5 header chunks and none of the actual clauses. The first header line becomes the document title, which is put in front of every chunk (`SBI General Insurance Company | ...`), so a clause from mid-page still says which policy it belongs to.
- **Deterministic chunk ids** (`file::p<page>::c<index>`). Re-running ingest skips ids already stored, so nothing is duplicated or embedded twice.
- **Retrieval threshold: 0.55 cosine similarity** for the best chunk. Below it, the agent rewrites the query before answering. This is an untuned starting value and is too low for these documents: no evaluation question scored under it (see Results). Something near 0.75 would separate the two groups on this small set, but should be checked on new questions first.
- **Confidence threshold: 0.6.** The model's self-reported confidence is a rough signal, so it is combined with the code-level citation check rather than trusted alone.
- **Retry limit: 1 rewrite.** One rewrite is meant to fix vocabulary mismatches (for example "pay late" vs "grace period"). More loops add cost and latency with diminishing returns, and the graph must always terminate.
- **Refusing beats guessing.** In insurance, a confident wrong answer about a waiting period or sub-limit can lead someone to a rejected claim. A refusal or a human handoff costs a little time; a hallucinated policy term can cost real money and trust. The agent is therefore built to say "the documents don't cover this" or escalate.
- **No LangChain wrappers.** The SDK is called directly in `src/llm.py`, so every API call is visible and easy to explain, and tests replace that one module.

## Evaluation

`eval/questions.json` has 20 questions: 15 answerable (with expected answer and source file) and 5 deliberately unanswerable. **These were drafted from the PDFs and still need manual verification** (each item is marked `"status": "DRAFT - verify against the PDFs"`). Change the status to `"verified"` once you have checked an item.

`python -m eval.run_eval` reports:

- **Answer accuracy**: answerable questions that Gemini (as judge, strict yes/no rubric, temperature 0) rates as matching the expected answer. Unanswered counts as wrong.
- **Citation correctness**: answered questions where at least one citation is from the expected source file.
- **Correct-refusal rate**: unanswerable questions where the agent gave no answer (`refused_no_evidence` or `needs_human_review`).
- **Status distribution** across all runs.

It prints a Markdown table and writes full per-question results, including traces, to `eval/results.json`. Results are saved after every question, so if a quota error stops the run, `python -m eval.run_eval --resume` continues it.

## Results

Run on 7 December 2026 with `GEN_MODEL=gemini-3.5-flash-lite` and `EMBED_MODEL=gemini-embedding-2`, over 3 policy PDFs (286 chunks).

**These figures are preliminary:** the expected answers were drafted with AI assistance and have not yet been manually verified.

| Metric | Result |
|--------|--------|
| Answer accuracy (answerable) | 14/15 (93%) |
| Citation correctness (answered) | 15/15 (100%) |
| Correct-refusal rate (unanswerable) | 5/5 (100%) |
| Status distribution | answered: 15, refused_no_evidence: 5 |

- **The one miss (q15):** the agent gave the correct 25% maximum cumulative bonus, but the expected answer also requires the 5% yearly rate, which the question does not ask for.
- **What the evaluation caught:** an earlier run scored 13/15 because the model wrapped a correct chunk id in square brackets and the citation check rejected it, sending a good answer to human review. The figures above are from the full re-run after that fix.
- **Retrieval scores:** the best score on the first search was 0.758 to 0.851 for answerable questions and 0.646 to 0.743 for unanswerable ones.

## Limitations

- **Small, draft eval set.** 20 questions can't give statistically strong numbers, and the expected answers still need manual verification.
- **LLM as judge.** The judge can be wrong, especially on partially correct answers. The Gemini docs also say Gemini 3.6+ models ignore custom `temperature`, so judge verdicts may not be perfectly repeatable between runs.
- **Self-reported confidence** from the model is not calibrated. It is one signal among several, not a probability. On a refusal it means confidence that the documents don't cover the question.
- **The citation check is shallow.** It proves a cited chunk was retrieved, not that the chunk supports the answer.
- **Changed PDFs are not detected.** Ingest skips by chunk id, so after replacing a file under the same name, delete `chroma_db/` and ingest again.
- **Human review is only a status.** There is no review queue or screen for a person to respond.
- **PDF text extraction** with pypdf loses table structure (premium tables, sub-limit grids). Scanned PDFs would need OCR.
- **Character-based chunking** can split a clause from its heading, and there is no re-ranking step.
- **Thresholds are not tuned.** The retrieval threshold depends on the embedding model and should be calibrated on real score distributions.
- **Document titles are heuristic.** The title is the first repeated header line, which is the insurer name rather than the product name (for example "National Insurance Co. Ltd.", not "National Mediclaim Policy").
- **Similar policies can be confused.** Several documents use the same terms (grace period, cumulative bonus), so questions should name the policy. Retrieval does not filter by document.
- **Not financial or legal advice.** The policy wording and the insurer have the final say.
