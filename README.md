# Company Policy Q&A Assistant

A fictional-policy RAG assessment project for Kestrel Nova Ltd. The company and policy content are fictional and provided for recruitment assessment only.

## Current implementation status

- [x] Initial repository scaffold and source data copied from the candidate pack.
- [x] Public request/response schemas and contract-oriented API shell.
- [x] Health endpoint and validation error shape.
- [x] Section-aware policy ingestion with source metadata and citable text.
- [x] BM25 + optional dense retrieval with reciprocal-rank fusion.
- [x] OpenAI-compatible chat-completion adapter, structured-output parsing, and quote validation.
- [x] `/ask` orchestration with fail-closed errors and deterministic no-evidence refusal.
- [ ] Dense-index validation on the actual embedding model, refusal calibration, full evaluation, and final results.

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'
cp .env.example .env
```

Configure `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in your local `.env` for an OpenAI-compatible chat-completions endpoint. The default base URL is `https://api.openai.com/v1`. Do not put real credentials in `.env.example` or commit `.env`; it is ignored by Git. The LLM request timeout defaults to 35 seconds and is configurable with `LLM_TIMEOUT_SECONDS` (1–50 seconds).

## Run

```bash
python -m app.main
```

The service listens on `0.0.0.0:8000` by default. Set `PORT` to use a different port.

```bash
curl -i http://localhost:8000/health
curl -i -H 'Content-Type: application/json' \\
  -d '{"question":"How much paternity leave do I get?"}' \\
  http://localhost:8000/ask
```

`/ask` now runs retrieval, calls the configured OpenAI-compatible model, and validates the returned citations. Until a real `LLM_API_KEY` and `LLM_MODEL` are configured, it returns HTTP 500 with an `error` object; this must not be mistaken for a completed refusal response. With no lexical evidence, it returns the contract-compliant refusal without calling the model.

## Build the policy manifest

```bash
python scripts/build_index.py
```

This writes an inspectable JSONL manifest of numbered policy sections. It preserves exact source text and a SHA-256 fingerprint for each source policy.

## Retrieval development

The lexical BM25 path runs without a model download:

```bash
python scripts/inspect_retrieval.py "How many unused leave days can I carry over?"
```

For dense semantic retrieval, install the optional dependency and build local embeddings:

```bash
python -m pip install -e '.[rag]'
python scripts/build_embeddings.py
python scripts/inspect_retrieval.py "I am a new dad; what time off can I take?" --dense
```

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`. Embeddings are generated offline, are tied to the configured model name, and include source fingerprints so stale vectors are rejected after policy edits. Hybrid rankings use reciprocal-rank fusion (RRF); retrieval scores are not treated as calibrated confidence. Refusal behavior still needs evaluation against answerable and unsupported questions before relying on it in `/ask`.

## Tests

```bash
pytest
```

## Data and contract

- `data/policies/`: the ten Markdown source policies.
- `data/test_questions.csv`: the supplied evaluation questions.
- `API_CONTRACT.md`: the API and evaluation requirements copied from the project pack.
