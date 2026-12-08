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
- [x] Dense-index build, 15-question evaluation (`results.csv`), and final audit.

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python3 -m pip install -e '.[dev,rag]'
cp .env.example .env
```

Configure `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in your local `.env` for an OpenAI-compatible chat-completions endpoint (for example Groq at `https://api.groq.com/openai/v1`). Do not put real credentials in `.env.example` or commit `.env`; it is ignored by Git. The LLM request timeout defaults to 35 seconds and is configurable with `LLM_TIMEOUT_SECONDS` (1–50 seconds).

## Build indexes

```bash
python3 scripts/build_index.py
python3 scripts/build_embeddings.py
```

- `build_index.py` writes an inspectable JSONL manifest (`indexes/policy_sections.jsonl`) of numbered policy sections with SHA-256 source fingerprints.
- `build_embeddings.py` embeds those sections offline into `indexes/policy_embeddings.jsonl` using `sentence-transformers/all-MiniLM-L6-v2`.

## Run

```bash
python3 -m app.main
```

The service listens on `0.0.0.0:8000` by default. Set `PORT` to use a different port.

```bash
curl -i http://localhost:8000/health
curl -i -H 'Content-Type: application/json' \
  -d '{"question":"How much paternity leave do I get?"}' \
  http://localhost:8000/ask
```

## Models used

- **Generation (LLM):** `openai/gpt-oss-120b` via Groq's OpenAI-compatible `/chat/completions` API (`temperature=0` for deterministic JSON output and verbatim quote copying).
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional local sentence embeddings; fast, zero-cost, and runs offline without API calls).

## Design choices

- **Section-aware chunking (`app/ingestion/chunking.py`):** Policies are split on top-level numbered Markdown headings (`## <n>. <title>`) rather than fixed token windows. Each chunk maps cleanly to one `doc_id#section` citation and keeps complete rules together without cutting mid-bullet.
- **Hybrid retrieval with Reciprocal Rank Fusion (`app/services/retrieval.py`):** Combines lexical BM25 (exact policy terms, numbers, and acronyms like `NGN` or `TOIL`) with dense cosine similarity (paraphrases and semantic matches) via RRF (`k=60`). Using rank fusion avoids brittle score-scale calibration between BM25 and cosine similarity.
- **Retrieval count (`top_k=5` in `app/services/answer_service.py`):** Five sections provide enough context for multi-document questions (such as certification repayment + final-pay leave payout in Q12) while keeping prompts compact and under free-tier token limits. Trade-off: on Q11, a competing NGN-heavy section (`07_learning_and_development_policy#4`) displaced `05_expense_reimbursement_policy#3` from the top 5.
- **Fail-closed refusal and citation verification (`app/services/citations.py`, `app/services/prompts.py`):**
  - If retrieval returns zero lexical/dense matches, `/ask` immediately returns `answered: false` with `citations: []` without calling the LLM.
  - Otherwise, the prompt instructs the model to answer only from the retrieved sections and refuse if any part of the question is unsupported.
  - Every returned citation is checked programmatically to confirm `(doc_id, section)` was retrieved and `quote` appears verbatim in that section (ignoring `*`, `#`, `-`, and extra whitespace). Provider or validation failures raise HTTP `500` rather than masquerading as a `200` refusal.

## Evaluation and tests

Run unit and integration tests:

```bash
pytest
```

Run the 15-question contract evaluation (`data/test_questions.csv` -> `results.csv`):

```bash
python3 scripts/evaluate.py
# Or against a running server:
python3 scripts/evaluate.py --base-url http://localhost:8000
```

## Data and contract

- `data/policies/`: the ten Markdown source policies.
- `data/test_questions.csv`: the supplied evaluation questions.
- `API_CONTRACT.md`: the API and evaluation requirements copied from the project pack.
- `results.csv`: evaluated outputs, citations, and audited outcomes for all 15 test questions.

## Evaluation summary

- **Correct answers:** 11
- **Correct refusals:** 3
- **Failures:** 1 (`wrong_refusal` on Q11 — retrieved `04_business_travel_policy#4` but missed `05_expense_reimbursement_policy#3` within `top_k=5`)
