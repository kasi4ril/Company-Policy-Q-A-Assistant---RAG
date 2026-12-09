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

Set `LLM_API_KEY` in your local `.env`. The example uses `openai/gpt-oss-120b` on Groq. Set `LLM_BASE_URL` and `LLM_MODEL` to use another OpenAI-compatible provider. Keep credentials in your local `.env` or process environment.

## Build indexes

```bash
python3 scripts/build_index.py
python3 scripts/build_embeddings.py
```

- `build_index.py` writes an inspectable JSONL manifest (`indexes/policy_sections.jsonl`) of numbered policy sections with SHA-256 source fingerprints.
- `build_embeddings.py` writes local vectors to `indexes/policy_embeddings.jsonl` using `sentence-transformers/all-MiniLM-L6-v2`. The first run downloads the model. Later runs reuse the cached weights.

## Run

```bash
python3 -m app.main
```

The service listens on `0.0.0.0:8000` by default. Set `PORT` to use a different port.

```bash
curl -i http://localhost:8000/health
curl -i -H 'Content-Type: application/json' \
  -d '{"question": "How much paternity leave do I get?"}' \
  http://localhost:8000/ask
```

`POST /ask` accepts a JSON `question` of 1–1000 characters and echoes it exactly. Answers include the policy document ID, section number, and a source quote. Refusals return `answered: false` and `citations: []`. Invalid questions return JSON `422` errors. Internal failures and timeouts return JSON `500` errors.

`/ask` gives the answering pipeline 59 seconds so the server has time to return the response within 60 seconds. The provider's network timeout defaults to 35 seconds and is configurable with `LLM_TIMEOUT_SECONDS` (1–50 seconds).

### Test in a browser

With the server running, open the interactive API docs. [Swagger UI on port 8000](http://127.0.0.1:8000/docs)

If port `8000` is in use, start the server with `PORT=8001 python3 -m app.main`. [Swagger UI on port 8001](http://127.0.0.1:8001/docs)

1. Expand **POST /ask** and click **Try it out**.
2. Enter this JSON in the request body.

   ```json
   {
     "question": "How much paternity leave do I get?"
   }
   ```

3. Click **Execute**. Under **Server response**, expect HTTP `200`, `answered: true`, and an answer of 10 working days with a citation to `08_parental_leave_policy`, section `2`.
4. To test a refusal, submit `{"question": "Can I bring my dog to the office?"}`. Expect HTTP `200`, `answered: false`, and `citations: []`.

## Models used

- **Generation (LLM):** `openai/gpt-oss-120b` via Groq's OpenAI-compatible `/chat/completions` API. `temperature=0` reduces variation across runs.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional local sentence embeddings; fast, zero-cost, and runs offline without API calls).

## Design choices

- **Section-aware chunking (`app/ingestion/chunking.py`):** Policies are split on top-level numbered Markdown headings (`## <n>. <title>`) rather than fixed token windows. Each chunk maps cleanly to one `doc_id#section` citation and keeps complete rules together without cutting mid-bullet.
- **Hybrid retrieval with Reciprocal Rank Fusion (`app/services/retrieval.py`):** Combines lexical BM25 (exact policy terms, numbers, and acronyms like `NGN` or `TOIL`) with dense cosine similarity (paraphrases and semantic matches) via RRF (`k=60`). Using rank fusion avoids brittle score-scale calibration between BM25 and cosine similarity.
- **Retrieval count:** The full question retrieves up to five sections. Up to two explicitly phrased follow-up questions each retrieve two additional sections. Removing duplicates keeps the prompt compact and lets each part surface its own evidence, such as the hotel limit and claim approval rules in Q11.
- **Fail-closed refusal and citation verification (`app/services/citations.py`, `app/services/prompts.py`):**
  - If retrieval returns zero lexical/dense matches, `/ask` immediately returns `answered: false` with `citations: []` without calling the LLM.
  - Otherwise, the prompt requires evidence for each part, preserves policy exceptions and qualifications, and cites only the sections used. All refusals use the same message and an empty citation list.
  - Every returned citation is checked programmatically to confirm `(doc_id, section)` was retrieved and `quote` appears verbatim in that section (ignoring `*`, `#`, `-`, and extra whitespace). Provider or validation failures raise HTTP `500` rather than masquerading as a `200` refusal.

## Evaluation and tests

Run unit and integration tests:

```bash
python3 -m pytest
```

Run the 15 supplied questions through the same `/ask` endpoint. Use a separate output file for a new run, review the answers against the policies, and fill `outcome` and `notes` before replacing `results.csv`.

```bash
python3 scripts/evaluate.py --output results.run.csv
# Or against a running server:
python3 scripts/evaluate.py --base-url http://localhost:8000 --output results.run.csv
```

## Project files

- `data/policies/`: the ten Markdown source policies.
- `data/test_questions.csv`: the supplied evaluation questions.
- `results.csv`: evaluated outputs, citations, and audited outcomes for all 15 test questions.

## Evaluation summary

The live evaluation used `openai/gpt-oss-120b` on Groq with the local embedding index.

- **11 correct answers**
- **3 correct refusals**
- **1 failure** on Q12. The answer gave the correct certification repayment amount and salary deduction condition. It omitted that the payout covers accrued unused leave from the current year.
