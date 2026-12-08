# Engineering Write-Up: Company Policy Q&A Assistant

**Author:** Shwarji Khatang  
**System:** Kestrel Nova Ltd — Policy Q&A RAG API (`POST /ask`)  
**Stack:** FastAPI · Hybrid Retrieval (BM25 + `sentence-transformers/all-MiniLM-L6-v2` via RRF) · `openai/gpt-oss-120b` (Groq)

---

## 1. Evaluation Overview

All 15 questions from `data/test_questions.csv` were evaluated end-to-end against `POST /ask` using `scripts/evaluate.py` (results audited in `results.csv`):

| Category | Count | Questions |
| :--- | :---: | :--- |
| **Correct answers** | **11** | Q1–Q10, Q12 |
| **Correct refusals** | **3** | Q13 (pension), Q14 (dog in office), Q15 (stock vesting) |
| **Failures (`wrong_refusal`)** | **1** | Q11 (domestic hotel limit + claim approval) |

Single-document factual lookups (Q1–Q10), the multi-document certification repayment + final-pay leave calculation (Q12), and all three out-of-scope refusals (Q13–Q15) passed with verbatim, contract-verified citations.

---

## 2. Where the Assistant Failed (Root-Cause Analysis)

### Failure Case: Q11 (`wrong_refusal`)
- **Question:** *"I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?"*
- **Expected answer:** Yes — domestic hotels are capped at NGN 80,000 per night (`04_business_travel_policy#4`), and items above NGN 50,000 require both line manager and Finance approval (`05_expense_reimbursement_policy#3`).
- **Observed output:** `answered: false` (*"The policy documents do not contain information about this."*).
- **Root cause (verified via `scripts/inspect_retrieval.py --dense`):**
  With `top_k=5`, hybrid RRF returned:
  1. `04_business_travel_policy#4` (Accommodation — hotel limit)
  2. `04_business_travel_policy#5` (Per diem)
  3. `05_expense_reimbursement_policy#5` (Limits and exclusions)
  4. `07_learning_and_development_policy#4` (Repayment — matched `NGN` and numeric tokens)
  5. `05_expense_reimbursement_policy#2` (Submitting claims)

  The required approval rule (`05_expense_reimbursement_policy#3`) did not make the top 5. Because the system prompt instructs the model to refuse rather than guess whenever any part of a question lacks retrieved evidence, the model failed closed and refused the entire question.

### Secondary Retrieval Observation
On colloquial queries with low lexical overlap (e.g., *"I am a new dad; what time off can I take?"*), `08_parental_leave_policy#5` ranked #3 behind `10_working_hours_and_overtime_policy#2` and `#3`, showing that equal-weight RRF can let generic keyword matches (`time`, `off`, `take`) outrank semantic paraphrases.

---

## 3. What I Would Improve Next

1. **Two-stage retrieval (broad recall + cross-encoder reranking):**
   Retrieve `top_k=15` candidates from hybrid RRF and rerank down to `5` with a lightweight cross-encoder (e.g., `ms-marco-MiniLM-L-6-v2`). This preserves a compact prompt while preventing tangential matches (like `07_learning_and_development_policy#4` on Q11) from crowding out the exact approval section.
2. **Sub-query decomposition for compound questions:**
   Detect multi-part questions (e.g., *"Is that within the limit, and who needs to approve my claim?"*) and run retrieval per sub-question before merging deduplicated sections. That gives each sub-question its own retrieval budget instead of competing for 5 shared slots.
3. **Retrieval recall regression tests:**
   Add deterministic unit/integration assertions in `tests/` checking `recall@5` on known multi-document queries (including Q11 and Q12) so retrieval tuning can be verified without spending LLM tokens.
4. **Provider-level rate-limit handling:**
   Currently, `scripts/evaluate.py` handles free-tier rate limits via `--delay` and retries, while `OpenAICompatibleChatClient` fails immediately on HTTP `429`. Adding bounded `Retry-After` / exponential backoff inside `app/services/generation.py` (within the 60-second API budget) would make the live endpoint more resilient under concurrent load.

---

## 4. Known Limitations

- **Fixed `top_k=5` context window:** Compound questions spanning more than two sections or sharing common tokens (`NGN`, `days`, `approval`) can miss one of the required sections.
- **Un-calibrated RRF scores:** Reciprocal Rank Fusion combines rank positions rather than calibrated probabilities; it cannot distinguish a strong match from a weak one on its own, so refusal quality still relies heavily on the LLM prompt for queries that have partial lexical overlap.
- **Heading-dependent chunking:** `app/ingestion/chunking.py` splits policies on top-level numbered headings (`## <n>. <title>`). Policies without that structure would require a fallback splitter.
- **Static local indexes:** `indexes/policy_sections.jsonl` and `indexes/policy_embeddings.jsonl` are built offline and validated via SHA-256 source fingerprints; any edit to `data/policies/` requires re-running `build_index.py` and `build_embeddings.py`.
- **Free-tier LLM throughput:** Burst requests against Groq's free tier can trigger `429 Too Many Requests` (observed during initial unpaced batch evaluation on Q8–Q15).
