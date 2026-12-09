# Engineering Write-Up: Company Policy Q&A Assistant

**Author:** Shwarji Khatang  
**System:** Kestrel Nova Ltd — Policy Q&A RAG API (`POST /ask`)  
**Stack:** FastAPI · Hybrid Retrieval (BM25 + `sentence-transformers/all-MiniLM-L6-v2` via RRF) · `openai/gpt-oss-120b` (Groq)

---

## 1. Evaluation Overview

The final run sent all 15 supplied questions through `POST /ask` using `scripts/evaluate.py` and the configured Groq model. Each response in `results.csv` was reviewed against the cited policy sections.

| Category | Count | Questions |
| :--- | :---: | :--- |
| **Correct answers** | **11** | Q1–Q11 |
| **Correct refusals** | **3** | Q13 (pension), Q14 (dog in office), Q15 (stock vesting) |
| **Failures (`partially_correct`)** | **1** | Q12 (certification repayment and unused annual leave) |

Q11 answered both parts with separate citations for the domestic hotel limit and the expense approval threshold. All three out-of-scope questions returned an empty citation list.

### Browser testing

Swagger UI at `/docs` provides a manual check of `POST /ask`. Use **Try it out** to submit the paternity leave question and check for a cited answer. Submit the dog-in-office question to check for `answered: false` and an empty citation list. [Browser walkthrough in the README](README.md#test-in-a-browser)

---

## 2. Evaluation Findings

### Q11 in the Initial Run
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

The revised retrieval keeps the five highest-ranked results for the full question and adds up to two sections for each explicit follow-up. The approval clause on its own ranked `05_expense_reimbursement_policy#3` second. The final response cited that section alongside `04_business_travel_policy#4`.

### Q12 in the Final Run

The answer correctly calculated the NGN 150,000 repayment and explained that it is deducted from final salary where possible. It cited the correct leave payout section and gave the correct rate, while omitting that the policy covers accrued unused leave **for the current year**. The evaluation marks that answer `partially_correct`.

### Secondary Retrieval Observation
On colloquial queries with low lexical overlap (e.g., *"I am a new dad; what time off can I take?"*), `08_parental_leave_policy#5` ranked #3 behind `10_working_hours_and_overtime_policy#2` and `#3`, showing that equal-weight RRF can let generic keyword matches (`time`, `off`, `take`) outrank semantic paraphrases.

---

## 3. What I Would Improve Next

1. **Two-stage retrieval (broad recall + cross-encoder reranking):**
   Retrieve `top_k=15` candidates from hybrid RRF and rerank down to `5` with a lightweight cross-encoder (e.g., `ms-marco-MiniLM-L-6-v2`). This preserves a compact prompt while preventing tangential matches (like `07_learning_and_development_policy#4` on Q11) from crowding out the exact approval section.
2. **Context for follow-up questions.** Carry relevant nouns from the full question into follow-ups that use pronouns or omit the policy topic. A follow-up such as *"when do I have to use them?"* needs the earlier reference to carried-over leave.
3. **Retrieval recall regression tests:**
   Assert that the combined evidence contains all required sections for multi-document queries such as Q11 and Q12 so retrieval tuning can be verified without LLM calls.
4. **Provider-level rate-limit handling:**
   Currently, `scripts/evaluate.py` handles free-tier rate limits via `--delay` and retries, while `OpenAICompatibleChatClient` fails immediately on HTTP `429`. Adding bounded `Retry-After` / exponential backoff inside `app/services/generation.py` (within the 60-second API budget) would make the live endpoint more resilient under concurrent load.

---

## 4. Known Limitations

- **Limited retrieval window.** The full question contributes up to five sections, and up to two follow-ups contribute two sections each. Very broad questions or implicit follow-ups can still miss evidence.
- **Policy qualifications.** Quote validation confirms that cited text appears in the retrieved section. The answer can still omit a material condition, as Q12 shows.
- **Un-calibrated RRF scores:** Reciprocal Rank Fusion combines rank positions rather than calibrated probabilities; it cannot distinguish a strong match from a weak one on its own, so refusal quality still relies heavily on the LLM prompt for queries that have partial lexical overlap.
- **Heading-dependent chunking:** `app/ingestion/chunking.py` splits policies on top-level numbered headings (`## <n>. <title>`). Policies without that structure would require a fallback splitter.
- **Static local indexes:** `indexes/policy_sections.jsonl` and `indexes/policy_embeddings.jsonl` are built offline and validated via SHA-256 source fingerprints; any edit to `data/policies/` requires re-running `build_index.py` and `build_embeddings.py`.
- **Free-tier LLM throughput:** Burst requests against Groq's free tier can trigger `429 Too Many Requests` (observed during initial unpaced batch evaluation on Q8–Q15).
