import asyncio

from app.ingestion.parse_policies import PolicySection
from app.schemas import GeneratedAnswer
from app.services.answer_service import AnswerService
from app.services.retrieval import SearchHit


class StubRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.last_query = None

    def retrieve(self, query, *, top_k):
        self.last_query = query
        return self.hits[:top_k]


class StubLLM:
    def __init__(self, output):
        self.output = output
        self.calls = 0

    async def generate_json(self, *, system_prompt, user_prompt):
        self.calls += 1
        return self.output


def make_hit():
    section = PolicySection(
        chunk_id="08_parental_leave_policy:2:0",
        doc_id="08_parental_leave_policy",
        section="2",
        heading="Paternity leave",
        text="## 2. Paternity leave\nFathers and partners receive **10 working days** of paternity leave at full pay.",
        source_path="policies/08_parental_leave_policy.md",
        source_sha256="hash",
    )
    return SearchHit(section, 2.0, None, 0.01)


def test_no_lexical_evidence_returns_deterministic_refusal_without_llm():
    retriever = StubRetriever([])
    llm = StubLLM(None)
    service = AnswerService(retriever, llm)
    answer = asyncio.run(service.answer("Can I bring my dog to work?"))
    assert answer.answered is False
    assert answer.citations == []
    assert llm.calls == 0


def test_supported_answer_is_citation_checked_before_returning():
    retriever = StubRetriever([make_hit()])
    llm = StubLLM(
        GeneratedAnswer(
            answered=True,
            answer="Fathers and partners receive 10 working days of paternity leave at full pay.",
            citations=[
                {
                    "doc_id": "08_parental_leave_policy",
                    "section": "2",
                    "quote": "Fathers and partners receive 10 working days of paternity leave at full pay.",
                }
            ],
        )
    )
    service = AnswerService(retriever, llm)
    answer = asyncio.run(service.answer("How much paternity leave?"))
    assert answer.answered is True
    assert answer.citations[0].doc_id == "08_parental_leave_policy"
    assert llm.calls == 1
