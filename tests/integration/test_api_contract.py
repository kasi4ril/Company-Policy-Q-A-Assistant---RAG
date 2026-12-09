from threading import Event

from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app
from app.schemas import AskResponse
from app.services.answer_service import AnswerService

client = TestClient(app)


def test_health_response_matches_contract_exactly():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["content-type"].startswith("application/json")


def test_invalid_question_has_contract_error_shape():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code in (400, 422)
    assert set(response.json()) == {"error"}
    assert isinstance(response.json()["error"], str)


def test_missing_question_has_contract_error_shape():
    response = client.post("/ask", json={})
    assert response.status_code in (400, 422)
    assert set(response.json()) == {"error"}


def test_unconfigured_pipeline_fails_as_server_error_not_refusal(monkeypatch):
    app.state.answer_service = None
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_MODEL", "")
    response = client.post("/ask", json={"question": "How much paternity leave?"})
    assert response.status_code == 500
    assert set(response.json()) == {"error"}
    assert "answered" not in response.json()


def test_api_returns_question_exactly_as_received(monkeypatch):
    class StubService:
        async def answer(self, question):
            return AskResponse(
                question=question,
                answered=False,
                answer="The policy documents do not contain information about this.",
                citations=[],
            )

    app.state.answer_service = StubService()
    original = "  Can I bring my dog to the office?  "
    response = client.post("/ask", json={"question": original})
    assert response.status_code == 200
    assert response.json()["question"] == original
    assert response.json()["answered"] is False
    app.state.answer_service = None


def test_slow_retrieval_returns_a_timeout_error(monkeypatch):
    retrieval_started = Event()
    release_retrieval = Event()

    class SlowRetriever:
        def retrieve(self, question, *, top_k):
            retrieval_started.set()
            release_retrieval.wait(2)
            return []

    monkeypatch.setattr(main_module, "ASK_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(
        app.state, "answer_service", AnswerService(SlowRetriever(), None), raising=False
    )
    with TestClient(app) as test_client:
        try:
            response = test_client.post(
                "/ask", json={"question": "What is the hotel limit?"}
            )
            assert retrieval_started.is_set()
            assert response.status_code == 500
            assert set(response.json()) == {"error"}
        finally:
            release_retrieval.set()


def test_timed_out_initialization_is_reused_by_later_requests(monkeypatch):
    release_loader = Event()
    build_count = 0

    class EmptyRetriever:
        def retrieve(self, question, *, top_k):
            return []

    def load_service():
        nonlocal build_count
        build_count += 1
        release_loader.wait(2)
        return AnswerService(EmptyRetriever(), None)

    monkeypatch.setattr(app.state, "answer_service", None, raising=False)
    monkeypatch.setattr(main_module, "build_default_answer_service", load_service)
    monkeypatch.setattr(main_module, "ASK_TIMEOUT_SECONDS", 0.1)
    payload = {"question": "What is the hotel limit?"}
    with TestClient(app) as test_client:
        try:
            for _ in range(2):
                assert test_client.post("/ask", json=payload).status_code == 500
        finally:
            release_loader.set()
        monkeypatch.setattr(main_module, "ASK_TIMEOUT_SECONDS", 2)
        assert test_client.post("/ask", json=payload).status_code == 200
    assert build_count == 1
