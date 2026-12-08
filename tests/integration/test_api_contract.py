from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app
from app.schemas import AskResponse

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
