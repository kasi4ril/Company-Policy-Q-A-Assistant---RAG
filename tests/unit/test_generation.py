import asyncio
import json

import httpx
import pytest

from app.services.generation import (
    GenerationError,
    LLMSettings,
    OpenAICompatibleChatClient,
)


def test_openai_compatible_client_sends_messages_and_parses_typed_json():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        content = json.dumps(
            {
                "answered": False,
                "answer": "The policy documents do not contain information about this.",
                "citations": [],
            }
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    transport = httpx.MockTransport(handler)
    client = OpenAICompatibleChatClient(
        LLMSettings("https://llm.example/v1", "fake-test-value", "test-model"),
        transport=transport,
    )
    result = asyncio.run(
        client.generate_json(system_prompt="system", user_prompt="user data")
    )

    assert result.answered is False
    assert result.citations == []
    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == "Bearer fake-test-value"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["temperature"] == 0


def test_client_rejects_missing_api_key():
    with pytest.raises(GenerationError, match="LLM_API_KEY"):
        OpenAICompatibleChatClient(
            LLMSettings("https://llm.example/v1", "", "test-model")
        )


def test_non_json_model_output_fails_closed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "not json"}}]}
        )

    client = OpenAICompatibleChatClient(
        LLMSettings("https://llm.example/v1", "fake-test-value", "test-model"),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(GenerationError, match="structured response failed"):
        asyncio.run(client.generate_json(system_prompt="system", user_prompt="user"))
