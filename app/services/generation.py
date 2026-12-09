"""OpenAI-compatible chat completion adapter and strict JSON parsing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import httpx
from pydantic import ValidationError

from app.schemas import GeneratedAnswer


class GenerationError(RuntimeError):
    """Provider or model output failed; callers must return a server error."""


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 35.0


class OpenAICompatibleChatClient:
    """Minimal adapter for /v1/chat/completions-compatible cloud APIs."""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not settings.api_key.strip():
            raise GenerationError("LLM_API_KEY is not configured")
        if not settings.model.strip():
            raise GenerationError("LLM_MODEL is not configured")
        if not settings.base_url.startswith(
            ("https://", "http://localhost", "http://127.0.0.1")
        ):
            raise GenerationError(
                "LLM_BASE_URL must use HTTPS, except for a local development endpoint"
            )
        self.settings = settings
        self.transport = transport

    async def generate_json(
        self, *, system_prompt: str, user_prompt: str
    ) -> GeneratedAnswer:
        """Hit /chat/completions at temperature=0 and parse the JSON into GeneratedAnswer."""
        base_url = self.settings.base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.settings.timeout_seconds),
                transport=self.transport,
            ) as client:
                response = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self.settings.api_key}"},
                    json=payload,
                )
                response.raise_for_status()
            response_data = response.json()
            content = response_data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise GenerationError("LLM returned a non-text response")
            content = _remove_json_fence(content.strip())
            decoded = json.loads(content)
            return GeneratedAnswer.model_validate(decoded)
        except GenerationError:
            raise
        except (
            httpx.HTTPError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            ValidationError,
        ) as exc:
            # Avoid exposing provider response bodies, request headers, or keys.
            raise GenerationError(
                "The language model request or structured response failed"
            ) from exc


def _remove_json_fence(content: str) -> str:
    """Tolerate a common Markdown wrapper while still requiring valid JSON."""
    if content.startswith("```") and content.endswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return content
