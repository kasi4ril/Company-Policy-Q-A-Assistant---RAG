"""Public API schemas. Keep these aligned with API_CONTRACT.md."""
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_whitespace(cls, value: str) -> str:
        # Validate whitespace-only input without changing the original question;
        # the response contract requires echoing valid questions exactly.
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    answered: bool
    answer: str
    citations: list[Citation]


class GeneratedAnswer(BaseModel):
    """Internal model output. The API adds the original question separately."""
    model_config = ConfigDict(extra="forbid")

    answered: bool
    answer: str = Field(min_length=1)
    citations: list[Citation]

    @model_validator(mode="after")
    def citations_match_answer_state(self):
        if self.answered and not self.citations:
            raise ValueError("answered responses require citations")
        if not self.answered and self.citations:
            raise ValueError("refusals must not include citations")
        return self


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: str
