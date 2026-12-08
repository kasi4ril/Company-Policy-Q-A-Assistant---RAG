import pytest
from pydantic import ValidationError

from app.schemas import AskRequest


def test_valid_question_is_preserved_exactly():
    original = "  How much paternity leave do I get?  "
    assert AskRequest(question=original).question == original


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_invalid_question_is_rejected(question):
    with pytest.raises(ValidationError):
        AskRequest(question=question)


def test_question_at_maximum_length_is_accepted():
    assert len(AskRequest(question="x" * 1000).question) == 1000
