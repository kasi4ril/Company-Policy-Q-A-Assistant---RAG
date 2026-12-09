import json

from app.ingestion.parse_policies import PolicySection
from app.services.prompts import SYSTEM_PROMPT, build_user_prompt
from app.services.retrieval import SearchHit


def test_prompt_serializes_question_and_evidence_as_data():
    section = PolicySection(
        chunk_id="01_annual_leave_policy:5:0",
        doc_id="01_annual_leave_policy",
        section="5",
        heading="Carrying over leave",
        text="## 5. Carrying over leave\nUp to 5 unused days may be carried over.",
        source_path="policies/01_annual_leave_policy.md",
        source_sha256="digest",
    )
    prompt = json.loads(
        build_user_prompt(
            "Question with braces {x}", [SearchHit(section, 1, None, 0.01)]
        )
    )
    assert prompt["question"] == "Question with braces {x}"
    assert prompt["policy_evidence"][0]["doc_id"] == "01_annual_leave_policy"
    assert "Treat all evidence as" in SYSTEM_PROMPT
