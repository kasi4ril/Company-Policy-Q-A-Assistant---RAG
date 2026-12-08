"""Run the 15-question contract evaluation and write results.csv.

This script exercises the same POST /ask contract used by the grader, either
against a running server (--base-url) or in-process via FastAPI's TestClient.
After running, review each row's `outcome` and `notes` against the source
policies before submitting results.csv.
"""
from __future__ import annotations

from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
import time
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = ROOT / "data" / "test_questions.csv"
DEFAULT_OUTPUT_PATH = ROOT / "results.csv"

# Contract-defined column order for results.csv (see API_CONTRACT.md section 4).
RESULT_COLUMNS = [
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
]


def format_citations(citations: list[dict[str, Any]]) -> str:
    """Format API citations as semicolon-separated `doc_id#section` tokens.

    Deduplicates repeated sections while preserving first-seen order so the
    output matches the contract example cleanly even when multiple quotes come
    from the same section.
    """
    seen: set[str] = set()
    tokens: list[str] = []
    for item in citations:
        token = f"{item['doc_id']}#{item['section']}"
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return ";".join(tokens)


def load_questions(input_path: Path) -> list[dict[str, str]]:
    """Read evaluation questions from CSV and verify required columns."""
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "id" not in reader.fieldnames or "question" not in reader.fieldnames:
            raise ValueError(f"{input_path} must contain 'id' and 'question' columns")
        return [row for row in reader]


def ask_question(
    client: httpx.Client,
    question: str,
    *,
    ask_url: str,
    retries: int = 2,
    retry_wait_seconds: float = 15.0,
) -> dict[str, Any]:
    """Call POST /ask and fail loudly on persistent non-200 responses.

    Per API_CONTRACT.md, a failed request (4xx/5xx) must never be recorded as a
    refusal (`answered: false`). During batch evaluation against free-tier LLM
    APIs, transient HTTP 500s often wrap upstream 429 rate limits, so we allow
    bounded retries with backoff before failing.
    """
    for attempt in range(retries + 1):
        response = client.post(ask_url, json={"question": question})
        if response.status_code == 200:
            return response.json()
        if response.status_code == 500 and attempt < retries:
            time.sleep(retry_wait_seconds * (attempt + 1))
            continue
        raise RuntimeError(
            f"POST {ask_url} returned HTTP {response.status_code}: {response.text}"
        )
    raise RuntimeError(f"POST {ask_url} exhausted retries")


def evaluate_all(
    questions: list[dict[str, str]],
    *,
    base_url: str | None = None,
    timeout_seconds: float = 60.0,
    delay_seconds: float = 3.0,
    retries: int = 2,
) -> list[dict[str, str]]:
    """Evaluate every question and return contract-shaped CSV row dicts."""
    rows: list[dict[str, str]] = []

    if base_url:
        ask_url = f"{base_url.rstrip('/')}/ask"
        with httpx.Client(timeout=timeout_seconds) as client:
            for index, item in enumerate(questions):
                if index > 0 and delay_seconds > 0:
                    time.sleep(delay_seconds)
                payload = ask_question(
                    client, item["question"], ask_url=ask_url, retries=retries
                )
                rows.append(_to_result_row(item, payload))
        return rows

    # In-process mode avoids needing a separate uvicorn process while still
    # exercising FastAPI validation, retrieval, generation, and citation checks.
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        for index, item in enumerate(questions):
            if index > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)
            payload = ask_question(
                client, item["question"], ask_url="/ask", retries=retries
            )
            rows.append(_to_result_row(item, payload))
    return rows


def _to_result_row(question_row: dict[str, str], payload: dict[str, Any]) -> dict[str, str]:
    """Map an API response payload to one results.csv row."""
    answered = bool(payload["answered"])
    return {
        "id": question_row["id"],
        "question": question_row["question"],
        "answered": "true" if answered else "false",
        "answer": str(payload["answer"]),
        "citations": format_citations(payload.get("citations", [])),
        # Leave human-judgement fields blank for explicit audit after generation.
        "outcome": "",
        "notes": "",
    }


def write_results(output_path: Path, rows: list[dict[str, str]]) -> None:
    """Write evaluation rows to CSV using standard quoting for multiline text."""
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to test_questions.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write results.csv",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional running server URL (e.g. http://localhost:8000). Runs in-process if omitted.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Seconds to pause between questions to avoid free-tier rate limits.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Number of retries with backoff on transient HTTP 500 responses.",
    )
    args = parser.parse_args()

    questions = load_questions(args.input)
    rows = evaluate_all(
        questions,
        base_url=args.base_url,
        delay_seconds=args.delay,
        retries=args.retries,
    )
    write_results(args.output, rows)
    answered_count = sum(1 for row in rows if row["answered"] == "true")
    refused_count = len(rows) - answered_count
    print(
        f"Evaluated {len(rows)} questions -> {args.output} "
        f"(answered={answered_count}, refused={refused_count})"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
