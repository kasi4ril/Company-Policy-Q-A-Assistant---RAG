"""Run the supplied questions through POST /ask and save the responses to CSV.
With --base-url, use a running server. Otherwise, call the same app in process.
After the run, review each answer against the policies and fill outcome and notes.
"""

from __future__ import annotations

from argparse import ArgumentParser
import asyncio
import csv
from pathlib import Path
import sys
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = ROOT / "data" / "test_questions.csv"
DEFAULT_OUTPUT_PATH = ROOT / "results.csv"

# Contract-defined column order for results.csv.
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
    """Turn API citations into `doc_id#section` tokens joined by semicolons.
    Deduplicate repeated sections (keeping first-seen order) so the CSV stays
    clean even when an answer pulls two quotes from the same section.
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
    """Read questions from the supplied CSV."""
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if (
            not reader.fieldnames
            or "id" not in reader.fieldnames
            or "question" not in reader.fieldnames
        ):
            raise ValueError(f"{input_path} must contain 'id' and 'question' columns")
        return [row for row in reader]


async def ask_question(
    client: httpx.AsyncClient,
    question: str,
    *,
    ask_url: str,
    retries: int = 2,
    retry_wait_seconds: float = 15.0,
) -> dict[str, Any]:
    """Retry transient service failures before reporting an HTTP error."""
    for attempt in range(retries + 1):
        response = await client.post(ask_url, json={"question": question})
        if response.status_code == 200:
            return response.json()
        if response.status_code == 500 and attempt < retries:
            await asyncio.sleep(retry_wait_seconds * (attempt + 1))
            continue
        raise RuntimeError(
            f"POST {ask_url} returned HTTP {response.status_code}: {response.text}"
        )
    raise RuntimeError(f"POST {ask_url} exhausted retries")


async def evaluate_all(
    questions: list[dict[str, str]],
    *,
    base_url: str | None = None,
    timeout_seconds: float = 60.0,
    delay_seconds: float = 3.0,
    retries: int = 2,
) -> list[dict[str, str]]:
    """Evaluate each question and return rows for human review."""
    transport = None
    if not base_url:
        from app.main import app

        transport = httpx.ASGITransport(app=app)
        base_url = "http://local.test"

    rows: list[dict[str, str]] = []
    ask_url = f"{base_url.rstrip('/')}/ask"
    async with httpx.AsyncClient(
        transport=transport, timeout=timeout_seconds
    ) as client:
        for index, item in enumerate(questions, start=1):
            if index > 1 and delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            print(
                f"Evaluating {index}/{len(questions)} (question {item['id']})",
                flush=True,
            )
            payload = await ask_question(
                client, item["question"], ask_url=ask_url, retries=retries
            )
            rows.append(_to_result_row(item, payload))
    return rows


def _to_result_row(
    question_row: dict[str, str], payload: dict[str, Any]
) -> dict[str, str]:
    """Map an API response payload to one results.csv row."""

    answered = bool(payload["answered"])
    return {
        "id": question_row["id"],
        "question": question_row["question"],
        "answered": "true" if answered else "false",
        "answer": str(payload["answer"]),
        "citations": format_citations(payload.get("citations", [])),
        # Leave outcome and notes blank for human review after the evaluation run.
        "outcome": "",
        "notes": "",
    }


def write_results(output_path: Path, rows: list[dict[str, str]]) -> None:
    """Write evaluation rows to CSV using standard quoting for multiline text."""
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, lineterminator="\n")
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
    rows = asyncio.run(
        evaluate_all(
            questions,
            base_url=args.base_url,
            delay_seconds=args.delay,
            retries=args.retries,
        )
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
