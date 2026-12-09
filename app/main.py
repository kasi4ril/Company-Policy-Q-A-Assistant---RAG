"""Validate HTTP requests and delegate questions to the answer service."""

import asyncio
from functools import partial
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import AskRequest, AskResponse
from app.services.answer_service import AnswerService, build_default_answer_service

LOGGER = logging.getLogger(__name__)

# Leave time to serialize and send the response within the 60-second limit.
ASK_TIMEOUT_SECONDS = 59.0
app = FastAPI(
    title="Company Policy Q&A Assistant",
    version="0.1.0",
    description="A policy-only Q&A API with source citations.",
)


def _cache_answer_service(app: FastAPI, task: asyncio.Task[AnswerService]) -> None:
    app.state.answer_service_task = None
    if not task.cancelled() and task.exception() is None:
        app.state.answer_service = task.result()


async def _get_answer_service(app: FastAPI) -> AnswerService:
    service = getattr(app.state, "answer_service", None)
    if service is not None:
        return service

    task = getattr(app.state, "answer_service_task", None)
    if task is None:
        task = asyncio.create_task(asyncio.to_thread(build_default_answer_service))
        app.state.answer_service_task = task
        task.add_done_callback(partial(_cache_answer_service, app))
    # A request timing out must not cancel initialization for other requests.
    return await asyncio.shield(task)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Match the contract's compact {error: ...} validation response."""
    return JSONResponse(
        status_code=422,
        content={"error": "question is required and must be 1–1000 characters."},
    )


@app.get("/health")
async def health() -> dict[str, str]:
    """Quick health check so we know the server is up before sending questions."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest, request: Request) -> AskResponse | JSONResponse:
    """Handle a policy question and return a grounded JSON response."""
    try:
        async with asyncio.timeout(ASK_TIMEOUT_SECONDS):
            service = await _get_answer_service(request.app)
            return await service.answer(payload.question)
    except Exception as exc:
        # Never disguise a broken provider call or failed citation check as a
        # normal refusal—return 500 and keep internal details out of the response.
        LOGGER.error("Policy answer pipeline failed (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"error": "The answering service could not complete the request."},
        )


def run() -> None:
    """Start the Uvicorn server on the configured port."""
    import uvicorn

    from app.config import get_port

    uvicorn.run("app.main:app", host="0.0.0.0", port=get_port(), reload=False)


if __name__ == "__main__":
    run()
