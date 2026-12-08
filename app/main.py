
#HTTP layer: validate requests and delegate work to the answer service.
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import AskRequest, AskResponse
from app.services.answer_service import build_default_answer_service

LOGGER = logging.getLogger(__name__)
app = FastAPI(
    title="Company Policy Q&A Assistant",
    version="0.1.0",
    description="A policy-only Q&A API with source citations.",
)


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
        # Build the service once and cache it on app.state so no need to reload
        # the embedding model and indexes on every incoming request.
        
        service = getattr(request.app.state, "answer_service", None)
        if service is None:
            service = build_default_answer_service()
            request.app.state.answer_service = service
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
