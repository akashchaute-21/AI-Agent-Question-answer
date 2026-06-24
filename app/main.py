"""FastAPI application exposing the enterprise assistant"""
import logging

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .agent import agent
from .memory import memory
from .schemas import AskRequest, AskResponse

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Enterprise AI Assistant",
    description="Answers questions and performs business actions via Groq + tools.",
    version="1.0.0"
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request", "errors": jsonable_encoder(exc.errors())},
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint"""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    return agent.ask(question=payload.question, session_id=payload.session_id)


@app.post("/reset")
def reset(payload: AskRequest) -> dict[str, str]:
    memory.reset(payload.session_id)
    return {"status": "reset", "session_id": payload.session_id}
