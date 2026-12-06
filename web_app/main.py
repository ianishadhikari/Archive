"""GovAgent FastAPI backend.

Expected project layout:

Archive/
├── vectordb_project/
│   ├── merged_db/
│   └── query_vector_with_LLM.py
└── web_app/
    └── main.py

Run from the web_app directory:
    uvicorn main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Paths and imports
# ---------------------------------------------------------------------------

WEB_APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_APP_DIR.parent
VECTORDB_DIR = PROJECT_ROOT / "vectordb_project"

if not VECTORDB_DIR.is_dir():
    raise RuntimeError(
        "Could not find the vectordb_project directory. Expected it at: "
        f"{VECTORDB_DIR}"
    )

# Allow this backend to import the existing RAG script without moving it.
sys.path.insert(0, str(VECTORDB_DIR))

from query_vector_with_LLM import (  # noqa: E402
    LLM_MODEL,
    answer_question,
    get_collection,
)


# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("govagent.api")

app = FastAPI(
    title="GovAgent API",
    description=(
        "API for asking questions about Nepal's transport laws using the "
        "existing ChromaDB retrieval pipeline and Ollama LLM."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------

class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="A question about Nepal's transport laws.",
        examples=["ड्राइभिङ लाइसेन्स नवीकरण गर्न कति शुल्क लाग्छ?"],
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank.")
        return cleaned


class SourceItem(BaseModel):
    chunk_id: str
    document: str
    source_document: str | None = None
    content_type: str | None = None
    title: str | None = None
    chapter: str | int | None = None
    clause_number: str | int | None = None
    annex_number: str | int | None = None
    annex_title: str | None = None
    pdf_pages: str | None = None
    matching_parts: int | None = None
    unverified: bool
    similarity: float


class QuestionResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    validation: list[str]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Check whether the API, ChromaDB, and Ollama are reachable."""
    try:
        collection = get_collection()
        document_count = collection.count()
        ollama.list()

        return {
            "status": "ok",
            "api": "running",
            "database": {
                "status": "connected",
                "collection": "dotm_all",
                "documents": document_count,
            },
            "ollama": {
                "status": "reachable",
                "model": LLM_MODEL,
            },
        }
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(
            status_code=503,
            detail=(
                "A required service is unavailable. Check that the merged_db "
                "database exists and Ollama is running. See the backend terminal "
                "for the detailed error."
            ),
        ) from exc


@app.post("/api/ask", response_model=QuestionResponse)
def ask_question_endpoint(request: QuestionRequest) -> QuestionResponse:
    """Run the existing RAG pipeline for a user's question.

    This is deliberately a normal synchronous route (`def`, not `async def`).
    FastAPI runs synchronous endpoints in its worker thread pool, so the
    blocking embedding, ChromaDB, and Ollama calls do not block the event loop.
    """
    logger.info("Received question: %s", request.question)

    try:
        result = answer_question(request.question)

        # Validate the shape before returning it to the browser.
        return QuestionResponse(
            answer=result["answer"],
            sources=result.get("sources", []),
            validation=result.get("validation", []),
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception as exc:
        logger.exception("Question processing failed")
        raise HTTPException(
            status_code=503,
            detail=(
                "GovAgent could not process this question. Check the backend "
                "terminal for the detailed error, and confirm that Ollama, "
                "Qwen3, BGE-M3, and ChromaDB are available."
            ),
        ) from exc


@app.get("/")
def root() -> JSONResponse:
    """Temporary root response until the frontend is added in Stage 3."""
    return JSONResponse(
        {
            "name": "GovAgent API",
            "status": "running",
            "message": "Backend is ready. API documentation is available at /docs.",
            "endpoints": {
                "health": "/api/health",
                "ask": "POST /api/ask",
                "documentation": "/docs",
            },
        }
    )
