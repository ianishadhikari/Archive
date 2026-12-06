
"""GovAgent FastAPI backend."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import ollama

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------
# Paths and imports
# --------------------------------------------------

WEB_APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_APP_DIR.parent
VECTORDB_DIR = PROJECT_ROOT / "vectordb_project"

TEMPLATES_DIR = WEB_APP_DIR / "templates"
STATIC_DIR = WEB_APP_DIR / "static"

INDEX_FILE = TEMPLATES_DIR / "index.html"

if not VECTORDB_DIR.is_dir():
    raise RuntimeError(
        f"Could not find vectordb_project at: {VECTORDB_DIR}"
    )

if not INDEX_FILE.is_file():
    raise RuntimeError(
        f"Could not find index.html at: {INDEX_FILE}"
    )

if not STATIC_DIR.is_dir():
    raise RuntimeError(
        f"Could not find static directory at: {STATIC_DIR}"
    )

sys.path.insert(0, str(VECTORDB_DIR))

from query_vector_with_LLM import (  # noqa: E402
    LLM_MODEL,
    answer_question,
    get_collection,
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("govagent.api")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="GovAgent API",
    description="Nepal Transport Law Assistant",
    version="1.0.0",
)


# Serve CSS and JavaScript files.
app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)


# --------------------------------------------------
# Request and response models
# --------------------------------------------------

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question about Nepal transport laws",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Question cannot be empty.")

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


# --------------------------------------------------
# Homepage
# --------------------------------------------------

@app.get("/", include_in_schema=False)
def home():

    """Serve the GovAgent frontend."""

    return FileResponse(INDEX_FILE)


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/api/health")
@app.get("/api/status", include_in_schema=False)
def health_check() -> dict[str, Any]:

    """Check API, ChromaDB and Ollama availability."""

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
                "A required service is unavailable. "
                "Check ChromaDB and Ollama."
            ),
        ) from exc


# --------------------------------------------------
# Ask GovAgent
# --------------------------------------------------

@app.post(
    "/api/ask",
    response_model=QuestionResponse,
)
def ask_question_endpoint(
    request: QuestionRequest,
) -> QuestionResponse:

    """Process a user question through the RAG pipeline."""

    logger.info(
        "Received question: %s",
        request.question,
    )

    try:

        logger.info("Starting RAG pipeline")

        result = answer_question(request.question)

        logger.info("RAG pipeline returned successfully")

        logger.info(
    "Answer length: %d characters",
    len(result.get("answer", ""))
)


        return QuestionResponse(
            answer=result["answer"],
            sources=result.get("sources", []),
            validation=result.get("validation", []),
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception("Question processing failed")

        raise HTTPException(
            status_code=503,
            detail=(
                "GovAgent could not process your question. "
                "Check Ollama, Qwen3, BGE-M3 and ChromaDB."
            ),
        ) from exc


# --------------------------------------------------
# Root health information
# --------------------------------------------------

@app.get("/api")
def api_information():

    return {
        "name": "GovAgent",
        "status": "running",
        "homepage": "/",
        "health": "/api/health",
        "ask": "/api/ask",
        "documentation": "/docs",
    }
