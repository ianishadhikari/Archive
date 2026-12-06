"""
query_vector_with_LLM.py
=======================
Merged RAG pipeline for Nepal transport-law documents:
Ain + Niyamawali + Karyabidhi + annexes.

Save this file inside vectordb_project/, beside merged_db/.

CLI usage:
    python query_vector_with_LLM.py
    python query_vector_with_LLM.py "ड्राइभिङ लाइसेन्स नवीकरण गर्न कति शुल्क लाग्छ?"

Python usage (for the FastAPI backend):
    from query_vector_with_LLM import answer_question
    result = answer_question("तपाईंको प्रश्न")

The embedding model, ChromaDB client/collection, and Ollama model are
reused across calls within the same Python process.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from threading import Lock
from typing import Any

import chromadb
import ollama

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "merged_db")
COLLECTION_NAME = "dotm_all"

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
LLM_MODEL = "qwen3:4b"

TOP_K = 5
NUM_CTX = 12288

# None = search all three books.
# Or use: "ain_2049", "niyam_2054", "nirdeshika_2060".
# Annexes are filtered together with their parent book.
SOURCE_FILTER: str | None = None

# True = annex chunks may appear in retrieval results.
# False = retrieve clauses only.
INCLUDE_ANNEXES = True

# Retrieve extra candidates before grouping annex parts.
CANDIDATE_MULTIPLIER = 6
MIN_CANDIDATES = 30

# Limit each retrieved chunk before adding it to the LLM prompt.
MAX_CHARS_PER_CHUNK = 1800

BOOK_NAMES = {
    "ain_2049": "Ain (Act)",
    "niyam_2054": "Niyamawali (Rules)",
    "nirdeshika_2060": "Karyabidhi Nirdeshika (Directive)",
}

DEFAULT_QUESTION = "ड्राइभिङ लाइसेन्स नवीकरण गर्न कति शुल्क लाग्छ?"

# Lazy-loaded shared resources. These are initialized once per process.
_embedding_model = None
_chroma_client = None
_collection = None
_resource_lock = Lock()
_embedding_lock = Lock()


# ---------------------------------------------------------------------------
# Resource initialization
# ---------------------------------------------------------------------------

def get_embedding_model():
    """Load BGE-M3 once and reuse it for subsequent questions."""
    global _embedding_model

    if _embedding_model is None:
        with _resource_lock:
            if _embedding_model is None:
                try:
                    from FlagEmbedding import BGEM3FlagModel
                except ImportError as exc:
                    raise RuntimeError(
                        "FlagEmbedding is not installed. Install it in the active "
                        "virtual environment with: pip install FlagEmbedding"
                    ) from exc

                _embedding_model = BGEM3FlagModel(
                    EMBEDDING_MODEL_NAME,
                    use_fp16=True,
                )

    return _embedding_model


def get_collection():
    """Open the persistent ChromaDB collection once and reuse it."""
    global _chroma_client, _collection

    if _collection is None:
        with _resource_lock:
            if _collection is None:
                if not Path(DB_PATH).exists():
                    raise FileNotFoundError(
                        f"ChromaDB directory was not found: {DB_PATH}\n"
                        "Make sure this script is saved beside the merged_db folder."
                    )

                _chroma_client = chromadb.PersistentClient(path=DB_PATH)
                try:
                    _collection = _chroma_client.get_collection(COLLECTION_NAME)
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not open ChromaDB collection '{COLLECTION_NAME}' "
                        f"inside '{DB_PATH}'. Check the database path and collection name."
                    ) from exc

    return _collection


# ---------------------------------------------------------------------------
# Citation and answer validation
# ---------------------------------------------------------------------------

def _normalize_digits(value: str) -> str:
    """Convert Devanagari digits to ASCII digits for comparisons."""
    devanagari_digits = "०१२३४५६७८९"
    translation = str.maketrans(devanagari_digits, "0123456789")
    return value.translate(translation)


def check_answer(answer: str, context: str, retrieved_ids: list[str]) -> list[str]:
    """Check that cited chunk IDs were retrieved and OCR caveats are present."""
    problems: list[str] = []
    retrieved_id_set = set(retrieved_ids)

    # Every bracketed citation must refer to a retrieved chunk.
    cited_ids = re.findall(r"\[([^\]]+)\]", answer)
    for citation_id in cited_ids:
        if citation_id not in retrieved_id_set:
            problems.append(f"Cited ID not retrieved: {citation_id}")

    # Any Schedule number named by the answer must occur in the supplied context.
    answer_schedules = re.findall(r"अनुसूची\s*[-–]?\s*[०-९0-9]+", answer)
    context_schedules = re.findall(r"अनुसूची\s*[-–]?\s*[०-९0-9]+", context)
    normalized_context_schedules = {
        re.sub(r"\s+", "", _normalize_digits(item)).replace("–", "-")
        for item in context_schedules
    }

    for schedule in answer_schedules:
        normalized_schedule = re.sub(
            r"\s+", "", _normalize_digits(schedule)
        ).replace("–", "-")
        if normalized_schedule not in normalized_context_schedules:
            problems.append(f"Schedule reference not found in retrieved context: {schedule}")

    # If a cited source is an unverified OCR annex, require a verification warning.
    has_ocr_warning = "OCR" in answer.upper() or "अप्रमाणित" in answer
    if not has_ocr_warning:
        for citation_id in cited_ids:
            marker = f"[{citation_id}]"
            start = context.find(marker)
            if start == -1:
                continue

            header = context[start : start + 350]
            if "UNVERIFIED OCR DRAFT" in header:
                problems.append(
                    "Cites unverified OCR annex "
                    f"{citation_id} but the answer has no OCR verification warning"
                )

    return problems


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def build_where() -> dict[str, Any] | None:
    """Build the Chroma metadata filter from SOURCE_FILTER and INCLUDE_ANNEXES."""
    conditions: list[dict[str, Any]] = []

    if SOURCE_FILTER is not None:
        conditions.append({"source_document": SOURCE_FILTER})

    if not INCLUDE_ANNEXES:
        conditions.append({"document_type": {"$ne": "annex"}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def group_key(chunk_id: str, metadata: dict[str, Any]) -> tuple[Any, ...]:
    """Group parts of the same annex; keep ordinary chunks separate."""
    if metadata.get("content_type") == "annex":
        return (
            "annex",
            metadata.get("source_document"),
            metadata.get("annex_number"),
        )
    return ("chunk", chunk_id)


def pages_text(page_lists: list[list[Any]]) -> str:
    """Format unique source PDF page numbers safely."""
    pages = {str(page) for page_list in page_lists for page in page_list if page is not None}
    if not pages:
        return "N/A"

    def sort_key(page: str):
        normalized = _normalize_digits(page)
        return (0, int(normalized)) if normalized.isdigit() else (1, normalized)

    ordered_pages = sorted(pages, key=sort_key)
    if len(ordered_pages) == 1:
        return ordered_pages[0]
    return f"{ordered_pages[0]}-{ordered_pages[-1]}"


def group_results(results: dict[str, Any], top_k: int) -> dict[str, Any]:
    """Collapse matching annex parts into one result while keeping best match."""
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    ordered_keys: list[tuple[Any, ...]] = []

    for index, chunk_id in enumerate(ids):
        metadata = metadatas[index] or {}
        key = group_key(chunk_id, metadata)

        if key not in groups:
            groups[key] = {
                "best_index": index,
                "parts": 0,
                "page_lists": [],
            }
            ordered_keys.append(key)

        groups[key]["parts"] += 1

        raw_pages = metadata.get("source_pages", "[]")
        try:
            parsed_pages = json.loads(raw_pages) if isinstance(raw_pages, str) else raw_pages
            if isinstance(parsed_pages, list):
                groups[key]["page_lists"].append(parsed_pages)
        except (TypeError, ValueError, json.JSONDecodeError):
            pass

    grouped = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    for key in ordered_keys[:top_k]:
        group = groups[key]
        index = group["best_index"]
        metadata = dict(metadatas[index] or {})
        metadata["_parts"] = group["parts"]
        metadata["_pages"] = pages_text(group["page_lists"])

        grouped["ids"][0].append(ids[index])
        grouped["documents"][0].append(documents[index])
        grouped["metadatas"][0].append(metadata)
        grouped["distances"][0].append(distances[index])

    return grouped


def is_unverified(metadata: dict[str, Any]) -> bool:
    """Return True for annex chunks not explicitly marked as verified."""
    return (
        metadata.get("content_type") == "annex"
        and metadata.get("needs_verification") is not False
    )


def embed_and_query(question: str, top_k: int = TOP_K) -> dict[str, Any]:
    """Embed a question with BGE-M3 and retrieve/group ChromaDB results."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    model = get_embedding_model()
    # Serialize model.encode calls in case multiple API requests arrive together.
    with _embedding_lock:
        encoded = model.encode([question.strip()])
    query_vector = encoded["dense_vecs"][0].tolist()

    collection = get_collection()
    where_filter = build_where()

    if where_filter:
        available = len(collection.get(where=where_filter, include=[])["ids"])
    else:
        available = collection.count()

    if available == 0:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

    candidate_count = min(
        max(top_k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES),
        available,
    )

    while True:
        raw_results = collection.query(
            query_embeddings=[query_vector],
            n_results=candidate_count,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        grouped_results = group_results(raw_results, top_k)
        if len(grouped_results["ids"][0]) >= top_k or candidate_count >= available:
            break

        candidate_count = min(candidate_count * 2, available)

    return grouped_results


# ---------------------------------------------------------------------------
# Context and LLM generation
# ---------------------------------------------------------------------------

def build_context(results: dict[str, Any]) -> str:
    """Build the labelled context block passed to the language model."""
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    blocks: list[str] = []

    for chunk_id, document, metadata in zip(ids, documents, metadatas):
        metadata = metadata or {}
        book = BOOK_NAMES.get(metadata.get("source_document"), "unknown book")

        label = f"[{chunk_id}] ({book}"
        if metadata.get("content_type") == "annex":
            label += f", अनुसूची-{metadata.get('annex_number')}"
        label += ")"

        if is_unverified(metadata):
            label += (
                " {UNVERIFIED OCR DRAFT; PDF pages "
                + str(metadata.get("_pages", "N/A"))
                + "}"
            )

        text = (document or "").strip()
        if len(text) > MAX_CHARS_PER_CHUNK:
            text = text[:MAX_CHARS_PER_CHUNK] + " ...[cut]"

        blocks.append(f"{label} {text}")

    return "\n\n".join(blocks)


def ask_llm(question: str, context: str) -> str:
    """Generate a grounded answer using Qwen3 through Ollama."""

    import logging
    import time

    logger = logging.getLogger("govagent.rag")

    if not context.strip():
        return (
            "उपलब्ध यातायात कानुनी कागजातबाट यस प्रश्नको उत्तर दिन "
            "पर्याप्त सम्बन्धित सामग्री भेटिएन।"
        )

    prompt = f"""You are a Nepal transport-law assistant.

Answer the user's question using ONLY the legal CONTEXT below.

Rules:
1. Answer in the same language as the question.
2. Do not invent laws, fees, numbers, or procedures.
3. Explain the relevant legal provisions clearly.
4. Mention what information is missing from the context.
5. Cite only the retrieved chunk IDs shown in the context.
6. If an annex is marked UNVERIFIED OCR DRAFT, warn the user to
   verify its contents against the original PDF.

Use this response format:

उत्तर:
Give a direct answer.

कानुनले के भन्छ:
- Explain the relevant legal provisions.

के उल्लेख छैन:
- Mention information not available in the retrieved context.

स्रोत:
- Cite the relevant chunk IDs.

CONTEXT:
{context}

QUESTION:
{question.strip()}

Provide the final answer now.
"""

    logger.info("Sending prompt to Ollama model: %s", LLM_MODEL)
    logger.info("Prompt length: %d characters", len(prompt))

    start_time = time.perf_counter()

    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            think=False,
            options={
                "temperature": 0,
                "num_ctx": 8192,
                "num_predict": 512,
            },
        )

        elapsed = time.perf_counter() - start_time

        answer = response["message"]["content"]

        answer = re.sub(
            r"<think>.*?</think>",
            "",
            answer,
            flags=re.DOTALL,
        ).strip()

        logger.info(
            "Ollama generation completed in %.2f seconds",
            elapsed,
        )

        logger.info(
            "Generated answer length: %d characters",
            len(answer),
        )

        if not answer:
            raise RuntimeError("Ollama returned an empty answer.")

        return answer

    except Exception:
        logger.exception("Ollama answer generation failed")
        raise

# ---------------------------------------------------------------------------
# Public function used by FastAPI
# ---------------------------------------------------------------------------

def build_sources(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert retrieved metadata into JSON-serializable source records."""
    sources: list[dict[str, Any]] = []

    for chunk_id, metadata, distance in zip(
        results["ids"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        metadata = metadata or {}
        source_document = metadata.get("source_document")
        content_type = metadata.get("content_type")

        source = {
            "chunk_id": chunk_id,
            "document": BOOK_NAMES.get(source_document, "Unknown document"),
            "source_document": source_document,
            "content_type": content_type,
            "title": metadata.get("title"),
            "chapter": metadata.get("chapter"),
            "clause_number": metadata.get("clause_number"),
            "annex_number": metadata.get("annex_number"),
            "annex_title": metadata.get("annex_title"),
            "pdf_pages": metadata.get("_pages", "N/A"),
            "matching_parts": metadata.get("_parts", 1),
            "unverified": is_unverified(metadata),
            "similarity": round(1 - float(distance), 4),
        }
        sources.append(source)

    return sources



def answer_question(question: str) -> dict[str, Any]:
    """Run the complete RAG pipeline with diagnostic logging."""

    import logging
    import time

    logger = logging.getLogger("govagent.rag")

    start = time.perf_counter()

    question = question.strip() if isinstance(question, str) else ""

    if not question:
        raise ValueError("Please enter a question.")

    logger.info("STAGE 1: Starting embedding and retrieval")

    stage_start = time.perf_counter()

    results = embed_and_query(question, top_k=TOP_K)

    logger.info(
        "STAGE 1 COMPLETE: Retrieved %d documents in %.2f seconds",
        len(results["ids"][0]),
        time.perf_counter() - stage_start,
    )

    if not results["ids"][0]:
        return {
            "answer": (
                "उपलब्ध यातायात कानुनी कागजातमा यस प्रश्नसँग "
                "सम्बन्धित सामग्री भेटिएन।"
            ),
            "sources": [],
            "validation": ["No relevant documents were retrieved."],
        }

    logger.info("STAGE 2: Building context")

    context = build_context(results)

    logger.info(
        "STAGE 2 COMPLETE: Context contains %d characters",
        len(context),
    )

    logger.info("STAGE 3: Sending prompt to Ollama")

    stage_start = time.perf_counter()

    answer = ask_llm(question, context)

    logger.info(
        "STAGE 3 COMPLETE: Ollama generated %d characters in %.2f seconds",
        len(answer),
        time.perf_counter() - stage_start,
    )

    logger.info("STAGE 4: Validating citations")

    retrieved_ids = results["ids"][0]

    validation = check_answer(
        answer,
        context,
        retrieved_ids,
    )

    logger.info("STAGE 4 COMPLETE")

    logger.info("STAGE 5: Building sources")

    sources = build_sources(results)

    logger.info("STAGE 5 COMPLETE")

    logger.info(
        "RAG PIPELINE COMPLETE: Total time %.2f seconds",
        time.perf_counter() - start,
    )

    return {
        "answer": answer,
        "sources": sources,
        "validation": validation,
    }


# ---------------------------------------------------------------------------
# Terminal interface (kept for testing without the webpage)
# ---------------------------------------------------------------------------

def print_results(results: dict[str, Any]) -> None:
    """Print retrieved results in a readable format for CLI debugging."""
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for rank, (chunk_id, document, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        metadata = metadata or {}
        similarity = 1 - float(distance)
        book = BOOK_NAMES.get(metadata.get("source_document"), "?")

        print(f"\n#{rank}  chunk_id: {chunk_id}   (similarity ≈ {similarity:.3f})")
        print(f"    book: {book}")

        if metadata.get("content_type") == "annex":
            print(
                f"    annex {metadata.get('annex_number')}: {metadata.get('annex_title')}"
                f"   (matching parts: {metadata.get('_parts')}, "
                f"PDF pages: {metadata.get('_pages')})"
            )
            if is_unverified(metadata):
                print("    WARNING: UNVERIFIED OCR DRAFT - check the PDF pages")
        else:
            print(
                f"    chapter {metadata.get('chapter')}, "
                f"clause {metadata.get('clause_number')}"
            )

        print(f"    title: {metadata.get('title')}")
        preview = (document or "")[:150]
        print(f"    content: {preview}{'...' if len(document or '') > 150 else ''}")


def main() -> None:
    """Run one question from the terminal."""
    question = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else DEFAULT_QUESTION

    print(f"Query: {question}")
    results = embed_and_query(question, top_k=TOP_K)

    print("\n" + "=" * 70)
    print("RETRIEVED DOCUMENTS")
    print("=" * 70)
    print_results(results)

    context = build_context(results)
    print("\n" + "=" * 70)
    print(f"CONTEXT sent to the LLM ({len(context)} characters):")
    print("=" * 70)
    print(context)

    answer = ask_llm(question, context)
    print("\n" + "=" * 70)
    print("ANSWER:")
    print("=" * 70)
    print(answer)

    problems = check_answer(answer, context, results["ids"][0])
    print("\nCHECK:", problems if problems else "OK")


if __name__ == "__main__":
    main()
