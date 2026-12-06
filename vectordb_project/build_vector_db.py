import json
import math
from pathlib import Path

import chromadb


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "merged_db"
COLLECTION_NAME = "dotm_all"

BATCH_SIZE = 100
EXPECTED_TOTAL = 553  # 181 AIN + 83 NIYAMAWALI + 141 KARYABIDHI + 148 ANNEXES
EXPECTED_DIMENSION = 1024


# ============================================================
# SOURCE FILES
# ============================================================

SOURCES = [
    {
        "name": "AIN",
        "path": BASE_DIR
        / "ain_vectordb_project"
        / "chunks_with_embeddings.json",
        "expected_count": 181,
        "source_document": "ain_2049",
        "document_type": "act",
        "legal_year": 2049,
    },
    {
        "name": "NIYAMAWALI",
        "path": BASE_DIR
        / "niyamawali_vectordb_project"
        / "chunks_with_embeddings.json",
        "expected_count": 83,
        "source_document": "niyam_2054",
        "document_type": "regulation",
        "legal_year": 2054,
    },
    {
        "name": "KARYABIDHI",
        "path": BASE_DIR
        / "karyabidhi_vectordb_project"
        / "karyabidhi_chunks_with_new_embeddings.json",
        "expected_count": 141,
        "source_document": "nirdeshika_2060",
        "document_type": "procedure",
        "legal_year": 2060,
    },
    {
        # Annex chunks belong to one of the three documents above.
        # Their parent document is read per record (see ANNEX_PARENT).
        "name": "ANNEXES",
        "path": BASE_DIR.parent
        / "MAJORWITHEMBEDDING"
        / "annexes"
        / "annexes_with_embeddings.json",
        "expected_count": 148,
        "source_document": None,
        "document_type": "annex",
        "legal_year": None,
    },
]

# Annex records use short names ("ain", "niyamawali", "karyabidhi").
# Map them to the SAME source_document values the main chunks use, so
# filtering by document (ain_2049 etc.) also returns that document's annexes.
ANNEX_PARENT = {
    "ain": {"source_document": "ain_2049", "legal_year": 2049},
    "niyamawali": {"source_document": "niyam_2054", "legal_year": 2054},
    "karyabidhi": {"source_document": "nirdeshika_2060", "legal_year": 2060},
}


# ============================================================
# LOAD JSON FILES
# ============================================================

def load_json_records(source):
    file_path = source["path"]

    if not file_path.exists():
        raise FileNotFoundError(
            f"\nMissing source file:\n{file_path}"
        )

    print(f"\nLoading {source['name']}...")
    print(f"File: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            f"{source['name']}: JSON must contain a list."
        )

    if len(records) != source["expected_count"]:
        raise ValueError(
            f"{source['name']}: Expected "
            f"{source['expected_count']} records, "
            f"but found {len(records)}."
        )

    print(f"Loaded: {len(records)} records")

    return records


# ============================================================
# VALIDATE RECORDS
# ============================================================

def validate_record(record, source):
    chunk_id = record.get("chunk_id")
    content = record.get("content")
    title = record.get("title")
    summary = record.get("summary")
    embedding = record.get("embedding")

    # Validate chunk ID
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(
            f"{source['name']}: Invalid chunk_id"
        )

    # Content can be empty for heading/parent records.
    # Use title or summary as fallback searchable text.
    searchable_text = (
        content.strip() if isinstance(content, str) else ""
    ) or (
        title.strip() if isinstance(title, str) else ""
    ) or (
        summary.strip() if isinstance(summary, str) else ""
    )

    if not searchable_text:
        raise ValueError(
            f"{source['name']}: No usable text in {chunk_id}"
        )

    # Validate embedding
    if not isinstance(embedding, list):
        raise ValueError(
            f"{source['name']}: Missing embedding in {chunk_id}"
        )

    if len(embedding) != EXPECTED_DIMENSION:
        raise ValueError(
            f"{source['name']}: Incorrect embedding dimension "
            f"in {chunk_id}: {len(embedding)}"
        )

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in embedding
    ):
        raise ValueError(
            f"{source['name']}: Invalid embedding values "
            f"in {chunk_id}"
        )

    return True


# ============================================================
# PREPARE CHROMADB METADATA
# ============================================================

def prepare_metadata(record, source):
    metadata = {}

    excluded_fields = {
        "chunk_id",
        "embedding",
        "content",
        "source_document",
        "document_type",
        "legal_year",
    }

    for key, value in record.items():

        if key in excluded_fields:
            continue

        if value is None:
            continue

        # ChromaDB metadata supports scalar values.
        # Convert lists/dictionaries into JSON strings.
        if isinstance(value, (list, dict)):
            metadata[key] = json.dumps(
                value,
                ensure_ascii=False
            )

        elif isinstance(value, (str, int, float, bool)):
            metadata[key] = value

    # Add source information
    if source["name"] == "ANNEXES":
        parent = ANNEX_PARENT.get(record.get("source_document"))

        if parent is None:
            raise ValueError(
                f"Unknown annex parent document in "
                f"{record.get('chunk_id')}: {record.get('source_document')}"
            )

        metadata["source_document"] = parent["source_document"]
        metadata["document_type"] = "annex"
        metadata["legal_year"] = parent["legal_year"]
    else:
        metadata["source_document"] = source["source_document"]
        metadata["document_type"] = source["document_type"]
        metadata["legal_year"] = source["legal_year"]

    return metadata


# ============================================================
# BUILD UNIFIED DATABASE
# ============================================================

def build_database():

    print("\n" + "=" * 65)
    print("DOTM UNIFIED VECTOR DATABASE BUILDER")
    print("=" * 65)

    all_sources = []
    all_chunk_ids = set()
    total_records = 0

    # --------------------------------------------------------
    # STEP 1: Load and validate all JSON files
    # --------------------------------------------------------

    print("\nSTEP 1: Loading and validating source files")

    for source in SOURCES:

        records = load_json_records(source)

        for record in records:

            validate_record(record, source)

            chunk_id = record["chunk_id"]

            if chunk_id in all_chunk_ids:
                raise ValueError(
                    f"Duplicate chunk ID found: {chunk_id}"
                )

            all_chunk_ids.add(chunk_id)

        all_sources.append({
            "source": source,
            "records": records,
        })

        total_records += len(records)

        print(
            f"{source['name']} validation successful: "
            f"{len(records)} records"
        )

    if total_records != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} records, "
            f"but found {total_records}."
        )

    print("\nAll source files validated successfully.")
    print(f"Total records: {total_records}")
    print(f"Unique chunk IDs: {len(all_chunk_ids)}")

    # --------------------------------------------------------
    # STEP 2: Protect existing database
    # --------------------------------------------------------

    print("\nSTEP 2: Checking database destination")

    if DB_PATH.exists() and any(DB_PATH.iterdir()):
        raise FileExistsError(
            "\nDatabase directory already exists and is not empty:\n"
            f"{DB_PATH}\n\n"
            "The script will not overwrite existing data. "
            "Inspect this directory before proceeding."
        )

    DB_PATH.mkdir(parents=True, exist_ok=True)

    print(f"Database destination: {DB_PATH}")

    # --------------------------------------------------------
    # STEP 3: Create ChromaDB collection
    # --------------------------------------------------------

    print("\nSTEP 3: Creating ChromaDB collection")

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Unified DOTM legal documents database",
            "hnsw:space": "cosine",
        },
    )

    print(f"Collection created: {COLLECTION_NAME}")

    # --------------------------------------------------------
    # STEP 4: Insert records in batches
    # --------------------------------------------------------

    print("\nSTEP 4: Inserting records")

    inserted_by_source = {}

    for item in all_sources:

        source = item["source"]
        records = item["records"]

        print(f"\nInserting {source['name']}...")

        inserted_count = 0

        for start in range(0, len(records), BATCH_SIZE):

            batch = records[start:start + BATCH_SIZE]

            ids = []
            documents = []
            embeddings = []
            metadatas = []

            for record in batch:

                ids.append(record["chunk_id"])

                # Use content first. If content is empty,
                # fall back to title, then summary.
                document_text = (
                    record.get("content") or ""
                ).strip() or (
                    record.get("title") or ""
                ).strip() or (
                    record.get("summary") or ""
                ).strip()

                documents.append(document_text)

                embeddings.append(record["embedding"])

                metadatas.append(
                    prepare_metadata(record, source)
                )

            collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            inserted_count += len(batch)

            print(
                f"  Inserted {inserted_count}/{len(records)}"
            )

        inserted_by_source[source["name"]] = inserted_count

    # --------------------------------------------------------
    # STEP 5: Verify database
    # --------------------------------------------------------

    print("\nSTEP 5: Verifying database")

    final_count = collection.count()

    print(f"Expected records: {EXPECTED_TOTAL}")
    print(f"Actual records:   {final_count}")

    if final_count != EXPECTED_TOTAL:
        raise RuntimeError(
            "Database verification failed: "
            f"expected {EXPECTED_TOTAL}, found {final_count}."
        )

    for source in SOURCES:

        expected = source["expected_count"]
        actual = inserted_by_source[source["name"]]

        if actual != expected:
            raise RuntimeError(
                f"{source['name']} count mismatch: "
                f"expected {expected}, found {actual}."
            )

        print(
            f"{source['name']}: "
            f"{actual}/{expected} verified"
        )

    # --------------------------------------------------------
    # STEP 6: Test retrieval
    # --------------------------------------------------------

    print("\nSTEP 6: Testing sample retrieval")

    sample = collection.get(
        limit=5,
        include=["documents", "metadatas"],
    )

    if len(sample["ids"]) != 5:
        raise RuntimeError(
            "Sample retrieval failed."
        )

    for index, chunk_id in enumerate(sample["ids"]):

        metadata = sample["metadatas"][index]

        print(f"\nChunk ID: {chunk_id}")
        print(
            f"Source: {metadata.get('source_document')}"
        )
        print(
            f"Title: {metadata.get('title', 'N/A')}"
        )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DATABASE BUILD COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Database path: {DB_PATH}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total records: {final_count}")
    print("Embedding dimension: 1024")

    print("\nSource summary:")

    for source in SOURCES:
        print(
            f"  {source['name']}: "
            f"{inserted_by_source[source['name']]}"
        )

    print("\nOriginal databases were not modified.")
    print("=" * 65)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    build_database()