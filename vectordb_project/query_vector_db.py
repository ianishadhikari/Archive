import json

import chromadb
from FlagEmbedding import BGEM3FlagModel
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "merged_db"
COLLECTION_NAME = "dotm_all"

MODEL_NAME = "BAAI/bge-m3"

DEFAULT_TOP_K = 5

# Available document sources
SOURCES = {
    "1": {
        "name": "ALL DOCUMENTS",
        "source_document": None,
    },
    "2": {
        "name": "AIN",
        "source_document": "ain_2049",
    },
    "3": {
        "name": "NIYAMAWALI",
        "source_document": "niyam_2054",
    },
    "4": {
        "name": "KARYABIDHI",
        "source_document": "nirdeshika_2060",
    },
    "5": {
        "name": "ANNEXES ONLY",
        "source_document": None,
        "document_type": "annex",
    },
}

# Fetch this many times top_k candidates, then group annex parts together
# so that one big annex (e.g. annex 63 has 23 parts) cannot fill every slot.
CANDIDATE_MULTIPLIER = 6
MIN_CANDIDATES = 30


# ============================================================
# INITIALIZE CHROMADB
# ============================================================

def initialize_database():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"\nDatabase directory not found:\n{DB_PATH}\n\n"
            "Run build_vector_db.py first."
        )

    print("\nConnecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )
    except Exception as error:
        raise RuntimeError(
            f"Could not find collection '{COLLECTION_NAME}'. "
            "Build the database first."
        ) from error

    count = collection.count()

    if count == 0:
        raise RuntimeError(
            "The collection exists but contains no records."
        )

    print("Database connected successfully.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total records: {count}")

    return collection


# ============================================================
# LOAD BGE-M3 MODEL
# ============================================================

def load_embedding_model():

    print("\nLoading BGE-M3 embedding model...")
    print(f"Model: {MODEL_NAME}")

    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=True,
    )

    print("BGE-M3 loaded successfully.")

    return model


# ============================================================
# GENERATE QUERY EMBEDDING
# ============================================================

def generate_query_embedding(model, query):

    output = model.encode(
        [query],
        batch_size=1,
        max_length=8192,
    )

    dense_embedding = output["dense_vecs"][0]

    # Convert NumPy array to a regular Python list
    query_embedding = dense_embedding.tolist()

    if len(query_embedding) != 1024:
        raise ValueError(
            "Incorrect query embedding dimension. "
            f"Expected 1024, got {len(query_embedding)}."
        )

    return query_embedding


# ============================================================
# SEARCH VECTOR DATABASE
# ============================================================

def build_where_filter(source):

    conditions = []

    if source and source.get("source_document"):
        conditions.append(
            {"source_document": source["source_document"]}
        )

    if source and source.get("document_type"):
        conditions.append(
            {"document_type": source["document_type"]}
        )

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


def group_key(chunk_id, metadata):
    """Annex parts of the same annex share one key; other chunks stay alone."""

    if metadata.get("content_type") == "annex":
        return (
            "annex",
            metadata.get("source_document"),
            metadata.get("annex_number"),
        )

    return ("chunk", chunk_id)


def pages_text(page_lists):

    pages = sorted({page for pages in page_lists for page in pages})

    if not pages:
        return "N/A"

    if len(pages) == 1:
        return str(pages[0])

    return f"{pages[0]}-{pages[-1]}"


def search_database(
    collection,
    model,
    query,
    top_k=DEFAULT_TOP_K,
    source=None,
):

    if not query.strip():
        print("Please enter a valid question.")
        return

    if top_k < 1:
        print("top_k must be at least 1.")
        return

    print("\nGenerating query embedding...")

    query_embedding = generate_query_embedding(
        model,
        query,
    )

    where_filter = build_where_filter(source)

    # Count how many records the filter allows
    if where_filter:
        available_count = len(
            collection.get(where=where_filter, include=[])["ids"]
        )
    else:
        available_count = collection.count()

    if available_count == 0:
        print("No records found for this document source.")
        return

    candidate_count = min(
        max(top_k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES),
        available_count,
    )  

    print("Searching vector database...")

    # Fetch candidates and group annex parts. If grouping leaves fewer than
    # top_k results (e.g. one annex with 23 parts filled the candidates),
    # fetch more candidates and try again.
    while True:

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_count,
            where=where_filter,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        groups = {}
        order = []

        for index in range(len(ids)):

            metadata = metadatas[index] or {}
            key = group_key(ids[index], metadata)

            if key not in groups:
                groups[key] = {
                    "best_index": index,
                    "part_ids": [],
                    "page_lists": [],
                }
                order.append(key)

            group = groups[key]
            group["part_ids"].append(ids[index])

            try:
                group["page_lists"].append(
                    json.loads(metadata.get("source_pages", "[]"))
                )
            except (TypeError, ValueError):
                pass

        if len(order) >= top_k or candidate_count >= available_count:
            break

        candidate_count = min(candidate_count * 2, available_count)

    selected = order[:top_k]

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 75)
    print("SEARCH RESULTS")
    print("=" * 75)

    print(f"\nQuestion: {query}")
    print(f"Results found: {len(selected)}")

    for rank, key in enumerate(selected, start=1):

        group = groups[key]
        index = group["best_index"]

        chunk_id = ids[index]
        document = documents[index] or ""
        metadata = metadatas[index] or {}
        distance = distances[index]

        # ChromaDB uses cosine distance.
        similarity = 1.0 - distance

        print("\n" + "-" * 75)
        print(f"RESULT {rank}")
        print("-" * 75)

        print(f"Chunk ID: {chunk_id}")

        print(f"Source: {metadata.get('source_document', 'N/A')}")
        print(f"Document Type: {metadata.get('document_type', 'N/A')}")
        print(f"Legal Year: {metadata.get('legal_year', 'N/A')}")

        if metadata.get("content_type") == "annex":

            print(f"Annex Number: {metadata.get('annex_number', 'N/A')}")
            print(f"Annex Title: {metadata.get('annex_title', 'N/A')}")
            print(f"Related Rule: {metadata.get('related_rule', 'N/A')}")
            print(
                f"Matching parts of this annex: "
                f"{len(group['part_ids'])}"
            )
            print(
                f"PDF pages (matching parts): "
                f"{pages_text(group['page_lists'])}"
            )

            if metadata.get("needs_verification") is not False:
                print(
                    "WARNING: UNVERIFIED OCR DRAFT - do not quote "
                    "values from this text; check the PDF pages."
                )

        else:

            print(f"Chapter: {metadata.get('chapter', 'N/A')}")
            print(f"Clause Number: {metadata.get('clause_number', 'N/A')}")
            print(
                f"Subclause Number: "
                f"{metadata.get('subclause_number', 'N/A')}"
            )

        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Content Type: {metadata.get('content_type', 'N/A')}")
        print(f"Cosine Distance: {distance:.4f}")
        print(f"Cosine Similarity: {similarity:.4f}")

        print("\nDocument Content:")
        print("-" * 75)
        print(document)

        summary = metadata.get("summary")

        if summary:
            print("\nSummary:")
            print(summary)

    print("\n" + "=" * 75)


# ============================================================
# SELECT DOCUMENT SOURCE
# ============================================================

def select_source():

    print("\nSELECT DOCUMENT SOURCE")
    print("-" * 45)

    for key, source in SOURCES.items():
        print(f"{key}. {source['name']}")

    while True:

        choice = input(f"\nSelect source (1-{len(SOURCES)}): ").strip()

        if choice in SOURCES:
            return SOURCES[choice]

        print(f"Invalid choice. Please select 1-{len(SOURCES)}.")


# ============================================================
# INTERACTIVE QUERY LOOP
# ============================================================

def interactive_query(collection, model):

    print("\n" + "=" * 65)
    print("DOTM LEGAL DOCUMENT SEARCH SYSTEM")
    print("=" * 65)

    print("\nAvailable commands:")
    print("  Enter a question to search.")
    print("  Type 'source' to change document source.")
    print("  Type 'exit' to quit.")

    selected_source = select_source()

    while True:

        print("\n" + "-" * 65)

        query = input("\nEnter your question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("\nExiting search system.")
            break

        if query.lower() == "source":
            selected_source = select_source()
            continue

        if not query:
            print("Question cannot be empty.")
            continue

        # Ask for number of results
        top_k_input = input(
            f"Number of results (default {DEFAULT_TOP_K}): "
        ).strip()

        if not top_k_input:
            top_k = DEFAULT_TOP_K
        else:
            try:
                top_k = int(top_k_input)

                if top_k < 1:
                    print("Please enter a positive number.")
                    continue

            except ValueError:
                print("Invalid number. Using default top_k.")
                top_k = DEFAULT_TOP_K

        try:

            search_database(
                collection=collection,
                model=model,
                query=query,
                top_k=top_k,
                source=selected_source,
            )

        except Exception as error:

            print("\nAn error occurred during search:")
            print(error)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nInitializing DOTM search system...")

    # Connect to database
    collection = initialize_database()

    # Load embedding model only once
    model = load_embedding_model()

    # Start interactive search
    interactive_query(
        collection=collection,
        model=model,
    )


if __name__ == "__main__":
    main()