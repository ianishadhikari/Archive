"""
query_vector_with_LLM.py  (MERGED: Ain + Niyamawali + Karyabidhi + ANNEXES)
--------------------------------------------------------------------------
Save this file inside:  vectordb_project/   (next to the merged_db folder)

Goal:
    question -> search ALL books + annexes -> build CONTEXT -> Qwen3 writes the answer

What is new in this version
    1. merged_db now has 553 chunks (405 clauses + 148 annex chunks).
    2. Annex parts are GROUPED: a big annex (e.g. annex 63 has 23 parts) counts
       as ONE result, so it cannot fill all the slots.
    3. Annex chunks are mostly UNVERIFIED OCR drafts. They are labelled in the
       CONTEXT, and the LLM is told to flag any number taken from them.
    4. Each chunk is cut to MAX_CHARS_PER_CHUNK so the prompt fits in the model's
       context window (Ollama silently drops the START of a prompt that is too long).

Run:
    python query_vector_with_LLM.py
    python query_vector_with_LLM.py "your question here"
"""

import json
import re
import sys
from pathlib import Path

import chromadb
import ollama

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "merged_db")
COLLECTION_NAME = "dotm_all"

LLM_MODEL = "qwen3:8b"
TOP_K = 5
NUM_CTX = 12288            # context window given to the LLM (tokens)

# None  = search all 3 books
# or one of: "ain_2049", "niyam_2054", "nirdeshika_2060"
# (annexes belong to their parent book, so they are included in these too)
SOURCE_FILTER = None

# True  = annex chunks can appear in the results
# False = only clauses (Ain / Niyamawali / Karyabidhi)
INCLUDE_ANNEXES = True

# Fetch this many times TOP_K candidates, then group annex parts together
CANDIDATE_MULTIPLIER = 6
MIN_CANDIDATES = 30

# Cut each chunk to this many characters before sending it to the LLM.
# (Karyabidhi has chunks of 10,000+ characters; Devanagari uses many tokens.)
MAX_CHARS_PER_CHUNK = 1800

# Friendly names, used so the LLM (and you) can see which book a clause is from
BOOK_NAMES = {
    "ain_2049": "Ain (Act)",
    "niyam_2054": "Niyamawali (Rules)",
    "nirdeshika_2060": "Karyabidhi Nirdeshika (Directive)",
}


question = "ड्राइभिङ लाइसेन्स नवीकरण गर्न कति शुल्क लाग्छ?"

# optional: python query_vector_with_LLM.py "your question"
if len(sys.argv) > 1:
    question = " ".join(sys.argv[1:])


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_collection(COLLECTION_NAME)


def check_answer(answer, context, retrieved_ids):
    problems = []

    # CHECK 1: every [id] in the answer must be one we actually retrieved
    cited_ids = re.findall(r"\[([^\]]+)\]", answer)
    for cid in cited_ids:
        if cid not in retrieved_ids:
            problems.append(f"Cited ID not retrieved: {cid}")

    # CHECK 2 (your turn): every अनुसूची-N in the answer must appear in the context
    schedules = re.findall(r"अनुसूची-[०-९0-9]+", answer)
    for s in schedules:
        pass  # TODO: if s is NOT in context, add a problem message

    # CHECK 3: if the answer cites an UNVERIFIED annex chunk, it must say so
    for cid in cited_ids:
        start = context.find(f"[{cid}]")
        if start == -1:
            continue
        header = context[start:start + 300]      # the label line of that chunk
        if "UNVERIFIED" in header and "OCR" not in answer and "अप्रमाणित" not in answer:
            problems.append(
                f"Cites unverified annex {cid} but the answer has no verification note"
            )

    return problems

fake_answer = "फी अनुसूची-९९ मा छ [ain_ch1_१] [ain_ch4_५६]"
print(check_answer(fake_answer, "अनुसूची-३", ["ain_ch4_५६"]))


# ---------------------------------------------------------------------------
# Grouping helpers (annex parts -> one result)
# ---------------------------------------------------------------------------
def build_where():
    """Build the Chroma metadata filter from SOURCE_FILTER and INCLUDE_ANNEXES."""
    conditions = []
    if SOURCE_FILTER is not None:
        conditions.append({"source_document": SOURCE_FILTER})
    if not INCLUDE_ANNEXES:
        conditions.append({"document_type": {"$ne": "annex"}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def group_key(id_, meta):
    """Parts of the same annex share one key; every other chunk stays alone."""
    if meta.get("content_type") == "annex":
        return ("annex", meta.get("source_document"), meta.get("annex_number"))
    return ("chunk", id_)


def pages_text(page_lists):
    pages = sorted({p for pages in page_lists for p in pages})
    if not pages:
        return "N/A"
    if len(pages) == 1:
        return str(pages[0])
    return f"{pages[0]}-{pages[-1]}"


def group_results(results, top_k):
    """
    Candidates arrive best-first. Keep the best chunk of every group, remember how
    many parts matched and their PDF pages. Returns the SAME shape as Chroma's
    results, so print_results / build_context / check_answer work unchanged.
    """
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    groups = {}
    order = []
    for i in range(len(ids)):
        meta = metas[i] or {}
        key = group_key(ids[i], meta)
        if key not in groups:
            groups[key] = {"best": i, "parts": 0, "page_lists": []}
            order.append(key)
        groups[key]["parts"] += 1
        try:
            groups[key]["page_lists"].append(json.loads(meta.get("source_pages", "[]")))
        except (TypeError, ValueError):
            pass

    out = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    for key in order[:top_k]:
        g = groups[key]
        i = g["best"]
        meta = dict(metas[i] or {})
        meta["_parts"] = g["parts"]                       # extra info for display
        meta["_pages"] = pages_text(g["page_lists"])
        out["ids"][0].append(ids[i])
        out["documents"][0].append(docs[i])
        out["metadatas"][0].append(meta)
        out["distances"][0].append(dists[i])
    return out


def is_unverified(meta):
    return meta.get("content_type") == "annex" and meta.get("needs_verification") is not False


def print_results(results):
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for rank, (id_, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        similarity = 1 - dist  # chroma returns distance; smaller = closer
        book = BOOK_NAMES.get(meta.get("source_document"), "?")
        print(f"\n#{rank}  chunk_id: {id_}   (similarity ≈ {similarity:.3f})")
        print(f"    book: {book}")
        if meta.get("content_type") == "annex":
            print(f"    annex {meta.get('annex_number')}: {meta.get('annex_title')}"
                  f"   (matching parts: {meta.get('_parts')}, PDF pages: {meta.get('_pages')})")
            if is_unverified(meta):
                print("    ⚠️  UNVERIFIED OCR DRAFT - check the PDF pages")
        else:
            print(f"    chapter {meta.get('chapter')}, clause {meta.get('clause_number')}")
        print(f"    title: {meta.get('title')}")
        print(f"    content: {doc[:150]}{'...' if len(doc) > 150 else ''}")


def embed_and_query(question, top_k=TOP_K):
    """Turn the question into numbers with bge-m3, then search Chroma."""
    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    query_vector = model.encode([question])["dense_vecs"][0].tolist()

    collection = get_collection()
    where_filter = build_where()

    if where_filter:
        available = len(collection.get(where=where_filter, include=[])["ids"])
    else:
        available = collection.count()

    n = min(max(top_k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES), available)

    # If grouping leaves fewer than top_k results, fetch more candidates and retry
    while True:
        raw = collection.query(
            query_embeddings=[query_vector],
            n_results=n,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
        results = group_results(raw, top_k)
        if len(results["ids"][0]) >= top_k or n >= available:
            break
        n = min(n * 2, available)

    print(f"Query: {question}")
    print_results(results)
    return results


def build_context(results):
    """
    Make ONE text block from the top chunks, like:
        [ain_ch4_४५] (Ain (Act)) कुनै पनि व्यक्तिले ...
        [niyama_annex_३] (Niyamawali (Rules), अनुसूची-३) {UNVERIFIED OCR DRAFT; PDF pages 43-50} दस्तुर ...
    """
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    blocks = []
    for id_, doc, meta in zip(ids, docs, metas):
        book = BOOK_NAMES.get(meta.get("source_document"), "unknown book")

        label = f"[{id_}] ({book}"
        if meta.get("content_type") == "annex":
            label += f", अनुसूची-{meta.get('annex_number')}"
        label += ")"
        if is_unverified(meta):
            label += f" {{UNVERIFIED OCR DRAFT; PDF pages {meta.get('_pages')}}}"

        text = doc.strip()
        if len(text) > MAX_CHARS_PER_CHUNK:
            text = text[:MAX_CHARS_PER_CHUNK] + " ...[cut]"

        blocks.append(f"{label} {text}")
    return "\n\n".join(blocks)


def ask_llm(question, context):
    prompt = f"""You are a helper for Nepal's transport (DOTM) laws.
Use ONLY the CONTEXT. Never invent numbers or advice that is not in the CONTEXT.
Answer in the same language as the QUESTION, using exactly this format:

उत्तर: (1-2 sentences answering the question)
कानुनले के भन्छ: (bullet points of the relevant facts from CONTEXT)
के उल्लेख छैन: (what the CONTEXT does not give, e.g. an amount. If the CONTEXT
says the amount is in a Schedule (अनुसूची), name that Schedule.)
स्रोत: (the clause IDs used, like [ain_ch4_५६], [niyama_ch4_२३])

When the CONTEXT says a fee is "as per Schedule N" (अनुसूची-N बमोजिमको दस्तुर),
name exactly that Schedule N. Never use a Schedule number that belongs to
something else (for example a medical certificate format).

Some CONTEXT items are marked {{UNVERIFIED OCR DRAFT}}. They are scanned schedule
tables and their numbers may be misread. If you use a number from such an item:
- write the number, and add: (अप्रमाणित OCR - PDF पृष्ठ X-Y मा जाँच गर्नुहोस्)
  using the PDF pages given in the marker;
- if a number looks garbled, or you cannot tell which row or column it belongs
  to, say it is unclear instead of guessing.

CONTEXT:
{context}

QUESTION:
{question}"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": NUM_CTX},
    )
    answer = response["message"]["content"]
    # Qwen3 may include its thinking between <think> tags; remove it
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    return answer




if __name__ == "__main__":
    results = embed_and_query(question, top_k=TOP_K)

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

    retrieved_ids = results["ids"][0]
    problems = check_answer(answer, context, retrieved_ids)
    print("\nCHECK:", problems if problems else "OK ✅")