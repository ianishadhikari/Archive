"""
query_vector_db_with_LLM.py  (MERGED: Ain + Niyamawali + Karyabidhi)
--------------------------------------------------------------------
Save this file inside:  vectordb_project/   (next to the merged_db folder)

Goal:
    question -> search ALL 3 books -> build CONTEXT -> Qwen3 writes the answer
"""

import re
from pathlib import Path

import chromadb
import ollama

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "merged_db")
COLLECTION_NAME = "dotm_all"

LLM_MODEL = "qwen3:8b"
TOP_K = 5

# None  = search all 3 books
# or one of: "ain_2049", "niyam_2054", "nirdeshika_2060"
SOURCE_FILTER = None

# Friendly names, used so the LLM (and you) can see which book a clause is from
BOOK_NAMES = {
    "ain_2049": "Ain (Act)",
    "niyam_2054": "Niyamawali (Rules)",
    "nirdeshika_2060": "Karyabidhi Nirdeshika (Directive)",
}





question = "ड्राइभिङ लाइसेन्स नवीकरण गर्न कति शुल्क लाग्छ?"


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

    return problems

fake_answer = "फी अनुसूची-९९ मा छ [ain_ch1_१] [ain_ch4_५६]"
print(check_answer(fake_answer, "अनुसूची-३", ["ain_ch4_५६"]))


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
        print(f"    chapter {meta.get('chapter')}, clause {meta.get('clause_number')}")
        print(f"    title: {meta.get('title')}")
        print(f"    content: {doc[:150]}{'...' if len(doc) > 150 else ''}")


def embed_and_query(question, top_k=TOP_K):
    """Turn the question into numbers with bge-m3, then search Chroma."""
    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    query_vector = model.encode([question])["dense_vecs"][0].tolist()

    collection = get_collection()

    where_filter = None
    if SOURCE_FILTER is not None:
        where_filter = {"source_document": SOURCE_FILTER}

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )
    print(f"Query: {question}")
    print_results(results)
    return results


def build_context(results):
    """
    Make ONE text block from the top chunks, like:
        [ain_ch4_४५] (Ain (Act)) कुनै पनि व्यक्तिले ...
        [niyama_ch4_२३] (Niyamawali (Rules)) (१) चालकले ...
    """
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    lines = []
    for id_, doc, meta in zip(ids, docs, metas):
        book = BOOK_NAMES.get(meta.get("source_document"), "unknown book")
        lines.append(f"[{id_}] ({book}) {doc}")
    return "\n".join(lines)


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

CONTEXT:
{context}

QUESTION:
{question}"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 8192},
    )
    answer = response["message"]["content"]
    # Qwen3 may include its thinking between <think> tags; remove it
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    return answer




if __name__ == "__main__":
    results = embed_and_query(question, top_k=TOP_K)

    context = build_context(results)
    print("\n" + "=" * 70)
    print("CONTEXT sent to the LLM:")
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