"""
query_vector_db.py  (AIN)
-------------------------
Goal of this file:
    question  ->  find the 5 best law clauses  ->  build a CONTEXT text
    (the CONTEXT is what we will give to the LLM in the next step)
"""

import re

import chromadb
from pathlib import Path

import ollama

import ollama

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "ain_chunks"

question = "ड्राइभिङ लाइसेन्स नवीकरण गर्न कति शुल्क लाग्छ?"


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_collection(COLLECTION_NAME)


def print_results(results):
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for rank, (id_, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        similarity = 1 - dist  # chroma returns distance; smaller = closer
        print(f"\n#{rank}  chunk_id: {id_}   (similarity ≈ {similarity:.3f})")
        print(f"    chapter {meta['chapter']}, clause {meta['clause_number']}")
        print(f"    title: {meta['title']}")
        print(f"    content: {doc[:150]}{'...' if len(doc) > 150 else ''}")


def embed_and_query(question, top_k=5):
    """Turn the question into numbers with bge-m3, then search Chroma."""
    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    query_vector = model.encode([question])["dense_vecs"][0].tolist()

    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
    )
    print(f"Query: {question}")
    print_results(results)
    return results  # <-- NEW: give the results back so other code can use them


def build_context(results):
    """
    Make ONE text block from the top-5 chunks, like:
        [ain_ch4_४५] कुनै पनि व्यक्तिले ...
        [ain_ch5_६३] कुनै पनि व्यक्तिले ...
    """
    ids = results["ids"][0]        # list of 5 chunk ids
    docs = results["documents"][0]  # list of 5 full law texts

    lines = []
    for id_, doc in zip(ids, docs):
        lines.append(f"[{id_}] {doc}")
    return "\n".join(lines)


def ask_llm(question, context):
    prompt = f"""You are a helper for Nepal's transport laws.
Answer ONLY using the CONTEXT below.
If the answer is not in the CONTEXT, say: "Not found in the provided laws."
Give the clause ID(s) you used, like [ain_ch4_४५].
Answer in the same language as the QUESTION.

CONTEXT:
{context}

QUESTION:
{question}"""

    response = ollama.chat(
        model="qwen3:8b",
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response["message"]["content"]
    # Qwen3 may include its thinking between <think> tags; remove it
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    return answer


if __name__ == "__main__":
    results = embed_and_query(question, top_k=5)
    answer = ask_llm(question, build_context(results))
    print("\nANSWER:\n", answer)