"""
query_vector_with_LLM.py   (MERGED DB + AGENT)
----------------------------------------------
Save inside:  vectordb_project/   (next to the merged_db folder)

Pipeline:
    question
      -> AGENT: analyze (language? clear? one question or several?)
           - not clear  -> ask the user a short question, then continue
           - several    -> split into sub-questions
      -> search merged_db once per sub-question, merge the chunks
      -> build CONTEXT
      -> Qwen3 writes the answer (fixed format, cites clause IDs)
      -> code checks the answer (cited IDs / schedules must be in the context)
"""

import json
import re
from pathlib import Path

import chromadb
import ollama

# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "merged_db")
COLLECTION_NAME = "dotm_all"

LLM_MODEL = "qwen3:8b"
EMBED_MODEL = "BAAI/bge-m3"

TOP_K = 5                 # chunks fetched per (sub-)question
MAX_CONTEXT_CHUNKS = 6    # max chunks sent to the LLM (keeps the prompt small)
MAX_SUB_QUESTIONS = 3

# None = search all 3 books, or "ain_2049" / "niyam_2054" / "nirdeshika_2060"
SOURCE_FILTER = None

BOOK_NAMES = {
    "ain_2049": "Ain (Act)",
    "niyam_2054": "Niyamawali (Rules)",
    "nirdeshika_2060": "Karyabidhi Nirdeshika (Directive)",
}

# The question you want to ask:
question = "ड्राइभिङ लाइसेन्स नवीकरण गर्न कति शुल्क लाग्छ?"

# Set to True to ONLY test the agent on 3 sample questions (no search, no answer)
RUN_AGENT_TESTS = False

AGENT_TEST_QUESTIONS = [
    "license",
    "नवीकरणका लागि के कागजात चाहिन्छ र कति शुल्क लाग्छ?",
    "license renew garna k k chahincha",
]


# ============================================================
# DATABASE + EMBEDDING
# ============================================================

def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_collection(COLLECTION_NAME)


_embedder = None


def get_embedder():
    """Load BGE-M3 only once (loading takes a few seconds)."""
    global _embedder
    if _embedder is None:
        from FlagEmbedding import BGEM3FlagModel

        _embedder = BGEM3FlagModel(EMBED_MODEL, use_fp16=True)
    return _embedder


def embed_query(text):
    return get_embedder().encode([text])["dense_vecs"][0].tolist()


def search(text, top_k=TOP_K):
    """Search the merged DB for ONE question. Returns a Chroma results dict."""
    where_filter = None
    if SOURCE_FILTER is not None:
        where_filter = {"source_document": SOURCE_FILTER}

    return get_collection().query(
        query_embeddings=[embed_query(text)],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )


def print_results(results):
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for rank, (id_, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        similarity = 1 - dist  # chroma returns distance; smaller = closer
        book = BOOK_NAMES.get(meta.get("source_document"), "?")
        print(f"  #{rank}  {id_}   (similarity ≈ {similarity:.3f})  [{book}]")
        print(f"       {meta.get('title')}")


def merge_results(result_list, max_chunks=MAX_CONTEXT_CHUNKS):
    """
    Combine the results of several sub-questions into ONE results dict.
    Takes the best chunk of each sub-question in turn (round-robin), skips
    duplicates, and stops at max_chunks.
    """
    merged = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    seen = set()

    longest = max(len(r["ids"][0]) for r in result_list)
    for rank in range(longest):
        for r in result_list:
            if rank >= len(r["ids"][0]):
                continue
            chunk_id = r["ids"][0][rank]
            if chunk_id in seen:
                continue
            if len(merged["ids"][0]) >= max_chunks:
                return merged
            seen.add(chunk_id)
            merged["ids"][0].append(chunk_id)
            merged["documents"][0].append(r["documents"][0][rank])
            merged["metadatas"][0].append(r["metadatas"][0][rank])
            merged["distances"][0].append(r["distances"][0][rank])
    return merged


def build_context(results):
    """
    ONE text block, like:
        [ain_ch4_४५] (Ain (Act)) कुनै पनि व्यक्तिले ...
        [niyama_ch4_२३] (Niyamawali (Rules)) (१) चालकले ...
    """
    lines = []
    for id_, doc, meta in zip(results["ids"][0], results["documents"][0], results["metadatas"][0]):
        book = BOOK_NAMES.get(meta.get("source_document"), "unknown book")
        lines.append(f"[{id_}] ({book}) {doc}")
    return "\n".join(lines)


# ============================================================
# AGENT: analyze the question BEFORE searching
# ============================================================

def _extract_json(text):
    """Get a JSON object out of the model's reply (even with <think> or extra text)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def analyze_question(user_question):
    """
    Returns a dict:
      language: "nepali" | "english" | "romanized_nepali"
      is_clear: bool
      clarifying_question: str   (only when not clear)
      sub_questions: list[str]   (1 item for a single question)
    If anything goes wrong, falls back to "clear, single question".
    """
    fallback = {
        "language": "unknown",
        "is_clear": True,
        "clarifying_question": "",
        "sub_questions": [user_question],
    }

    prompt = f"""You analyze questions about Nepal's driving licence and vehicle (DOTM) laws.
Return ONLY a JSON object with exactly these keys:

"language": "nepali" (Devanagari), "english", or "romanized_nepali" (Nepali written in English letters)
"is_clear": true if the question names a topic (licence, registration, fee, route permit, ...)
            and what the user wants to know. false ONLY if it is too vague to search
            (for example just one word like "license").
"clarifying_question": if is_clear is false, ONE short question to ask the user,
            written in the same language as the user's question. Otherwise "".
"sub_questions": a list of separate questions. If the user asks one thing, the list has
            ONE item. If the user asks several things (for example documents AND fee),
            split them into separate questions. Maximum {MAX_SUB_QUESTIONS}.
            If the language is "romanized_nepali", rewrite each sub-question in
            Nepali (Devanagari). Otherwise keep the user's own words.

USER QUESTION: {user_question}

/no_think"""

    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0, "num_ctx": 4096},
        )
        data = _extract_json(response["message"]["content"])
    except Exception as error:
        print(f"[agent] could not analyze the question ({error}). Using it as it is.")
        return fallback

    # --- clean up / validate what the model returned ---
    subs = data.get("sub_questions")
    if not isinstance(subs, list):
        subs = []
    subs = [s.strip() for s in subs if isinstance(s, str) and s.strip()]
    subs = subs[:MAX_SUB_QUESTIONS] or [user_question]

    return {
        "language": str(data.get("language", "unknown")).lower(),
        "is_clear": bool(data.get("is_clear", True)),
        "clarifying_question": str(data.get("clarifying_question", "") or "").strip(),
        "sub_questions": subs,
    }


# ============================================================
# ANSWER (LLM) + CHECK (code)
# ============================================================

def ask_llm(user_question, context, language):
    if language == "english":
        answer_language = "English"
    else:
        answer_language = "Nepali (Devanagari script)"

    prompt = f"""You are a helper for Nepal's transport (DOTM) laws.
Use ONLY the CONTEXT. Never invent numbers or advice that is not in the CONTEXT.
Copy every number, Schedule (अनुसूची) and clause reference exactly as it is written
in the CONTEXT. Attach each fact to the clause ID it came from.
Write the answer in {answer_language}, using exactly this format:

उत्तर: (1-2 sentences answering the question)
कानुनले के भन्छ: (bullet points of the relevant facts from the CONTEXT)
के उल्लेख छैन: (what the CONTEXT does not give, e.g. an amount. If the CONTEXT
says the amount is in a Schedule (अनुसूची), name that Schedule.)
स्रोत: (the clause IDs used, like [ain_ch4_५६], [niyama_ch4_२३])



Important: the text of Schedules (अनुसूची) is NOT included in the CONTEXT.
If a fee, form or amount is "as per Schedule N", say that it is given in
Schedule N, which is not available here. Never say the Schedule lacks it.

CONTEXT:
{context}

QUESTION:
{user_question}"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 8192},
    )
    answer = response["message"]["content"]
    # Qwen3 may include its thinking between <think> tags; remove it
    return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()


def check_answer(answer, context, retrieved_ids):
    """Returns a list of problems (empty list = nothing suspicious found)."""
    problems = []

    # CHECK 1: every [id] in the answer must be one we actually retrieved
    for cid in re.findall(r"\[([^\]]+)\]", answer):
        if cid not in retrieved_ids:
            problems.append(f"Cited ID not retrieved: {cid}")

    # CHECK 2: every अनुसूची-N in the answer must appear in the context
    for s in re.findall(r"अनुसूची-[०-९0-9]+", answer):
        if s not in context:
            problems.append(f"Schedule not in context: {s}")

    return problems


# ============================================================
# THE WHOLE PIPELINE
# ============================================================

def run_agent(user_question):
    # ---- 1. AGENT: analyze ----
    plan = analyze_question(user_question)
    print("\n" + "=" * 70)
    print("AGENT ANALYSIS")
    print("=" * 70)
    print(json.dumps(plan, ensure_ascii=False, indent=2))

    # ---- 2. AGENT: ask for clarification (once) ----
    if not plan["is_clear"] and plan["clarifying_question"]:
        print("\n❓", plan["clarifying_question"])
        extra = input("Your answer: ").strip()
        if extra:
            user_question = f"{user_question} ({extra})"
            plan = analyze_question(user_question)
            print("\nAGENT ANALYSIS (after your answer)")
            print(json.dumps(plan, ensure_ascii=False, indent=2))

    # ---- 3. SEARCH once per sub-question ----
    print("\n" + "=" * 70)
    print("SEARCH")
    print("=" * 70)
    all_results = []
    for sub in plan["sub_questions"]:
        print(f"\nSub-question: {sub}")
        results = search(sub)
        print_results(results)
        all_results.append(results)

    merged = merge_results(all_results)
    context = build_context(merged)

    print("\n" + "=" * 70)
    print(f"CONTEXT sent to the LLM  ({len(merged['ids'][0])} chunks)")
    print("=" * 70)
    print(context)

    # ---- 4. ANSWER ----
    answer = ask_llm(user_question, context, plan["language"])
    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(answer)

    # ---- 5. CHECK ----
    problems = check_answer(answer, context, merged["ids"][0])
    print("\nCHECK:", problems if problems else "OK ✅")

    return answer


if __name__ == "__main__":
    if RUN_AGENT_TESTS:
        for q in AGENT_TEST_QUESTIONS:
            print("\nQ:", q)
            print(json.dumps(analyze_question(q), ensure_ascii=False, indent=2))
    else:
        run_agent(question)