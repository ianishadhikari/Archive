import json
from pathlib import Path

import torch
from FlagEmbedding import BGEM3FlagModel

# ---- 0. Paths (relative to this script, not to where you run it) ----
BASE = Path(__file__).resolve().parent
INPUT_FILE = BASE / "karyabidhi_chunks_no_embeddings.json"
OUTPUT_FILE = BASE / "karyabidhi_chunks_with_new_embeddings.json"

# ---- 1. Load chunks ----
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

with INPUT_FILE.open("r", encoding="utf-8") as f:
    all_chunks = json.load(f)

if not isinstance(all_chunks, list) or not all_chunks:
    raise ValueError("Expected a non-empty JSON list of chunks.")

print(f"Loaded {len(all_chunks)} chunks total")

# ---- 2. Build text to embed: title + summary ----
texts = []
for c in all_chunks:
    title = (c.get("title") or "").strip()
    summary = (c.get("summary") or "").strip()

    if title and summary:
        combined = f"{title}. {summary}"
    else:
        combined = title or summary

    if not combined:
        raise ValueError(f"Empty title and summary in {c['chunk_id']}")

    texts.append(combined)

# ---- 3. Load model ----
model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=torch.cuda.is_available(),
)

# ---- 4. Generate dense embeddings ----
output = model.encode(
    texts,
    batch_size=12,
    max_length=512,
    return_dense=True,
    return_sparse=False,
    return_colbert_vecs=False,
)
dense_vecs = output["dense_vecs"]  # shape: (141, 1024)

if dense_vecs.shape != (len(all_chunks), 1024):
    raise ValueError(f"Unexpected embedding shape: {dense_vecs.shape}")

# ---- 5. Attach embedding to each ORIGINAL chunk and save ----
for chunk, vec in zip(all_chunks, dense_vecs):
    chunk["embedding"] = vec.tolist()

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    json.dump(all_chunks, f, ensure_ascii=False, indent=2)

print(f"Saved {len(all_chunks)} chunks with embeddings.")
print("Embedding dimension:", len(all_chunks[0]["embedding"]))
print("Output file:", OUTPUT_FILE)