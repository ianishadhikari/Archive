#!/usr/bin/env python3
"""
KARYABIDHI retrieval evaluator: 64 bilingual test cases.
Uses the existing ChromaDB; it does NOT rebuild or modify the database.

Install:
    pip install chromadb FlagEmbedding

Run:
    python test_chroma_retrieval.py
    python test_chroma_retrieval.py --language en
    python test_chroma_retrieval.py --top-k 10
    python test_chroma_retrieval.py --language en --top-k 10
"""

import argparse
import json
from pathlib import Path

import chromadb
from FlagEmbedding import BGEM3FlagModel


# Each tuple: id, group, Nepali question, English question,
# expected clause, expected chunk ID, optional confusing sibling IDs.
_RAW_CASES = [
(1, 'front_matter', 'यस ऐनको नाम के हो र यो कहिलेदेखि प्रारम्भ हुन्छ?', 'What is the name of this Act, and when does it commence?', 'Chapter 1, Section 1', 'ain_ch1_१', []),
(2, 'definitions', "यस ऐनमा 'सवारी' भन्नाले के बुझिन्छ?", "What does the term 'vehicle' mean under this Act?", 'Chapter 1, Section 2', 'ain_ch1_२', []),
(3, 'vehicle_classification', 'दश टनभन्दा बढी वजन भएको सवारीलाई कुन वर्गमा राखिन्छ?', 'How is a vehicle weighing more than ten tons classified?', 'Chapter 2, Section 3', 'ain_ch2_३', ['ain_ch2_४', 'ain_ch2_५']),
(4, 'vehicle_classification', 'चारदेखि दश टनसम्म वजन भएको सवारी कुन वर्ग हो?', 'What category applies to a vehicle weighing between four and ten tons?', 'Chapter 2, Section 4', 'ain_ch2_४', ['ain_ch2_३', 'ain_ch2_५']),
(5, 'vehicle_classification', 'चार टनभन्दा कम वजन भएको सवारीलाई के भनिन्छ?', 'What is a vehicle weighing less than four tons called?', 'Chapter 2, Section 5', 'ain_ch2_५', ['ain_ch2_३', 'ain_ch2_४']),
(6, 'vehicle_type', 'यातायात सेवा सञ्चालन गर्न दर्ता भएको सवारीलाई के भनिन्छ?', 'What is a vehicle registered to operate transport services called?', 'Chapter 2, Section 6', 'ain_ch2_६', ['ain_ch2_७', 'ain_ch2_८']),
(7, 'vehicle_type', 'निजी सवारीलाई यातायात सेवा सञ्चालनमा प्रयोग गर्न पाइन्छ कि पाइँदैन?', 'Can a private vehicle be used to operate a transport service?', 'Chapter 2, Section 8', 'ain_ch2_८', ['ain_ch2_६', 'ain_ch2_९']),
(8, 'vehicle_type', 'सरकारी सवारीको पहिचानका लागि कस्तो नम्बर प्लेट राख्नुपर्छ?', 'What number plate must be used to identify a government vehicle?', 'Chapter 2, Section 9', 'ain_ch2_९', ['ain_ch2_१०', 'ain_ch2_११']),
(9, 'registration', 'विदेशबाट आयात गरिएको सवारीको प्रवेश दर्ता कहाँ गराउनुपर्छ?', 'Where must an imported vehicle be registered on entry into Nepal?', 'Chapter 3, Section 13', 'ain_ch3_१३', []),
(10, 'registration', 'सवारी खरिद वा आयात गरेपछि कति दिनभित्र दर्ता गराउनुपर्छ?', 'Within how many days must a purchased or imported vehicle be registered?', 'Chapter 3, Section 14', 'ain_ch3_१४', ['ain_ch3_१५']),
(11, 'registration', 'सवारी दर्ताका लागि दरखास्त दिँदा कुन प्रमाण तथा कागजात पेश गर्नुपर्छ?', 'What proof and documents must accompany an application to register a vehicle?', 'Chapter 3, Section 15', 'ain_ch3_१५', ['ain_ch3_१६']),
(12, 'registration', 'सवारी दर्ता भएपछि दर्ताको प्रमाणपत्र कसरी दिइन्छ?', 'How is a vehicle registration certificate issued after registration?', 'Chapter 3, Section 16', 'ain_ch3_१६', ['ain_ch3_१७']),
(13, 'roadworthiness', 'सवारी दर्ता गर्नुअघि सडकमा चल्न सक्ने अवस्थाबारे के जाँच गर्नुपर्छ?', 'What roadworthiness check is required before registering a vehicle?', 'Chapter 3, Section 17', 'ain_ch3_१७', ['ain_ch3_२३', 'ain_ch3_२४']),
(14, 'registration', 'कुन अवस्थामा सवारी अस्थायी रूपमा दर्ता गर्न सकिन्छ?', 'Under what circumstances may a vehicle be temporarily registered?', 'Chapter 3, Section 19', 'ain_ch3_१९', ['ain_ch3_२०', 'ain_ch3_२१']),
(15, 'registration', 'अस्थायी दर्ताका लागि कसरी दरखास्त दिनुपर्छ?', 'How must an application for temporary vehicle registration be submitted?', 'Chapter 3, Section 20', 'ain_ch3_२०', ['ain_ch3_१९', 'ain_ch3_२१']),
(16, 'registration', 'एक क्षेत्रमा दर्ता भएको सवारी अर्को क्षेत्रमा लामो समय चलाउन के गर्नुपर्छ?', 'What must be done to use a vehicle registered in one area in another area for an extended period?', 'Chapter 3, Section 27', 'ain_ch3_२७', ['ain_ch3_२५', 'ain_ch3_२६']),
(17, 'registration', 'सवारी दर्ताको प्रमाणपत्र नवीकरण गर्ने व्यवस्था के छ?', 'What does the Act provide for renewing a vehicle registration certificate?', 'Chapter 3, Section 31', 'ain_ch3_३१', ['ain_ch3_३३', 'ain_ch3_३४']),
(18, 'registration', 'सवारीको स्वामित्व अर्को व्यक्तिमा सर्दा नामसारी कसरी गरिन्छ?', 'How is vehicle ownership transferred to another person?', 'Chapter 3, Section 37', 'ain_ch3_३७', ['ain_ch3_३८', 'ain_ch3_३९']),
(19, 'registration', 'सवारीको दर्ता प्रमाणपत्रको प्रतिलिपि कसरी प्राप्त गर्न सकिन्छ?', 'How can a duplicate vehicle registration certificate be obtained?', 'Chapter 3, Section 43', 'ain_ch3_४३', ['ain_ch3_३१']),
(20, 'driver_licence', 'चालक अनुमतिपत्र प्राप्त गर्न अयोग्य हुने अवस्था के के हुन्?', 'What circumstances make a person ineligible for a driving licence?', 'Chapter 4, Section 47', 'ain_ch4_४७', ['ain_ch4_४८', 'ain_ch4_४९']),
(21, 'driver_licence', 'चालक अनुमतिपत्रका लागि दरखास्त कसरी दिनुपर्छ?', 'How must a person apply for a driving licence?', 'Chapter 4, Section 48', 'ain_ch4_४८', ['ain_ch4_४९', 'ain_ch4_५०']),
(22, 'driver_licence', 'चालक अनुमतिपत्र दिनुअघि दरखास्तवालाको के परीक्षण गरिन्छ?', 'What examination is conducted before issuing a driving licence?', 'Chapter 4, Section 49', 'ain_ch4_४९', ['ain_ch4_४८', 'ain_ch4_५०']),
(23, 'driver_licence', 'चालक अनुमतिपत्र जारी गर्ने व्यवस्था के छ?', 'What are the provisions for issuing a driving licence?', 'Chapter 4, Section 50', 'ain_ch4_५०', ['ain_ch4_४९', 'ain_ch4_५१']),
(24, 'driver_licence', 'चालक अनुमतिपत्रको वैधता र नवीकरणसम्बन्धी व्यवस्था के छ?', 'What does the Act provide about driving licence validity and renewal?', 'Chapter 4, Section 54', 'ain_ch4_५४', ['ain_ch4_५६', 'ain_ch4_५७']),
(25, 'driver_licence', 'चालक अनुमतिपत्र नवीकरण कसरी गरिन्छ?', 'How is a driving licence renewed?', 'Chapter 4, Section 56', 'ain_ch4_५६', ['ain_ch4_५४', 'ain_ch4_५८']),
(26, 'route_permit', 'बाटो इजाजतपत्र नलिई यातायात सेवा सञ्चालन गर्न पाइन्छ?', 'Can a transport service operate without a route permit?', 'Chapter 6, Section 75', 'ain_ch6_७५', ['ain_ch6_७६', 'ain_ch6_७७']),
(27, 'route_permit', 'बाटो इजाजतपत्र प्राप्त गर्न के प्रक्रिया अपनाउनुपर्छ?', 'What procedure must be followed to obtain a route permit?', 'Chapter 6, Section 76', 'ain_ch6_७६', ['ain_ch6_७५', 'ain_ch6_७७']),
(28, 'route_permit', 'बाटो इजाजतपत्र नवीकरण गर्ने व्यवस्था के छ?', 'What are the provisions for renewing a route permit?', 'Chapter 6, Section 83', 'ain_ch6_८३', ['ain_ch6_८४', 'ain_ch6_८६']),
(29, 'insurance', 'यात्रीको दुर्घटना बीमा गराउने दायित्व कसको हो?', 'Who is responsible for arranging passenger accident insurance?', 'Chapter 8, Section 150', 'ain_ch8_१५०', ['ain_ch8_१४९', 'ain_ch8_१५२']),
(30, 'penalty', 'सवारी दुर्घटनाबाट मानिसको मृत्यु भएमा हुने सजायको व्यवस्था के छ?', 'What penalties apply when a person dies in a vehicle accident?', 'Chapter 10, Section 161', 'ain_ch10_१६१', ['ain_ch10_१६२', 'ain_ch10_१६३'])
]

TEST_CASES = []
for row in _RAW_CASES:
    case_id, group, question_ne, question_en, clause, chunk_id, siblings = row
    item = {
        "id": case_id,
        "group": group,
        "question_ne": question_ne,
        "question_en": question_en,
        "expected_clause": clause,
        "expected_chunk_id": chunk_id,
    }
    if siblings:
        item["confusing_siblings"] = siblings
    TEST_CASES.append(item)


def evaluate(rows, top_k, test_cases):
    """Calculate Recall@K, MRR, and sibling-confusion rate."""
    reports = []
    hits = 0
    reciprocal_rank_sum = 0.0
    sibling_checks = 0
    sibling_confusions = 0

    for case in test_cases:
        results = rows.get(case["id"], [])[:top_k]
        retrieved_ids = [item["chunk_id"] for item in results]
        expected = case["expected_chunk_id"]
        rank = retrieved_ids.index(expected) + 1 if expected in retrieved_ids else None

        if rank is not None:
            hits += 1
            reciprocal_rank_sum += 1.0 / rank

        confusers = case.get("confusing_siblings", [])
        found_confusers = [cid for cid in confusers if cid in retrieved_ids]

        if confusers:
            sibling_checks += 1
            if found_confusers and (
                rank is None
                or min(retrieved_ids.index(cid) for cid in found_confusers) < rank
            ):
                sibling_confusions += 1

        reports.append({
            "id": case["id"],
            "group": case["group"],
            "question": case["question"],
            "expected_clause": case["expected_clause"],
            "expected_chunk_id": expected,
            "rank": rank,
            "hit_at_k": rank is not None,
            "top_results": results,
            "confusing_siblings_found": found_confusers,
        })

    total = len(test_cases)
    metrics = {
        f"Recall@{top_k}": hits / total if total else 0.0,
        "MRR": reciprocal_rank_sum / total if total else 0.0,
        "Sibling-confusion rate": (
            sibling_confusions / sibling_checks if sibling_checks else 0.0
        ),
    }
    return reports, metrics


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "ain_chunks"
MODEL_NAME = "BAAI/bge-m3"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate AIN retrieval with ChromaDB and BGE-M3."
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db-path", default=str(DB_PATH))
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument(
        "--language", choices=["ne", "en"], default="ne",
        help="Question language: ne (Nepali) or en (English)."
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional JSON report path. Defaults to a language-specific report."
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    active_cases = []
    for case in TEST_CASES:
        question = case.get(f"question_{args.language}")
        if not question:
            raise ValueError(
                f"Test case {case['id']} has no question_{args.language}."
            )
        active_cases.append({**case, "question": question})

    if len(active_cases) != 30:
        raise RuntimeError(f"Expected 30 test cases; found {len(active_cases)}.")

    output_path = (
        Path(args.output) if args.output
        else BASE_DIR / f"ain_chroma_report_{args.language}.json"
    )

    print("=" * 78)
    print("AIN — CHROMADB + BGE-M3 RETRIEVAL EVALUATION")
    print("=" * 78)
    print(f"Language: {args.language}")
    print(f"Test cases: {len(active_cases)}")
    print(f"Opening ChromaDB: {args.db_path}")

    # Read-only retrieval: this script does not add, update, or delete records.
    client = chromadb.PersistentClient(path=args.db_path)
    collection = client.get_collection(args.collection)
    collection_count = collection.count()

    print(f"Collection: {args.collection}")
    print(f"Stored records: {collection_count}")
    if collection_count == 0:
        raise RuntimeError("The selected ChromaDB collection is empty.")

    # Confirm that every expected ground-truth chunk is actually present
    # in this collection before running the evaluation.
    expected_ids = sorted({case["expected_chunk_id"] for case in active_cases})
    stored_expected = collection.get(ids=expected_ids, include=["metadatas"])
    stored_ids = set(stored_expected.get("ids") or [])
    missing_expected = [chunk_id for chunk_id in expected_ids if chunk_id not in stored_ids]
    if missing_expected:
        raise RuntimeError(
            "Some expected test chunks are missing from the selected collection: "
            + ", ".join(missing_expected)
            + "\nCheck that the correct ChromaDB folder and collection are selected."
        )
    print(f"Ground-truth chunk check: {len(expected_ids)}/{len(expected_ids)} found in collection")

    distance_metric = (collection.metadata or {}).get("hnsw:space", "l2")
    print(f"Distance metric: {distance_metric}")

    print(f"\nLoading embedding model: {args.model}")
    print("The first run may download model weights.")
    model = BGEM3FlagModel(args.model, use_fp16=False)

    question_texts = [case["question"] for case in active_cases]
    print(f"Embedding {len(question_texts)} questions...")
    encoded = model.encode(
        question_texts,
        batch_size=args.batch_size,
        max_length=8192,
    )
    vectors = encoded["dense_vecs"].tolist()

    effective_k = min(args.top_k, collection_count)
    print(f"Querying ChromaDB (top_k={effective_k})...")
    raw = collection.query(
        query_embeddings=vectors,
        n_results=effective_k,
        include=["documents", "metadatas", "distances"],
    )

    rows = {}
    detailed_by_id = {}

    for index, case in enumerate(active_cases):
        chroma_ids = raw["ids"][index]
        documents = (raw.get("documents") or [[]])[index] or []
        metadatas = (raw.get("metadatas") or [[]])[index] or []
        distances = (raw.get("distances") or [[]])[index] or []

        normalized = []
        detailed = []

        for position, chroma_id in enumerate(chroma_ids):
            metadata = (
                metadatas[position]
                if position < len(metadatas) and metadatas[position]
                else {}
            )
            document = (
                documents[position]
                if position < len(documents) and documents[position]
                else ""
            )
            distance = (
                distances[position] if position < len(distances) else None
            )
            chunk_id = str(metadata.get("chunk_id") or chroma_id)

            normalized.append({
                "chunk_id": chunk_id,
                "score": distance,
            })
            detailed.append({
                "rank": position + 1,
                "chroma_id": chroma_id,
                "chunk_id": chunk_id,
                "distance": distance,
                "title": metadata.get("title"),
                "chapter": metadata.get("chapter"),
                "clause_number": metadata.get("clause_number"),
                "subclause_number": metadata.get("subclause_number"),
                "subsubclause_number": metadata.get("subsubclause_number"),
                "summary": metadata.get("summary"),
                "content_preview": str(document)[:350],
            })

        rows[case["id"]] = normalized
        detailed_by_id[case["id"]] = detailed

    reports, metrics = evaluate(rows, effective_k, active_cases)
    for report in reports:
        report["retrieved_details"] = detailed_by_id.get(report["id"], [])

    print("\n" + "=" * 78)
    print("INDIVIDUAL TEST RESULTS")
    print("=" * 78)

    for report in reports:
        rank = report["rank"]
        status = f"FOUND at rank {rank}" if rank is not None else f"MISS in top {effective_k}"
        print(f"\nQ{report['id']:02d} [{report['group']}] {status}")
        print(f"Question: {report['question']}")
        print(
            f"Expected: {report['expected_chunk_id']} "
            f"| {report['expected_clause']}"
        )

        for result in report["retrieved_details"]:
            print(
                f"  {result['rank']}. {result['chunk_id']} "
                f"(distance={result['distance']}) "
                f"| ch={result['chapter']} "
                f"clause={result['clause_number']} "
                f"| {result['title']}"
            )

        if report["confusing_siblings_found"]:
            print("  Potential sibling confusion:", report["confusing_siblings_found"])

    print("\n" + "=" * 78)
    print("METRICS")
    print("=" * 78)
    for name, value in metrics.items():
        print(f"{name}: {value:.3f} ({value * 100:.1f}%)")

    print(
        "\nNote: Chroma returns distances, not universal similarity scores. "
        "Lower distance is better; interpretation depends on the collection metric."
    )
    print(
        "Ground-truth IDs are provisional. Verify clause mappings against the authoritative AIN master JSON and original PDF."
    )

    payload = {
        "database_path": str(Path(args.db_path).resolve()),
        "collection": args.collection,
        "collection_count": collection_count,
        "embedding_model": args.model,
        "distance_metric": distance_metric,
        "language": args.language,
        "test_case_count": len(active_cases),
        "top_k": effective_k,
        "metrics": metrics,
        "results": reports,
        "ground_truth_note": (
            "Expected IDs and clause mappings are provisional and should be verified against the authoritative AIN master JSON and original PDF."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nDetailed report saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
