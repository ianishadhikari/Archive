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
(1, 'front_matter', 'यस नियमावलीको नाम के हो र यो कहिलेदेखि लागू हुन्छ?', 'What is the name of these Regulations, and when do they come into force?', 'Chapter 1, Rule 1', 'niyama_ch1_१', []),
(2, 'definitions', "यस नियमावलीमा 'ऐन' भन्नाले कुन ऐनलाई जनाउँछ?", "Which Act does the term 'Act' refer to in these Regulations?", 'Chapter 1, Rule 2', 'niyama_ch1_२', []),
(3, 'registration', 'विदेशबाट आयात गरिएको सवारीको प्रवेश दर्ता कसरी गरिन्छ?', 'How is an imported vehicle registered upon entry?', 'Chapter 2, Rule 3', 'niyama_ch2_३', ['niyama_ch2_४', 'niyama_ch2_५']),
(4, 'registration', 'सवारी दर्ता गराउँदा कुन कागजात र दस्तुर आवश्यक पर्छ?', 'What documents and fees are required when registering a vehicle?', 'Chapter 2, Rule 4', 'niyama_ch2_४', ['niyama_ch2_३', 'niyama_ch2_५']),
(5, 'registration', 'सवारीको अस्थायी दर्ताका लागि के प्रक्रिया अपनाउनुपर्छ?', 'What procedure must be followed for temporary vehicle registration?', 'Chapter 2, Rule 5', 'niyama_ch2_५', ['niyama_ch2_४', 'niyama_ch2_६']),
(6, 'registration', 'एक क्षेत्रमा दर्ता भएको सवारी अर्को क्षेत्रमा सार्दा सरुवा दर्ता कसरी गरिन्छ?', 'How is vehicle registration transferred from one area to another?', 'Chapter 2, Rule 6', 'niyama_ch2_६', ['niyama_ch2_९', 'niyama_ch2_१०']),
(7, 'registration', 'सवारी दर्ताको प्रमाणपत्र नवीकरण गर्न के गर्नुपर्छ?', 'What must be done to renew a vehicle registration certificate?', 'Chapter 2, Rule 8', 'niyama_ch2_८', ['niyama_ch2_९', 'niyama_ch2_१४']),
(8, 'registration', 'सवारीको नामसारी गर्ने प्रक्रिया के हो?', 'What is the procedure for transferring vehicle ownership?', 'Chapter 2, Rule 9', 'niyama_ch2_९', ['niyama_ch2_१०', 'niyama_ch2_११']),
(9, 'registration', 'सवारी धनीको मृत्यु भएको अवस्थामा सवारीको नामसारी कसरी हुन्छ?', 'How is vehicle ownership transferred when the vehicle owner has died?', 'Chapter 2, Rule 10', 'niyama_ch2_१०', ['niyama_ch2_९', 'niyama_ch2_११']),
(10, 'registration', 'कुन अवस्थामा सवारीको नामसारी गर्न पाइँदैन?', 'Under what circumstances is vehicle ownership transfer not permitted?', 'Chapter 2, Rule 11', 'niyama_ch2_११', ['niyama_ch2_९', 'niyama_ch2_१०']),
(11, 'vehicle_classification', 'यात्रीवाहक सवारीको वर्गीकरण, स्तर तथा क्षमता कसरी निर्धारण हुन्छ?', 'How are the classification, standards, and capacity of passenger vehicles determined?', 'Chapter 3, Rule 15', 'niyama_ch3_१५', ['niyama_ch3_१६', 'niyama_ch3_१७']),
(12, 'vehicle_classification', 'मालवाहक सवारीको वर्गीकरण तथा क्षमता सम्बन्धी व्यवस्था के छ?', 'What provisions govern the classification and capacity of goods vehicles?', 'Chapter 3, Rule 16', 'niyama_ch3_१६', ['niyama_ch3_१५', 'niyama_ch3_१७']),
(13, 'vehicle_classification', 'पर्यटक सवारीसम्बन्धी व्यवस्था के छ?', 'What provisions apply to tourist vehicles?', 'Chapter 3, Rule 19', 'niyama_ch3_१९', ['niyama_ch3_१५', 'niyama_ch3_१८_क']),
(14, 'bus_service', 'सिधै (डाइरेक्ट) बस सेवाको मापदण्ड के हो?', 'What standards apply to direct bus service?', 'Chapter 3, Rule 18(क)', 'niyama_ch3_१८_क', ['niyama_ch3_१८_ख', 'niyama_ch3_१८_ग']),
(15, 'bus_service', 'द्रुत (एक्सप्रेस) बस सेवाको व्यवस्था के छ?', 'What provisions apply to express bus service?', 'Chapter 3, Rule 18(ख)', 'niyama_ch3_१८_ख', ['niyama_ch3_१८_क', 'niyama_ch3_१८_ग']),
(16, 'driver_licence', 'चालक अनुमतिपत्रका लागि दरखास्त दिँदा के आवश्यक हुन्छ?', 'What is required when applying for a driving licence?', 'Chapter 4, Rule 20', 'niyama_ch4_२०', ['niyama_ch4_२०क', 'niyama_ch4_२०ख']),
(17, 'driver_licence', 'चालक अनुमतिपत्र विद्युतीय परिचयपत्रको रूपमा दिनुपर्ने व्यवस्था के छ?', 'What provision requires a driving licence to be issued as an electronic identity card?', 'Chapter 4, Rule 20क', 'niyama_ch4_२०क', ['niyama_ch4_२०', 'niyama_ch4_२०ख']),
(18, 'driver_licence', 'चालक अनुमतिपत्रका लागि कस्ता किसिमका परीक्षा हुन्छन्?', 'What types of examinations are conducted for a driving licence?', 'Chapter 4, Rule 20ख', 'niyama_ch4_२०ख', ['niyama_ch4_२०', 'niyama_ch4_२१']),
(19, 'driver_licence', 'चालक अनुमतिपत्र नवीकरण गर्ने प्रक्रिया के हो?', 'What is the procedure for renewing a driving licence?', 'Chapter 4, Rule 23', 'niyama_ch4_२३', ['niyama_ch4_२४', 'niyama_ch4_२३क']),
(20, 'driver_licence', 'चालक अनुमतिपत्रको प्रतिलिपि कसरी प्राप्त गर्न सकिन्छ?', 'How can a duplicate driving licence be obtained?', 'Chapter 4, Rule 24', 'niyama_ch4_२४', ['niyama_ch4_२३', 'niyama_ch4_२५']),
(21, 'conductor_licence', 'परिचालक अनुमतिपत्रका लागि दरखास्त कसरी दिनुपर्छ?', "How must a person apply for a conductor's licence?", 'Chapter 5, Rule 26', 'niyama_ch5_२६', ['niyama_ch5_२७', 'niyama_ch5_२८']),
(22, 'route_permit', 'बाटो इजाजतपत्रका लागि दरखास्त दिने प्रक्रिया के हो?', 'What is the application procedure for a route permit?', 'Chapter 6, Rule 30', 'niyama_ch6_३०', ['niyama_ch6_३१', 'niyama_ch6_३२']),
(23, 'route_permit', 'बाटो परिवर्तन गर्न के प्रक्रिया अपनाउनुपर्छ?', 'What procedure must be followed to change a route?', 'Chapter 6, Rule 31', 'niyama_ch6_३१', ['niyama_ch6_३०', 'niyama_ch6_३२']),
(24, 'route_permit', 'पटके बाटो इजाजतपत्र कहिले र कसरी दिइन्छ?', 'When and how is a one-time route permit issued?', 'Chapter 6, Rule 32', 'niyama_ch6_३२', ['niyama_ch6_३०', 'niyama_ch6_३१']),
(25, 'route_permit', 'बाटो इजाजतपत्र नवीकरण कसरी गरिन्छ?', 'How is a route permit renewed?', 'Chapter 6, Rule 34', 'niyama_ch6_३४', ['niyama_ch6_३५', 'niyama_ch6_३६']),
(26, 'fitness_test', 'जाँचपास प्रमाणपत्र प्राप्त गर्न दरखास्त कसरी दिनुपर्छ?', 'How must an application for a vehicle fitness certificate be submitted?', 'Chapter 6, Rule 39', 'niyama_ch6_३९', ['niyama_ch6_४०', 'niyama_ch6_४१']),
(27, 'transport_service', 'यातायात सेवाको नाम पञ्जीकृत गर्न कुन कागजात आवश्यक पर्छ?', 'What documents are required to register the name of a transport service?', 'Chapter 6, Rule 44', 'niyama_ch6_४४', ['niyama_ch6_४५', 'niyama_ch6_४६']),
(28, 'insurance', 'यातायात सेवामा काम गर्ने कर्मचारीको बीमा कसरी गराउनुपर्छ?', 'How must employees working in a transport service be insured?', 'Chapter 7, Rule 52', 'niyama_ch7_५२', ['niyama_ch7_५३', 'niyama_ch7_५५']),
(29, 'insurance', 'यात्रीको दुर्घटना बीमासम्बन्धी व्यवस्था के छ?', 'What provisions govern passenger accident insurance?', 'Chapter 7, Rule 53', 'niyama_ch7_५३', ['niyama_ch7_५२', 'niyama_ch7_५५']),
(30, 'driver_conductor_duties', 'चालक र परिचालकको काम तथा कर्तव्य के के हुन्?', 'What are the duties and responsibilities of drivers and conductors?', 'Chapter 9, Rule 58', 'niyama_ch9_५८', ['niyama_ch9_५८_क', 'niyama_ch9_५८_ख'])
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
COLLECTION_NAME = "niyam_chunks"
MODEL_NAME = "BAAI/bge-m3"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate NIYAMAWALI retrieval with ChromaDB and BGE-M3."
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
        else BASE_DIR / f"niyamawali_chroma_report_{args.language}.json"
    )

    print("=" * 78)
    print("NIYAMAWALI — CHROMADB + BGE-M3 RETRIEVAL EVALUATION")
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
        "Ground-truth IDs are provisional. Verify clause mappings against the authoritative NIYAMAWALI master JSON and original PDF."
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
            "Expected IDs and clause mappings are provisional and should be verified against the authoritative NIYAMAWALI master JSON and original PDF."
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
