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
(1,"parent","कर्मचारीहरूको जिम्मेवारी र कर्तव्य के के हुन्?","What are the responsibilities and duties of the employees?","Chapter 2, Clause 8","karya_ch2_८",[]),
(2,"parent","सवारी चालक अनुमतिपत्र जारी गर्ने, नवीकरण गर्ने र प्रतिलिपि दिने व्यवस्था के छ?","What are the provisions for issuing, renewing, and providing duplicate copies of driving licenses?","Chapter 5, Clause 14.5","karya_ch5_१४_५",[]),
(3,"parent","कार्यालयका अभिलेख तथा कागजात व्यवस्थापन कसरी गरिन्छ?","How are office records and documents managed?","Chapter 5, Clause 15","karya_ch5_१५",[]),
(4,"parent","विभागमा विभिन्न पदाधिकारीहरूको जिम्मेवारी कसरी बाँडिएको छ?","How are responsibilities distributed among the various officials in the Department?","Chapter 2, Clause 8","karya_ch2_८",[]),
(5,"child","महानिर्देशकको जिम्मेवारी के के हुन्?","What are the responsibilities of the Director General?","Clause 8.1","karya_ch2_८_१",[]),
(6,"child","जनशक्ति व्यवस्थापन शाखाका निर्देशकको जिम्मेवारी के हो?","What are the responsibilities of the Director of the Human Resource Management Section?","Clause 8.2","karya_ch2_८_२",[]),
(7,"child","सवारी दर्ता तथा परीक्षण व्यवस्थापन शाखाका निर्देशकको जिम्मेवारी के हो?","What are the responsibilities of the Director of the Vehicle Registration and Inspection Management Section?","Clause 8.3","karya_ch2_८_३",[]),
(8,"child","सवारी तथा सवारी चालक नियमन शाखाका निर्देशकको जिम्मेवारी के हो?","What are the responsibilities of the Director of the Vehicle and Driver Regulation Section?","Clause 8.4","karya_ch2_८_४",[]),
(9,"child","नयाँ सवारी चालक अनुमतिपत्र कसरी जारी गरिन्छ?","How is a new driving license issued?","Clause 14.5(क)","karya_ch5_१४_५_क",[]),
(10,"child","सवारी चालक अनुमतिपत्रमा नयाँ वर्ग थप गर्ने प्रक्रिया के हो?","What is the procedure for adding a new vehicle category to a driving license?","Clause 14.5(ख)","karya_ch5_१४_५_ख",[]),
(11,"child","सवारी चालक अनुमतिपत्र नवीकरण कसरी गरिन्छ?","How is a driving license renewed?","Clause 14.5(ग)","karya_ch5_१४_५_ग",[]),
(12,"child","सवारी चालक अनुमतिपत्रको प्रतिलिपि कसरी प्राप्त गर्न सकिन्छ?","How can a duplicate copy of a driving license be obtained?","Clause 14.5(ग) - verify exact provision","karya_ch5_१४_५_ग",[]),
(13,"nested","नयाँ सवारी दर्ता गर्ने प्रक्रिया के हो?","What is the procedure for registering a new vehicle?","Clause 14.1(क)","karya_ch5_१४_१_क",[]),
(14,"nested","सवारी नामसारी गर्ने प्रक्रिया के हो?","What is the procedure for transferring vehicle ownership?","Clause 14.1(ख)","karya_ch5_१४_१_ख",[]),
(15,"nested","सवारी दर्ता प्रमाणपत्र नवीकरण कसरी हुन्छ?","How is a vehicle registration certificate renewed?","Clause 14.1(ग)","karya_ch5_१४_१_ग",[]),
(16,"nested","सवारीको जाँचपास कसरी गरिन्छ?","How is a vehicle inspection or fitness test carried out?","Clause 14.2(क)","karya_ch5_१४_२_क",[]),
(17,"nested","नयाँ बाटो इजाजतपत्र जारी गर्ने प्रक्रिया के हो?","What is the procedure for issuing a new route permit?","Clause 14.4(क)","karya_ch5_१४_४_क",[]),
(18,"nested","चालक अनुमतिपत्र शाखाको फाँटवालाले कुन कागजातको जिम्मा लिनुपर्छ?","Which documents must the driving license section staff member be responsible for?","Clause 15.1(छ)","karya_ch5_१५_१_छ",[]),
(19,"sibling","नयाँ चालक अनुमतिपत्र जारी गर्ने प्रक्रिया के हो?","What is the process for issuing a new driving license?","Clause 14.5(क)","karya_ch5_१४_५_क",["karya_ch5_१४_५_ख","karya_ch5_१४_५_ग"]),
(20,"sibling","चालक अनुमतिपत्रमा अर्को वर्ग थप गर्ने प्रक्रिया के हो?","What is the process for adding another category to a driving license?","Clause 14.5(ख)","karya_ch5_१४_५_ख",["karya_ch5_१४_५_क","karya_ch5_१४_५_ग"]),
(21,"sibling","चालक अनुमतिपत्र नवीकरण गर्ने प्रक्रिया के हो?","What is the process for renewing a driving license?","Clause 14.5(ग)","karya_ch5_१४_५_ग",["karya_ch5_१४_५_क","karya_ch5_१४_५_ख"]),
(22,"sibling","नयाँ बाटो इजाजतपत्र कसरी जारी हुन्छ?","How is a new route permit issued?","Clause 14.4(क)","karya_ch5_१४_४_क",["karya_ch5_१४_५_क"]),
(23,"sibling","सवारी दर्ता प्रमाणपत्रको प्रतिलिपि कसरी लिने?","How can a duplicate vehicle registration certificate be obtained?","Clause 14.1(घ) - verify exact provision","karya_ch5_१४_१_घ",["karya_ch5_१४_५_ग"]),
(24,"records","कार्यालय प्रमुखको जिम्मामा रहने कागजात कुन कुन हुन्?","Which documents are kept under the responsibility of the office chief?","Clause 15.1(क)","karya_ch5_१५_१_क",[]),
(25,"records","चालक अनुमतिपत्र शाखाको अभिलेख कसले व्यवस्थापन गर्छ?","Who manages the records of the driving license section?","Clause 15.1(छ)","karya_ch5_१५_१_छ",[]),
(26,"records","कहिल्यै नधुल्याई सुरक्षित राख्नुपर्ने कागजात कुन हुन्?","Which documents must be preserved and must never be destroyed?","Clause 16.1","karya_ch5_१६_१",[]),
(27,"records","सरकारी कागजात कुन अवस्थामा धुल्याउन सकिन्छ?","Under what circumstances can government documents be destroyed?","Clause 16.2","karya_ch5_१६_२",[]),

(28,"chapter1","यो निर्देशिका कुन नामले चिनिन्छ र कहिलेदेखि लागू हुन्छ?","What is the name of this directive, and when does it come into effect?","Chapter 1, Clause 1","karya_ch1_१",[]),
(29,"chapter1","यो निर्देशिका कार्यान्वयन गर्ने निकायहरू कुन-कुन हुन्?","Which authorities are responsible for implementing this directive?","Chapter 1, Clause 2","karya_ch1_२",[]),
(30,"chapter1","निर्देशिकामा प्रयोग भएका प्राविधिक तथा कानुनी शब्दहरूको अर्थ कहाँबाट थाहा पाउन सकिन्छ?","Where can the meanings of technical and legal terms used in the directive be found?","Chapter 1, Clause 3","karya_ch1_३",[]),
(31,"chapter1","निर्देशिका कार्यान्वयन गर्दा कुनै व्यवस्था अस्पष्ट भएमा कसले व्याख्या गर्छ?","Who interprets the provisions when an ambiguity arises during implementation of the directive?","Chapter 1, Clause 4","karya_ch1_४",[]),
(32,"chapter1","निर्देशिकाको व्यवस्था ऐन वा नियमावलीसँग बाझिएमा कुन व्यवस्था लागू हुन्छ?","Which provision prevails if this directive conflicts with an Act or regulation?","Chapter 1, Clause 5","karya_ch1_५",[]),
(33,"child","विभागमा कार्यरत महानिर्देशकका मुख्य जिम्मेवारी के हुन्?","What are the main responsibilities of the Director General working in the Department?","Chapter 2, Clause 8.1","karya_ch2_८_१",[]),
(34,"child","जनशक्ति व्यवस्थापन शाखाका निर्देशकले कुन-कुन कामको जिम्मेवारी लिन्छन्?","What responsibilities does the Director of the Human Resource Management Section have?","Chapter 2, Clause 8.2","karya_ch2_८_२",[]),
(35,"child","सवारी दर्ता तथा परीक्षण व्यवस्थापन शाखाका निर्देशकको भूमिका के हो?","What are the responsibilities of the Director of the Vehicle Registration and Inspection Management Section?","Chapter 2, Clause 8.3","karya_ch2_८_३",[]),
(36,"child","सार्वजनिक सवारीको भाडादर समायोजन गर्नुपर्ने अवस्था आएमा विभागले के प्रक्रिया अपनाउँछ?","What procedure does the Department follow when public transport fares need to be adjusted?","Chapter 2, Clause 9.2","karya_ch2_९_२",[]),
(37,"child","नेपालमा आयात वा उत्पादन हुने सवारी साधनले प्रदूषण मापदण्ड पूरा गरेको प्रमाणपत्र कसरी प्राप्त गर्छ?","How can imported or locally manufactured vehicles obtain certification that they meet pollution standards?","Chapter 2, Clause 9.3","karya_ch2_९_३",[]),
(38,"child","सवारी साधन सडकमा चलाउन योग्य भएको प्रमाणपत्र कसरी जारी गरिन्छ?","How is a roadworthiness certificate issued for a vehicle?","Chapter 2, Clause 9.4","karya_ch2_९_४",[]),
(39,"child","फरक प्रकृतिको सवारी साधन दर्ता गर्न स्वीकृति दिने प्रक्रिया के हो?","What is the procedure for obtaining approval to register a vehicle of a different category or type?","Chapter 2, Clause 9.5","karya_ch2_९_५",[]),
(40,"child","सवारी चालक प्रशिक्षण केन्द्र सञ्चालन गर्न अनुमति कसरी प्राप्त गर्ने?","How can permission be obtained to operate a driving training center?","Chapter 2, Clause 9.9","karya_ch2_९_९",[]),
(41,"child","यातायात सेवा पञ्जीकरण भइसकेपछि त्यसको नवीकरण कसरी गरिन्छ?","How is a registered transport service renewed?","Chapter 2, Clause 9.8","karya_ch2_९_८",[]),
(42,"child","सवारी साधनको प्रदूषण परीक्षण गराउन के-कस्ता कुराहरू आवश्यक पर्छन्?","What requirements must be fulfilled to have a vehicle undergo a pollution test?","Chapter 3, Clause 11.3","karya_ch3_११_३",[]),
(43,"child","सार्वजनिक सवारीका लागि बाटो इजाजतपत्र प्राप्त गर्ने प्रक्रिया के हो?","What is the procedure for obtaining a route permit for a public vehicle?","Chapter 3, Clause 11.4","karya_ch3_११_४",[]),
(44,"child","सवारीको हालको बाटो परिवर्तन गर्न वा अर्को बाटो थप्न के आवश्यक पर्छ?","What is required to change an existing vehicle route or add another route?","Chapter 3, Clause 11.5","karya_ch3_११_५",[]),
(45,"child","बाटो इजाजतपत्र स्थगित गर्ने वा बाटो कट्टा गर्ने प्रक्रिया के हो?","What is the procedure for suspending or cancelling a route permit?","Chapter 3, Clause 11.6","karya_ch3_११_६",[]),
(46,"child","बाटो इजाजतपत्र अर्को व्यक्तिको नाममा नामसारी गर्न के गर्नुपर्छ?","What must be done to transfer a route permit to another person's name?","Chapter 3, Clause 11.7","karya_ch3_११_७",[]),
(47,"child","बाटो इजाजतपत्रको म्याद सकिएपछि नवीकरण गर्न कुन कागजात चाहिन्छ?","Which documents are required to renew an expired route permit?","Chapter 3, Clause 11.8","karya_ch3_११_८",[]),
(48,"child","सवारी दर्ता प्रमाणपत्र हराएमा त्यसको प्रतिलिपि लिन के प्रक्रिया अपनाउनुपर्छ?","What procedure must be followed to obtain a duplicate vehicle registration certificate if the original is lost?","Chapter 3, Clause 11.9","karya_ch3_११_९",[]),
(49,"child","सवारी दर्ता प्रमाणपत्र नवीकरणका लागि कार्यालयमा कुन कागजात पेस गर्नुपर्छ?","Which documents must be submitted to the office to renew a vehicle registration certificate?","Chapter 3, Clause 11.10","karya_ch3_११_१०",[]),
(50,"child","सवारी साधनको लगतकट्टा गर्न निवेदन दिँदा कुन प्रक्रिया अपनाउनुपर्छ?","What procedure must be followed when applying to remove a vehicle from the registration records?","Chapter 3, Clause 11.14","karya_ch3_११_१४",[]),
(51,"child","कुन उमेर वा शारीरिक अवस्थाका व्यक्तिले सवारी चालक अनुमतिपत्रका लागि आवेदन दिन अयोग्य हुन्छन्?","What age or physical conditions may make a person ineligible to apply for a driving license?","Chapter 4, Clause 12.2","karya_ch4_१२_२",[]),
(52,"child","नयाँ सवारी चालक अनुमतिपत्र लिन आवेदन दिँदा के-कस्ता कागजात पेस गर्नुपर्छ?","What documents must be submitted when applying for a new driving license?","Chapter 4, Clause 12.3","karya_ch4_१२_३",[]),
(53,"child","चालक अनुमतिपत्रको आवेदन स्वीकृत गर्नुअघि फाराम कसरी जाँच गरिन्छ?","How is a driving license application form checked before it is approved?","Chapter 4, Clause 12.4","karya_ch4_१२_४",[]),
(54,"child","नयाँ चालक अनुमतिपत्रका आवेदकको बायोमेट्रिक विवरण कहिले र कसरी सङ्कलन गरिन्छ?","When and how are biometric details collected from applicants for a new driving license?","Chapter 4, Clause 12.5","karya_ch4_१२_५",[]),
(55,"child","चालक अनुमतिपत्रको लिखित परीक्षा सञ्चालन गर्दा कुन-कुन व्यवस्था पालना गर्नुपर्छ?","What procedures must be followed when conducting the written driving license examination?","Chapter 4, Clause 12.9","karya_ch4_१२_९",[]),
(56,"child","चालक अनुमतिपत्रको लिखित परीक्षाको नतिजा कसरी प्रकाशित गरिन्छ?","How are the results of the written driving license examination published?","Chapter 4, Clause 12.12","karya_ch4_१२_१२",[]),
(57,"child","विदेशी नागरिकले प्राप्त गरेको चालक अनुमतिपत्र नेपालीकरण गर्न कुन कागजात आवश्यक पर्छ?","What documents are required to convert a driving license obtained by a foreign citizen into a Nepali driving license?","Chapter 4, Clause 12.18(2)","karya_ch4_१२_१८_२",[]),
(58,"child","यातायात व्यवस्था कार्यालयको प्रमुखले कार्यालय सञ्चालन र सेवा प्रवाहमा के-कस्ता जिम्मेवारी पूरा गर्नुपर्छ?","What responsibilities does the head of a Transport Management Office have in office administration and service delivery?","Chapter 5, Clause 13.1","karya_ch5_१३_१",[]),
(59,"child","सवारी दर्ता तथा नामसारी शाखामा काम गर्ने फाँटवालाको जिम्मेवारी के हो?","What are the responsibilities of the section staff member working in the vehicle registration and ownership transfer section?","Chapter 5, Clause 13.3","karya_ch5_१३_३",[]),
(60,"child","लेखा शाखाका कर्मचारीले राजस्व, नगद दाखिला र लेखा अभिलेखसम्बन्धी के काम गर्नुपर्छ?","What duties do accounting section staff perform regarding revenue, cash deposits, and accounting records?","Chapter 5, Clause 13.6","karya_ch5_१३_६",[]),
(61,"child","चालक अनुमतिपत्र शाखाको कम्प्युटर अपरेटरले कुन-कुन काम गर्नुपर्छ?","What duties must the computer operator in the driving license section perform?","Chapter 5, Clause 13.8","karya_ch5_१३_८",[]),
(62,"records","कार्यालय प्रमुखको जिम्मामा सुरक्षित राख्नुपर्ने कागजात तथा अभिलेख कुन-कुन हुन्?","Which documents and records must be kept under the responsibility of the office chief?","Chapter 5, Clause 15.1(क)","karya_ch5_१५_१_क",[]),
(63,"records","कुन सरकारी कागजातहरू कहिल्यै नष्ट नगरी सुरक्षित राख्नुपर्छ?","Which government documents must be preserved permanently and must never be destroyed?","Chapter 5, Clause 16.1","karya_ch5_१६_१",[]),
(64,"records","सरकारी कागजात धुल्याउनुअघि कुन प्रक्रिया पूरा गर्नुपर्छ?","What procedure must be completed before government documents can be destroyed?","Chapter 5, Clause 16.2","karya_ch5_१६_२",[]),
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
COLLECTION_NAME = "nirdeshika_chunks"
MODEL_NAME = "BAAI/bge-m3"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate KARYABIDHI retrieval with ChromaDB and BGE-M3."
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

    if len(active_cases) != 64:
        raise RuntimeError(f"Expected 64 test cases; found {len(active_cases)}.")

    output_path = (
        Path(args.output) if args.output
        else BASE_DIR / f"karyabidhi_chroma_report_{args.language}.json"
    )

    print("=" * 78)
    print("KARYABIDHI — CHROMADB + BGE-M3 RETRIEVAL EVALUATION")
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
        "Ground-truth IDs are provisional. Verify clause mappings against "
        "the authoritative KARYABIDHI master JSON and original PDF."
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
            "Expected IDs and clause mappings are provisional and should be "
            "verified against the authoritative KARYABIDHI master JSON and PDF."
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
