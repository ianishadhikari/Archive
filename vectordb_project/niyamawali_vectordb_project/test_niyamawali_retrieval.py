#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NIYAMAWALI (2054) retrieval evaluator — 100 bilingual cases / 200 actual queries.
Expanded from this project's 30-case evaluator using the Karyabidhi pattern.
Covers all 83 supplied source chunks, including targeted paraphrases
and multi-evidence questions. No database rebuild or writes to the collection.

Run from the existing niyamawali_vectordb_project folder:
    python test_niyamawali_retrieval.py --validate-only
    python test_niyamawali_retrieval.py
    python test_niyamawali_retrieval.py --language ne
    python test_niyamawali_retrieval.py --language en --top-k 10
    python test_niyamawali_retrieval.py --language both --top-k 10 --quiet

Requires the project requirements for actual retrieval (chromadb and FlagEmbedding).
The --validate-only audit uses only Python's standard library.
Do not equate exact-ID retrieval performance with legal answer correctness.
"""

DOCUMENT_NAME = 'NIYAMAWALI (2054)'
REPORT_PREFIX = 'niyamawali'
COLLECTION_NAME = 'niyam_chunks'

# Each row: ID, topic, question type, Nepali question, English question,
# expected clause labels, all required chunk IDs, potential confusing IDs.
# Existing cases 1–30 retained (ambiguous wording/labels corrected where needed).
# Questions and IDs are static: no generation from titles at evaluation time.
_RAW_CASES = [
    (1, 'intro_definitions', 'direct', 'यस नियमावलीको नाम के हो र यो कहिलेदेखि लागू हुन्छ?', 'What is the name of these Regulations, and when do they come into force?', ['Chapter 1, Rule 1'], ['niyama_ch1_१'], []),
    (2, 'intro_definitions', 'direct', "यस नियमावलीमा 'ऐन' भन्नाले कुन ऐनलाई जनाउँछ?", "Which Act does the term 'Act' refer to in these Regulations?", ['Chapter 1, Rule 2'], ['niyama_ch1_२'], []),
    (3, 'vehicle_registration', 'direct', 'विदेशबाट आयात गरिएको सवारीको प्रवेश दर्ता कसरी गरिन्छ?', 'How is an imported vehicle registered upon entry?', ['Chapter 2, Rule 3'], ['niyama_ch2_३'], ['niyama_ch2_४', 'niyama_ch2_५']),
    (4, 'vehicle_registration', 'direct', 'सवारी दर्ता गराउँदा कुन कागजात र दस्तुर आवश्यक पर्छ?', 'What documents and fees are required when registering a vehicle?', ['Chapter 2, Rule 4'], ['niyama_ch2_४'], ['niyama_ch2_३', 'niyama_ch2_५']),
    (5, 'vehicle_registration', 'direct', 'सवारीको अस्थायी दर्ताका लागि के प्रक्रिया अपनाउनुपर्छ?', 'What procedure must be followed for temporary vehicle registration?', ['Chapter 2, Rule 5'], ['niyama_ch2_५'], ['niyama_ch2_४', 'niyama_ch2_६']),
    (6, 'vehicle_registration', 'direct', 'एक क्षेत्रमा दर्ता भएको सवारी अर्को क्षेत्रमा सार्दा सरुवा दर्ता कसरी गरिन्छ?', 'How is vehicle registration transferred from one area to another?', ['Chapter 2, Rule 6'], ['niyama_ch2_६'], ['niyama_ch2_९', 'niyama_ch2_१०']),
    (7, 'vehicle_registration', 'direct', 'सवारी दर्ताको प्रमाणपत्र नवीकरण गर्न के गर्नुपर्छ?', 'What must be done to renew a vehicle registration certificate?', ['Chapter 2, Rule 8'], ['niyama_ch2_८'], ['niyama_ch2_९', 'niyama_ch2_१४']),
    (8, 'vehicle_registration', 'direct', 'सवारीको नामसारी गर्ने प्रक्रिया के हो?', 'What is the procedure for transferring vehicle ownership?', ['Chapter 2, Rule 9'], ['niyama_ch2_९'], ['niyama_ch2_१०', 'niyama_ch2_११']),
    (9, 'vehicle_registration', 'direct', 'सवारी धनीको मृत्यु भएको अवस्थामा सवारीको नामसारी कसरी हुन्छ?', 'How is vehicle ownership transferred when the vehicle owner has died?', ['Chapter 2, Rule 10'], ['niyama_ch2_१०'], ['niyama_ch2_९', 'niyama_ch2_११']),
    (10, 'vehicle_registration', 'direct', 'कुन अवस्थामा सवारीको नामसारी गर्न पाइँदैन?', 'Under what circumstances is vehicle ownership transfer not permitted?', ['Chapter 2, Rule 11'], ['niyama_ch2_११'], ['niyama_ch2_९', 'niyama_ch2_१०']),
    (11, 'vehicle_standards', 'direct', 'यात्रीवाहक सवारीको वर्गीकरण, स्तर तथा क्षमता कसरी निर्धारण हुन्छ?', 'How are the classification, standards, and capacity of passenger vehicles determined?', ['Chapter 3, Rule 15'], ['niyama_ch3_१५'], ['niyama_ch3_१६', 'niyama_ch3_१७']),
    (12, 'vehicle_standards', 'direct', 'मालवाहक सवारीको वर्गीकरण तथा क्षमता सम्बन्धी व्यवस्था के छ?', 'What provisions govern the classification and capacity of goods vehicles?', ['Chapter 3, Rule 16'], ['niyama_ch3_१६'], ['niyama_ch3_१५', 'niyama_ch3_१७']),
    (13, 'vehicle_standards', 'direct', 'पर्यटक सवारीसम्बन्धी व्यवस्था के छ?', 'What provisions apply to tourist vehicles?', ['Chapter 3, Rule 19'], ['niyama_ch3_१९'], ['niyama_ch3_१५', 'niyama_ch3_१८_क']),
    (14, 'bus_service_and_speed', 'direct', 'सिधै (डाइरेक्ट) बस सेवाको मापदण्ड के हो?', 'What standards apply to direct bus service?', ['Chapter 3, Rule 18(क)'], ['niyama_ch3_१८_क'], ['niyama_ch3_१८_ख', 'niyama_ch3_१८_ग']),
    (15, 'bus_service_and_speed', 'direct', 'द्रुत (एक्सप्रेस) बस सेवाको व्यवस्था के छ?', 'What provisions apply to express bus service?', ['Chapter 3, Rule 18(ख)'], ['niyama_ch3_१८_ख'], ['niyama_ch3_१८_क', 'niyama_ch3_१८_ग']),
    (16, 'driver_licence', 'direct', 'चालक अनुमतिपत्रका लागि दरखास्त दिँदा के आवश्यक हुन्छ?', 'What is required when applying for a driving licence?', ['Chapter 4, Rule 20'], ['niyama_ch4_२०'], ['niyama_ch4_२०क', 'niyama_ch4_२०ख']),
    (17, 'driver_licence', 'direct', 'चालक अनुमतिपत्र विद्युतीय परिचयपत्रको रूपमा दिनुपर्ने व्यवस्था के छ?', 'What provision requires a driving licence to be issued as an electronic identity card?', ['Chapter 4, Rule 20क'], ['niyama_ch4_२०क'], ['niyama_ch4_२०', 'niyama_ch4_२०ख']),
    (18, 'driver_licence', 'direct', 'चालक अनुमतिपत्रका लागि कस्ता किसिमका परीक्षा हुन्छन्?', 'What types of examinations are conducted for a driving licence?', ['Chapter 4, Rule 20ख'], ['niyama_ch4_२०ख'], ['niyama_ch4_२०', 'niyama_ch4_२१']),
    (19, 'driver_licence', 'direct', 'चालक अनुमतिपत्र नवीकरण गर्ने प्रक्रिया के हो?', 'What is the procedure for renewing a driving licence?', ['Chapter 4, Rule 23'], ['niyama_ch4_२३'], ['niyama_ch4_२४', 'niyama_ch4_२३क']),
    (20, 'driver_licence', 'direct', 'चालक अनुमतिपत्रको प्रतिलिपि कसरी प्राप्त गर्न सकिन्छ?', 'How can a duplicate driving licence be obtained?', ['Chapter 4, Rule 24'], ['niyama_ch4_२४'], ['niyama_ch4_२३', 'niyama_ch4_२५']),
    (21, 'conductor_licence', 'direct', 'परिचालक अनुमतिपत्रका लागि दरखास्त कसरी दिनुपर्छ?', "How must a person apply for a conductor's licence?", ['Chapter 5, Rule 26'], ['niyama_ch5_२६'], ['niyama_ch5_२७', 'niyama_ch5_२८']),
    (22, 'route_permit', 'direct', 'बाटो इजाजतपत्रका लागि दरखास्त दिने प्रक्रिया के हो?', 'What is the application procedure for a route permit?', ['Chapter 6, Rule 30'], ['niyama_ch6_३०'], ['niyama_ch6_३१', 'niyama_ch6_३२']),
    (23, 'route_permit', 'direct', 'बाटो परिवर्तन गर्न के प्रक्रिया अपनाउनुपर्छ?', 'What procedure must be followed to change a route?', ['Chapter 6, Rule 31'], ['niyama_ch6_३१'], ['niyama_ch6_३०', 'niyama_ch6_३२']),
    (24, 'route_permit', 'direct', 'पटके बाटो इजाजतपत्र लिन कार्यालयमा कसरी दरखास्त दिने र इजाजत कसरी जारी हुन्छ?', 'How does an operator apply for a one-time route permit and how does the office issue it?', ['Chapter 6, Rule 32'], ['niyama_ch6_३२'], ['niyama_ch6_३०', 'niyama_ch6_३१']),
    (25, 'route_permit', 'direct', 'बाटो इजाजतपत्र नवीकरण कसरी गरिन्छ?', 'How is a route permit renewed?', ['Chapter 6, Rule 34'], ['niyama_ch6_३४'], ['niyama_ch6_३५', 'niyama_ch6_३६']),
    (26, 'fitness_test', 'direct', 'जाँचपास प्रमाणपत्र प्राप्त गर्न दरखास्त कसरी दिनुपर्छ?', 'How must an application for a vehicle fitness certificate be submitted?', ['Chapter 6, Rule 39'], ['niyama_ch6_३९'], ['niyama_ch6_४०', 'niyama_ch6_४१']),
    (27, 'transport_service', 'direct', 'यातायात सेवाको नाम पञ्जीकृत गर्न कुन कागजात आवश्यक पर्छ?', 'What documents are required to register the name of a transport service?', ['Chapter 6, Rule 44'], ['niyama_ch6_४४'], ['niyama_ch6_४५', 'niyama_ch6_४६']),
    (28, 'insurance', 'direct', 'यातायात सेवामा काम गर्ने कर्मचारीको बीमा कसरी गराउनुपर्छ?', 'How must employees working in a transport service be insured?', ['Chapter 7, Rule 52'], ['niyama_ch7_५२'], ['niyama_ch7_५३', 'niyama_ch7_५५']),
    (29, 'insurance', 'direct', 'यात्रीको दुर्घटना बीमासम्बन्धी व्यवस्था के छ?', 'What provisions govern passenger accident insurance?', ['Chapter 7, Rule 53'], ['niyama_ch7_५३'], ['niyama_ch7_५२', 'niyama_ch7_५५']),
    (30, 'multi_evidence', 'multi_evidence', 'यातायात सेवामा काम गर्ने चालक र परिचालक दुवैका छुट्टाछुट्टै काम तथा कर्तव्य के के हुन्?', 'What are the separate substantive duties of both drivers and conductors working in transport services?', ['Chapter 9, Rule 58(क)', 'Chapter 9, Rule 58(ख)'], ['niyama_ch9_५८_क', 'niyama_ch9_५८_ख'], []),
    (31, 'vehicle_registration', 'direct', 'विदेशमा दर्ता भएको गाडी नेपालमा चलाउन अनुमति लिन कुन कार्यालयमा निवेदन दिने?', 'How do I apply for permission to drive a foreign-registered vehicle in Nepal?', ['Chapter 2, Rule 7'], ['niyama_ch2_७'], ['niyama_ch2_३', 'niyama_ch2_४']),
    (32, 'vehicle_registration', 'direct', 'गाडीको रङ, इन्जिन, चेसिस वा सिट सङ्ख्या फेर्नुअघि कसरी स्वीकृति लिने?', "How can prior approval be obtained to change a vehicle's colour, engine, chassis or seat count?", ['Chapter 2, Rule 12'], ['niyama_ch2_१२'], ['niyama_ch2_१२क', 'niyama_ch2_१३']),
    (33, 'vehicle_registration', 'direct', 'सवारी दर्ताको प्रमाणपत्र निलम्बन गर्न सकिने उल्लङ्घनहरू के हुन्?', 'Which violations can lead to suspension of a vehicle registration certificate?', ['Chapter 2, Rule 12क'], ['niyama_ch2_१२क'], ['niyama_ch2_१३', 'niyama_ch4_२३क']),
    (34, 'vehicle_registration', 'direct', 'सवारीको दर्ता प्रमाणपत्र खारेज गरी लगत कट्टा गर्न के गर्नुपर्छ?', "How can a vehicle's registration certificate be cancelled and its registration record removed?", ['Chapter 2, Rule 13'], ['niyama_ch2_१३'], ['niyama_ch2_१२क', 'niyama_ch2_१४']),
    (35, 'vehicle_registration', 'direct', 'ब्लुबुक हराएमा दर्ता प्रमाणपत्रको प्रतिलिपि लिन के निवेदन र दस्तुर चाहिन्छ?', 'How can I apply for a replacement vehicle registration document if my bluebook is lost?', ['Chapter 2, Rule 14'], ['niyama_ch2_१४'], ['niyama_ch4_२४', 'niyama_ch5_२९']),
    (36, 'vehicle_standards', 'direct', 'डोजर, क्रेन र दमकलजस्ता अन्य सवारीको वर्गीकरण र भारवहन क्षमता कसरी निर्धारण हुन्छ?', 'How are vehicles such as bulldozers, cranes and fire engines classified and their capacities determined?', ['Chapter 3, Rule 17'], ['niyama_ch3_१७'], ['niyama_ch3_१५', 'niyama_ch3_१६']),
    (37, 'bus_service_and_speed', 'split_rule', 'लामो दूरीका यात्रीवाहक बसको सञ्चालन अवधि र थप सञ्चालन अनुमति सम्बन्धी व्यवस्था के हो?', 'What rules govern operating life and extensions for long-distance passenger buses?', ['Chapter 3, Rule 18 (part 1)'], ['niyama_ch3_१८_part_1'], ['niyama_ch3_१८_part_2', 'niyama_ch3_१८_क']),
    (38, 'bus_service_and_speed', 'split_rule', 'बाक्लो बस्तीमा सवारीको अधिकतम गति र सडकमा राखिएको गति सङ्केतको प्राथमिकता के हो?', 'What speed limit applies in densely populated areas and what priority do posted speed signs have?', ['Chapter 3, Rule 18 (part 2)'], ['niyama_ch3_१८_part_2'], ['niyama_ch3_१८_part_1', 'niyama_ch10_६०']),
    (39, 'bus_service_and_speed', 'child', 'साधारण लोकल बसमा सिट, भित्री उचाइ र आपतकालीन निकासको न्यूनतम मापदण्ड के हो?', 'What minimum seating, interior height and emergency exit standards apply to ordinary local buses?', ['Chapter 3, Rule 18(ग)'], ['niyama_ch3_१८_ग'], ['niyama_ch3_१८_क', 'niyama_ch3_१८_ख', 'niyama_ch3_१८_घ']),
    (40, 'bus_service_and_speed', 'child', 'मिनिबसका लागि सिटको सङ्ख्या, लेग स्पेस र भित्री उचाइको मापदण्ड के हो?', 'What standards apply to seat count, legroom and interior height in minibuses?', ['Chapter 3, Rule 18(घ)'], ['niyama_ch3_१८_घ'], ['niyama_ch3_१८_ग', 'niyama_ch3_१८_ङ']),
    (41, 'bus_service_and_speed', 'child', 'माइक्रोबसमा कति सिट हुनुपर्छ र सिट कुन दिशामा फर्किएको हुनुपर्छ?', 'How many seats must a microbus have and in which direction must they face?', ['Chapter 3, Rule 18(ङ)'], ['niyama_ch3_१८_ङ'], ['niyama_ch3_१८_घ', 'niyama_ch3_१८_ग']),
    (42, 'driver_licence', 'direct', 'कार्यालयले जारी भएका चालक अनुमतिपत्रको लगत कुन दर्ता किताबमा राख्नुपर्छ?', 'What register must the office maintain for issued driving licences?', ['Chapter 4, Rule 21'], ['niyama_ch4_२१'], ['niyama_ch5_२७', 'niyama_ch4_२०']),
    (43, 'driver_licence', 'direct', 'हालको चालक अनुमतिपत्रमा नयाँ सवारी वर्ग थप्न कुन प्रक्रिया र परीक्षण आवश्यक हुन्छ?', 'What procedure and test are required to add a vehicle class to an existing driving licence?', ['Chapter 4, Rule 22'], ['niyama_ch4_२२'], ['niyama_ch4_२०', 'niyama_ch4_२३']),
    (44, 'driver_licence', 'direct', 'कस्ता नियम उल्लङ्घनमा चालक अनुमतिपत्र निलम्बन गर्न सकिन्छ?', 'What offences can lead to the suspension of a driving licence?', ['Chapter 4, Rule 23क'], ['niyama_ch4_२३क'], ['niyama_ch2_१२क', 'niyama_ch6_३५क']),
    (45, 'driver_licence', 'direct', 'लाइसेन्स भएको व्यक्तिको मृत्यु भए नजिकको नातेदारले कार्यालयलाई कहिले जानकारी दिनुपर्छ?', "When must a close relative notify the office of a licensed driver's death?", ['Chapter 4, Rule 25'], ['niyama_ch4_२५'], ['niyama_ch2_१०', 'niyama_ch4_२१']),
    (46, 'conductor_licence', 'direct', 'परिचालकलाई दिइएका अनुमतिपत्रको अभिलेख कार्यालयले कसरी राख्छ?', "How must the office maintain records of conductor's licences it has issued?", ['Chapter 5, Rule 27'], ['niyama_ch5_२७'], ['niyama_ch4_२१', 'niyama_ch5_२६']),
    (47, 'conductor_licence', 'direct', 'परिचालक अनुमतिपत्र नवीकरण गर्दा दस्तुर र स्वास्थ्य प्रमाणपत्र चाहिन्छ?', "Are a fee and medical certificate required to renew a conductor's licence?", ['Chapter 5, Rule 28'], ['niyama_ch5_२८'], ['niyama_ch4_२३', 'niyama_ch5_२९']),
    (48, 'conductor_licence', 'direct', 'परिचालकको अनुमतिपत्र हराएमा प्रतिलिपि लिन के गर्नुपर्छ?', "What must be done to obtain a replacement for a lost conductor's licence?", ['Chapter 5, Rule 29'], ['niyama_ch5_२९'], ['niyama_ch4_२४', 'niyama_ch5_२८']),
    (49, 'route_permit', 'direct', 'बाटो इजाजतपत्रका लागि यात्रीवाहक सवारीको आकार र स्तर कसले तोक्छ?', 'Who prescribes the size and standard of passenger vehicles for route permits?', ['Chapter 6, Rule 32क'], ['niyama_ch6_३२क'], ['niyama_ch6_३२', 'niyama_ch6_३३']),
    (50, 'route_permit', 'direct', 'मध्यम र लामो बाटोमा चल्ने सार्वजनिक सवारीको स्तर कसरी तोकिन्छ?', 'How are the operating standards prescribed for public vehicles on medium and long routes?', ['Chapter 6, Rule 33'], ['niyama_ch6_३३'], ['niyama_ch6_३२क', 'niyama_ch3_१८_part_1']),
    (51, 'route_permit', 'direct', 'गाडी चल्न नसके बाटो इजाजतपत्र स्थगित गर्न कहाँ र कसरी दरखास्त दिने?', 'Where and how does an operator apply to suspend a route permit when the vehicle cannot operate?', ['Chapter 6, Rule 35'], ['niyama_ch6_३५'], ['niyama_ch6_३५क', 'niyama_ch6_४१']),
    (52, 'route_permit', 'direct', 'बसले क्षमताभन्दा बढी यात्रु बोकेमा बाटो इजाजतपत्र निलम्बन गर्ने व्यवस्था के हो?', 'What rule permits suspension of a route permit for carrying passengers beyond capacity?', ['Chapter 6, Rule 35क'], ['niyama_ch6_३५क'], ['niyama_ch6_३५', 'niyama_ch4_२३क']),
    (53, 'route_permit', 'direct', 'सवारी बिक्री भएपछि त्यसको बाटो इजाजतपत्र पनि नयाँ धनीलाई कसरी नामसारी गर्न सकिन्छ?', 'After a vehicle is sold, how can its route permit be transferred to the new owner?', ['Chapter 6, Rule 36'], ['niyama_ch6_३६'], ['niyama_ch2_९', 'niyama_ch6_४७']),
    (54, 'route_permit', 'direct', 'बाटो इजाजतपत्र जारी, नवीकरण, नामसारी र स्थगनको विवरण कुन किताबमा राखिन्छ?', 'What register records the issue, renewal, transfer and suspension of route permits?', ['Chapter 6, Rule 37'], ['niyama_ch6_३७'], ['niyama_ch4_२१', 'niyama_ch6_४३']),
    (55, 'route_permit', 'direct', 'हराएको बाटो इजाजतपत्रको प्रतिलिपि जारी भएपछि कसलाई सूचना दिनुपर्छ?', 'Who must be notified after a duplicate of a lost route permit is issued?', ['Chapter 6, Rule 38'], ['niyama_ch6_३८'], ['niyama_ch2_१४', 'niyama_ch6_४२']),
    (56, 'fitness_test', 'direct', 'जाँचपास प्रमाणपत्रको अवधि समाप्त भएपछि पुनः प्राविधिक परीक्षण कसरी गराइन्छ?', 'How is a repeat vehicle fitness inspection arranged when the previous certificate expires?', ['Chapter 6, Rule 40'], ['niyama_ch6_४०'], ['niyama_ch6_३९', 'niyama_ch6_४१']),
    (57, 'fitness_test', 'direct', 'गाडी चल्न नसक्दा म्याद नसकिएको जाँचपास प्रमाणपत्र स्थगित गर्न मिल्छ?', 'Can an unexpired vehicle fitness certificate be put on hold if the vehicle cannot run?', ['Chapter 6, Rule 41'], ['niyama_ch6_४१'], ['niyama_ch6_३५', 'niyama_ch6_४०']),
    (58, 'fitness_test', 'direct', 'जाँचपास प्रमाणपत्र हराएमा त्यसको प्रतिलिपि कसरी लिने?', 'How can I obtain a replacement for a lost vehicle fitness certificate?', ['Chapter 6, Rule 42'], ['niyama_ch6_४२'], ['niyama_ch2_१४', 'niyama_ch6_३८']),
    (59, 'fitness_test', 'direct', 'कार्यालयले जाँचपास, पुनः जाँचपास र जाँचपास स्थगनको विवरण कहाँ राख्छ?', 'Where does the office record initial, repeat and suspended fitness certificates?', ['Chapter 6, Rule 43'], ['niyama_ch6_४३'], ['niyama_ch6_३७', 'niyama_ch6_३९']),
    (60, 'transport_service', 'direct', 'यातायात सेवा सञ्चालन अनुमतिपत्र नवीकरण गर्न विभागमा के पेश गर्नुपर्छ?', 'What must be submitted to the Department to renew a transport service operating licence?', ['Chapter 6, Rule 45'], ['niyama_ch6_४५'], ['niyama_ch6_३४', 'niyama_ch6_४६']),
    (61, 'transport_service', 'direct', 'यातायात सेवा केही समय चलाउन नसके सञ्चालन अनुमतिपत्र स्थगित गर्न के गर्ने?', 'How can a transport service operating licence be put on hold when the service cannot run?', ['Chapter 6, Rule 46'], ['niyama_ch6_४६'], ['niyama_ch6_३५', 'niyama_ch6_४५']),
    (62, 'transport_service', 'direct', 'नयाँ सवारी धनी वा व्यवस्थापकलाई यातायात सेवा सञ्चालन अनुमतिपत्र नामसारी गर्न सकिन्छ?', 'Can a transport service operating licence be transferred to a new owner or manager?', ['Chapter 6, Rule 47'], ['niyama_ch6_४७'], ['niyama_ch6_३६', 'niyama_ch2_९']),
    (63, 'transport_service', 'direct', 'यात्री टिकट बेच्ने कर्मचारीले लगाउने परिचयपत्र कस्तो ढाँचाको हुनुपर्छ?', 'What prescribed format applies to the identity card worn by passenger ticket sellers?', ['Chapter 6, Rule 48'], ['niyama_ch6_४८'], ['niyama_ch6_४९']),
    (64, 'transport_service', 'direct', 'पञ्जीकृत सार्वजनिक यातायात सेवाको यात्री टिकटको ढाँचा कुन हो?', 'What format must registered public transport services use for passenger tickets?', ['Chapter 6, Rule 49'], ['niyama_ch6_४९'], ['niyama_ch6_४८', 'niyama_ch6_५०']),
    (65, 'transport_service', 'direct', 'मालवाहक यातायात सेवाले भाडा लिएपछि मालधनीलाई कस्तो बिल दिनुपर्छ?', 'What bill must a registered goods carrier provide to the consignment owner after charging freight?', ['Chapter 6, Rule 50'], ['niyama_ch6_५०'], ['niyama_ch6_४९', 'niyama_ch6_५१']),
    (66, 'transport_service', 'direct', 'लामो वा मध्यम दूरीको बसमा बाटोमा चढेका यात्रुसमेतको सूची कसलाई दिनुपर्छ?', 'Who must receive the passenger list of medium- or long-distance buses, including passengers boarding en route?', ['Chapter 6, Rule 51'], ['niyama_ch6_५१'], ['niyama_ch6_४९', 'niyama_ch6_५०']),
    (67, 'insurance', 'direct', 'यात्रीको झिटीगुन्टाको बीमा रकम कसरी निर्धारण हुन्छ?', "How is the insurance amount for a passenger's luggage determined?", ['Chapter 7, Rule 54'], ['niyama_ch7_५४'], ['niyama_ch7_५३', 'niyama_ch7_५५']),
    (68, 'insurance', 'direct', 'दुर्घटनाले तेस्रो व्यक्तिको सम्पत्ति वा शरीरमा क्षति पुर्\u200dयाए कुन बीमा लागू हुन्छ?', 'What insurance covers bodily injury or property damage to third parties in vehicle accidents?', ['Chapter 7, Rule 55'], ['niyama_ch7_५५'], ['niyama_ch7_५२', 'niyama_ch7_५३', 'niyama_ch7_५४']),
    (69, 'insurance', 'direct', 'सवारीको बीमा प्रमाणपत्र र बीमालेख कहाँ अनिवार्य रूपमा राख्नुपर्छ?', 'Where must the insurance certificate and policy be kept?', ['Chapter 7, Rule 55क'], ['niyama_ch7_५५क'], ['niyama_ch7_५५ख', 'niyama_ch7_५५ग']),
    (70, 'insurance', 'direct', 'दुर्घटना भएपछि बीमा प्रमाणपत्र र बीमालेख कुन अधिकारीलाई पेश गर्नुपर्छ?', 'To which official must the insurance certificate and policy be submitted after an accident?', ['Chapter 7, Rule 55ख'], ['niyama_ch7_५५ख'], ['niyama_ch7_५५क', 'niyama_ch7_५५ग']),
    (71, 'insurance', 'direct', 'दुर्घटनापछि बीमा रकम उपलब्ध गराउने अधिकारी को हो र कति समयभित्र रकम दिनुपर्छ?', 'Which official arranges payment of insurance proceeds and within what period after an accident?', ['Chapter 7, Rule 55ग'], ['niyama_ch7_५५ग'], ['niyama_ch7_५५ख', 'niyama_ch7_५५घ']),
    (72, 'insurance', 'direct', 'तोकिएबमोजिम बीमा गरेको सवारी धनीको दायित्व बीमित रकमभन्दा बढी हुन्छ?', 'Can the liability of a vehicle owner who has arranged the prescribed insurance exceed the insured amount?', ['Chapter 7, Rule 55घ'], ['niyama_ch7_५५घ'], ['niyama_ch7_५५ग', 'niyama_ch7_५५ङ']),
    (73, 'insurance', 'direct', 'सवारी धनीले यातायात व्यवसायी संस्थामार्फत अनिवार्य बीमा गराउन मिल्छ?', 'May vehicle owners arrange mandatory insurance through a transport business organisation?', ['Chapter 7, Rule 55ङ'], ['niyama_ch7_५५ङ'], ['niyama_ch7_५५क', 'niyama_ch7_५५घ']),
    (74, 'workshops_and_training', 'direct', 'सवारी चालक सिकाउने केन्द्र, बडी बनाउने कारखाना वा वर्कसप खोल्न कुन निकायबाट अनुमति लिने?', 'From which body is permission needed to open a driver training centre, body-building workshop or automobile workshop?', ['Chapter 8, Rule 56'], ['niyama_ch8_५६'], ['niyama_ch8_५७']),
    (75, 'workshops_and_training', 'direct', 'तालिम केन्द्र र वर्कसपको पूँजी, प्रविधि र जनशक्तिको आधारमा वर्गीकरण कसले गर्छ?', 'Who classifies training centres and workshops based on capital, technology and workforce?', ['Chapter 8, Rule 57'], ['niyama_ch8_५७'], ['niyama_ch8_५६']),
    (76, 'staff_duties', 'child', 'चालकले गाडी सुरक्षित चलाउने र यान्त्रिक समस्या देखिए जानकारी दिने के कर्तव्य पूरा गर्नुपर्छ?', 'What duties does a public transport driver have to drive safely and report mechanical problems?', ['Chapter 9, Rule 58(क)'], ['niyama_ch9_५८_क'], ['niyama_ch9_५८_ख']),
    (77, 'staff_duties', 'child', 'परिचालकले यात्रुको सामान सुरक्षा र अशक्त यात्रुलाई सुविधा दिने सम्बन्धमा के कर्तव्य पूरा गर्नुपर्छ?', 'What duties does a conductor have to safeguard luggage and assist passengers with disabilities?', ['Chapter 9, Rule 58(ख)'], ['niyama_ch9_५८_ख'], ['niyama_ch9_५८_क']),
    (78, 'staff_duties', 'direct', 'यातायात सेवाका कर्मचारीको तलब, सेवा सर्त र सुविधा कुन श्रम कानुनअनुसार तय हुन्छ?', 'Which labour laws govern pay, employment conditions and benefits for transport service employees?', ['Chapter 9, Rule 59'], ['niyama_ch9_५९'], ['niyama_ch7_५२', 'niyama_ch9_५८_क']),
    (79, 'miscellaneous', 'direct', 'चालकले पालना गर्नुपर्ने ट्राफिक सङ्केत कुन अनुसूचीमा उल्लेख छन्?', 'In which schedule are the traffic signs that drivers must obey specified?', ['Chapter 10, Rule 60'], ['niyama_ch10_६०'], ['niyama_ch3_१८_part_2']),
    (80, 'miscellaneous', 'direct', 'दुर्घटना जाँचका लागि प्रहरीले नियन्त्रणमा लिएको सवारी कहिले फिर्ता गर्नुपर्छ र ढिला भए के हुन्छ?', 'When must a vehicle held by police for an accident investigation be returned and what happens if return is delayed?', ['Chapter 10, Rule 61'], ['niyama_ch10_६१'], []),
    (81, 'miscellaneous', 'direct', 'विभागले ऐन र नियमावलीसँग नबाझिने निर्देशिका बनाएर लागू गर्न सक्ने व्यवस्था के छ?', 'What power does the Department have to issue directives consistent with the Act and Regulations?', ['Chapter 10, Rule 62'], ['niyama_ch10_६२'], ['niyama_ch10_६३']),
    (82, 'miscellaneous', 'direct', 'नियमावलीका अनुसूचीमा थपघट वा परिवर्तन कसरी गर्न सकिन्छ?', 'How may the government amend or add to the schedules of the Regulations?', ['Chapter 10, Rule 63'], ['niyama_ch10_६३'], ['niyama_ch10_६२', 'niyama_ch10_६४']),
    (83, 'miscellaneous', 'direct', 'पहिलेका सवारी र राष्ट्रिय यातायात नियमावली खारेज भएपछि तिनअन्तर्गत भएका कामको मान्यता के हुन्छ?', 'What is the status of actions taken under the former vehicle and national transport regulations after their repeal?', ['Chapter 10, Rule 64'], ['niyama_ch10_६४'], ['niyama_ch10_६३']),
    (84, 'staff_duties', 'parent_reference', 'चालक तथा परिचालकका छुट्टाछुट्टै काम र कर्तव्य सुरु हुने नियम ५८ को मूल शीर्षक के हो?', 'What is the main heading of Rule 58 that introduces the separate duties of drivers and conductors?', ['Chapter 9, Rule 58'], ['niyama_ch9_५८'], []),
    (85, 'vehicle_registration', 'scenario', 'एउटा क्षेत्रमा दर्ता भएको गाडी अर्को क्षेत्रमा सरुवा गर्दा सहमतिपत्र लिएपछि कति दिनभित्र आवेदन दिने?', "After obtaining consent to transfer a vehicle's registration to another region, how soon must I apply?", ['Chapter 2, Rule 6'], ['niyama_ch2_६'], ['niyama_ch2_९', 'niyama_ch2_१०']),
    (86, 'vehicle_registration', 'scenario', 'दुर्घटनामा गाडीको इन्जिन र चेसिस दुवै काम नलाग्ने भए त्यो गाडी अर्को व्यक्तिको नाममा सार्न मिल्छ?', 'Both the engine and chassis of a car were irreparably damaged in an accident. Can ownership still be transferred?', ['Chapter 2, Rule 11'], ['niyama_ch2_११'], ['niyama_ch2_९', 'niyama_ch2_१०']),
    (87, 'vehicle_registration', 'scenario', 'म गाडीको सिट सङ्ख्या बढाउन चाहन्छु। प्राविधिक जाँच र कार्यालयको पूर्वस्वीकृति चाहिन्छ?', "I want to increase my vehicle's seat count. Do I need a technical inspection and prior office approval?", ['Chapter 2, Rule 12'], ['niyama_ch2_१२'], ['niyama_ch2_१२क', 'niyama_ch2_१३']),
    (88, 'driver_licence', 'scenario', 'मैले लाइसेन्सको लिखित परीक्षा पास गरेँ तर ट्रायलमा असफल भएँ। कति समयभित्र कति पटक फेरि प्रयोगात्मक परीक्षा दिन मिल्छ?', 'I passed the driving theory exam but failed the practical test. Within what period and how many times can I retake it?', ['Chapter 4, Rule 20ख'], ['niyama_ch4_२०ख'], ['niyama_ch4_२०', 'niyama_ch4_२२']),
    (89, 'driver_licence', 'scenario', 'सानो सवारी चलाएको दुई वर्ष नपुगेको अवस्थामा ठूलो सवारीको लाइसेन्स लिन मिल्छ?', 'Can I obtain a large-vehicle licence if I have driven a small vehicle for less than two years?', ['Chapter 4, Rule 20'], ['niyama_ch4_२०'], ['niyama_ch4_२०ख', 'niyama_ch4_२२']),
    (90, 'driver_licence', 'scenario', 'गाडी चलाउँदा मोबाइल प्रयोग गरे चालकको लाइसेन्स निलम्बन हुन सक्छ?', "Can using a mobile phone while driving lead to suspension of the driver's licence?", ['Chapter 4, Rule 23क'], ['niyama_ch4_२३क'], ['niyama_ch2_१२क', 'niyama_ch6_३५क']),
    (91, 'route_permit', 'scenario', 'यात्रुवाहक बसमा तोकिएको क्षमताभन्दा बढी यात्रु बोकेको छ। यसको रुट परमिट कति अवधिसम्म निलम्बन हुन सक्छ?', 'A passenger bus exceeds its permitted passenger capacity. For how long can its route permit be suspended?', ['Chapter 6, Rule 35क'], ['niyama_ch6_३५क'], ['niyama_ch4_२३क', 'niyama_ch6_३५']),
    (92, 'insurance', 'scenario', 'सवारी दुर्घटनामा मृत्यु भएपछि बीमा रकम उपलब्ध गराउनुपर्ने समयसीमा कति हो?', 'What is the time limit for arranging payment of insurance in the event of death in a vehicle accident?', ['Chapter 7, Rule 55ग'], ['niyama_ch7_५५ग'], ['niyama_ch7_५५ख', 'niyama_ch7_५५घ']),
    (93, 'insurance', 'scenario', 'बस दुर्घटनापछि बीमालेख र बीमा प्रमाणपत्र लिएर दुर्घटना भएको जिल्लाको कुन कार्यालयमा जानुपर्छ?', 'After a bus accident, to which official in the accident district must the insurance policy and certificate be submitted?', ['Chapter 7, Rule 55ख'], ['niyama_ch7_५५ख'], ['niyama_ch7_५५क', 'niyama_ch7_५५ग']),
    (94, 'staff_duties', 'scenario', 'बसको यात्रुले झोला छोडेर गएको छ। परिचालकले मालिक भेटिए वा नभेटिए के गर्नुपर्छ?', 'A passenger left a bag on a bus. What must the conductor do if the owner is found or cannot be located?', ['Chapter 9, Rule 58(ख)'], ['niyama_ch9_५८_ख'], ['niyama_ch9_५८_क']),
    (95, 'staff_duties', 'scenario', 'चालकले धनीको अनुमति नलिई अरू कसैलाई आफूले चलाउने गाडी चलाउन दिन मिल्छ?', "May a driver let someone else drive the assigned vehicle without the owner's permission?", ['Chapter 9, Rule 58(क)'], ['niyama_ch9_५८_क'], ['niyama_ch9_५८_ख']),
    (96, 'bus_service_and_speed', 'scenario', 'बाक्लो बस्ती भएर गुड्ने बसको चालकले गति सीमा कति राख्नुपर्छ र गति सङ्केत फरक भए कुन लागू हुन्छ?', 'When driving a bus through a densely populated area, what speed limit applies and what if a posted sign differs?', ['Chapter 3, Rule 18 (part 2)'], ['niyama_ch3_१८_part_2'], ['niyama_ch3_१८_part_1', 'niyama_ch10_६०']),
    (97, 'multi_evidence', 'multi_evidence', 'यात्रीवाहक सवारीको सञ्चालन अवधि, थप अनुमति तथा अधिकतम गति र समयतालिका सम्बन्धी व्यवस्था के के हुन्?', 'What rules govern passenger vehicle operating life, extensions, speed limits and timetables?', ['Chapter 3, Rule 18 (part 1)', 'Chapter 3, Rule 18 (part 2)'], ['niyama_ch3_१८_part_1', 'niyama_ch3_१८_part_2'], []),
    (98, 'multi_evidence', 'multi_evidence', 'बीमा प्रमाणपत्र र बीमालेख सामान्य अवस्थामा कहाँ राख्ने र दुर्घटना भएपछि कसलाई बुझाउने?', 'Where must insurance documents ordinarily be stored and to whom must they be submitted after an accident?', ['Chapter 7, Rule 55क', 'Chapter 7, Rule 55ख'], ['niyama_ch7_५५क', 'niyama_ch7_५५ख'], []),
    (99, 'multi_evidence', 'multi_evidence', 'यातायात सेवाका कर्मचारी र यात्रुको छुट्टाछुट्टै दुर्घटना बीमा रकम र सुविधा सम्बन्धी व्यवस्था के हो?', 'What separate accident insurance amounts and benefits apply to transport employees and passengers?', ['Chapter 7, Rule 52', 'Chapter 7, Rule 53'], ['niyama_ch7_५२', 'niyama_ch7_५३'], []),
    (100, 'multi_evidence', 'multi_evidence', 'सवारी बिक्री भएपछि गाडीको स्वामित्व र त्यसको बाटो इजाजतपत्र दुवै नामसारी गर्न के गर्नुपर्छ?', 'After selling a vehicle, what procedures transfer both the vehicle ownership and its route permit?', ['Chapter 2, Rule 9', 'Chapter 6, Rule 36'], ['niyama_ch2_९', 'niyama_ch6_३६'], []),
]

TEST_CASES = [
    {
        "id": case_id,
        "group": group,
        "question_type": qtype,
        "question_ne": ne,
        "question_en": en,
        "expected_clause": " + ".join(clauses),
        "expected_clauses": clauses,
        "expected_chunk_id": targets[0],  # compatibility: primary target
        "expected_chunk_ids": targets,   # every required evidence chunk
        "confusing_siblings": siblings,
    }
    for case_id, group, qtype, ne, en, clauses, targets, siblings in _RAW_CASES
]

# The corpus above is static and reviewed against the supplied chunk records.
# Runtime dependencies are loaded only for actual retrieval; --validate-only
# can audit the bundled JSON and SQLite IDs without downloading a model.
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import sys
import unicodedata

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
CHUNKS_PATH = BASE_DIR / "chunks_with_embeddings.json"
MODEL_NAME = "BAAI/bge-m3"


def validate_corpus(cases):
    """Fail early on malformed, unlabeled, or duplicate benchmark entries."""
    ids = set()
    questions = {"ne": set(), "en": set()}
    for case in cases:
        cid = case["id"]
        if cid in ids:
            raise ValueError(f"Duplicate case ID: {cid}")
        ids.add(cid)
        targets = case["expected_chunk_ids"]
        confusers = case["confusing_siblings"]
        if not targets or len(set(targets)) != len(targets):
            raise ValueError(f"Q{cid}: missing or duplicate target IDs")
        if case["expected_chunk_id"] != targets[0]:
            raise ValueError(f"Q{cid}: primary ID must be the first target")
        if len(set(confusers)) != len(confusers) or set(targets) & set(confusers):
            raise ValueError(f"Q{cid}: confuser IDs overlap targets or duplicate")
        if len(case["expected_clauses"]) != len(targets):
            raise ValueError(f"Q{cid}: clause/ID mismatch")
        for lang in questions:
            q = case[f"question_{lang}"]
            normalized = " ".join(unicodedata.normalize("NFC", q).casefold().split())
            if not normalized or normalized in questions[lang]:
                raise ValueError(f"Q{cid}: blank or duplicate {lang} question")
            questions[lang].add(normalized)


def expected_ids(cases):
    return {target for case in cases for target in case["expected_chunk_ids"]}


def labeled_ids(cases):
    return expected_ids(cases) | {
        x for case in cases for x in case["confusing_siblings"]
    }


def require_ids(cases, stored_ids, label):
    missing = sorted(labeled_ids(cases) - stored_ids)
    if missing:
        raise ValueError(
            f"{label} is missing {len(missing)} benchmark IDs: {missing}. "
            "Use the matching project database/chunks or review the labels. "
            "Missing labels are not silently counted as retrieval misses."
        )


def load_catalog(cases, chunks_path):
    """Read original JSON for exact chapter/rule metadata and ID validation."""
    if not chunks_path.is_file():
        raise FileNotFoundError(
            f"Chunk JSON not found: {chunks_path}. "
            "Put this script beside chunks_with_embeddings.json or use --chunks-file."
        )
    records = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Chunk JSON must be a list of records")
    catalog = {str(record["chunk_id"]): record for record in records}
    if len(catalog) != len(records):
        raise ValueError("Duplicate chunk IDs in the source JSON")
    require_ids(cases, set(catalog), "Source JSON")
    missing_embeddings = sorted(
        target for target in expected_ids(cases)
        if not catalog[target].get("embedding")
    )
    if missing_embeddings:
        raise ValueError(f"Expected chunks without embeddings: {missing_embeddings}")
    return catalog


def read_sqlite_ids(db_path, collection_name):
    """Offline ID audit; read-only SQL against the archive's Chroma schema."""
    sqlite_path = db_path / "chroma.sqlite3"
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"Existing Chroma SQLite file not found: {sqlite_path}")
    with sqlite3.connect(sqlite_path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        collections = conn.execute(
            "SELECT id, dimension FROM collections WHERE name = ?", (collection_name,)
        ).fetchall()
        if len(collections) != 1:
            raise ValueError(
                f"Expected one collection named {collection_name!r}; found {len(collections)}. "
                "Check --db-path and --collection."
            )
        collection_id, dimension = collections[0]
        rows = conn.execute(
            """SELECT DISTINCT e.embedding_id FROM embeddings AS e
               JOIN segments AS s ON e.segment_id = s.id
               WHERE s.collection = ? AND s.scope = 'METADATA'""",
            (collection_id,),
        ).fetchall()
    return {str(row[0]) for row in rows}, dimension


def active_cases(cases, language):
    languages = ["ne", "en"] if language == "both" else [language]
    return [
        {**case, "language": lang, "question": case[f"question_{lang}"],
         "query_id": f"{case['id']}:{lang}"}
        for lang in languages
        for case in cases
    ]


def normalize_result(chroma_id, metadata, document, distance, rank, catalog):
    metadata = metadata or {}
    chunk_id = str(metadata.get("chunk_id") or chroma_id)
    source = catalog.get(chunk_id, {})
    def field(name):
        value = metadata.get(name)
        return source.get(name) if value is None or value == "" else value
    numeric_distance = float(distance) if distance is not None else None
    return {
        "rank": rank,
        "chroma_id": str(chroma_id),
        "chunk_id": chunk_id,
        "distance": numeric_distance,
        "title": field("title"),
        "chapter": field("chapter"),
        "clause_number": field("clause_number"),
        "subclause_number": field("subclause_number"),
        "subsubclause_number": field("subsubclause_number"),
        "lettered_subheading": field("lettered_subheading"),
        "content_type": field("content_type"),
        "summary": field("summary"),
        "content_preview": str(document or source.get("content") or "")[:350],
    }


def retrieve(queries, collection, model, catalog, k, batch_size, max_length):
    """Embed and query in bounded batches, preserving independent EN/NE IDs."""
    reports = []
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        encoded = model.encode(
            [case["question"] for case in batch],
            batch_size=batch_size,
            max_length=max_length,
        )
        vectors = encoded["dense_vecs"]
        vectors = vectors.tolist() if hasattr(vectors, "tolist") else vectors
        raw = collection.query(
            query_embeddings=vectors, n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        if len(raw["ids"]) != len(batch):
            raise RuntimeError("Chroma returned a different number of result rows than queries")
        for i, case in enumerate(batch):
            detailed = []
            for pos, chroma_id in enumerate(raw["ids"][i]):
                def cell(key, default=None):
                    column = raw.get(key)
                    if column is None or i >= len(column) or column[i] is None:
                        return default
                    return column[i][pos] if pos < len(column[i]) else default
                detailed.append(normalize_result(
                    chroma_id, cell("metadatas", {}), cell("documents", ""),
                    cell("distances"), pos + 1, catalog,
                ))
            reports.append(evaluate_case(case, detailed, k))
        print(f"  Completed {min(start + len(batch), len(queries))}/{len(queries)} queries")
    return reports


def evaluate_case(case, results, top_k):
    """All expected IDs are required for multi-evidence cases."""
    results = results[:top_k]
    found = {}
    for position, item in enumerate(results, 1):
        found.setdefault(item["chunk_id"], position)
    targets = case["expected_chunk_ids"]
    ranks = {target: found.get(target) for target in targets}
    relevant_ranks = [r for r in ranks.values() if r is not None]
    first_rank = min(relevant_ranks) if relevant_ranks else None
    missing = [target for target in targets if ranks[target] is None]
    confusers = case["confusing_siblings"]
    confusers_found = [x for x in confusers if x in found]
    confusion = bool(confusers_found and (
        first_rank is None or min(found[x] for x in confusers_found) < first_rank
    ))
    return {
        **case,
        "rank": first_rank,
        "primary_rank": ranks[targets[0]],
        "rank_by_expected_id": ranks,
        "hit_at_k": bool(relevant_ranks),
        "all_expected_found": not missing,
        "recall_at_k": len(relevant_ranks) / len(targets),
        "missing_expected_chunk_ids": missing,
        "confusing_siblings_found": confusers_found,
        "sibling_confusion": confusion,
        # score here is a legacy-compatible alias for Chroma DISTANCE.
        "top_results": [
            {"chunk_id": item["chunk_id"], "score": item["distance"],
             "distance": item["distance"]} for item in results
        ],
        "retrieved_details": results,
    }


def metrics(reports, k):
    """Macro recall and MRR truncated at K; Hit@K and All@K also explicit."""
    n = len(reports)
    sibling_cases = [r for r in reports if r["confusing_siblings"]]
    out = {
        "query_count": n,
        "single_target_count": sum(len(r["expected_chunk_ids"]) == 1 for r in reports),
        "multi_target_count": sum(len(r["expected_chunk_ids"]) > 1 for r in reports),
        "sibling_case_count": len(sibling_cases),
    }
    for cutoff in sorted({c for c in (1, 3, 5, 10, k) if c <= k}):
        relevant_counts = [
            sum(rank is not None and rank <= cutoff
                for rank in r["rank_by_expected_id"].values())
            for r in reports
        ]
        out[f"Recall@{cutoff}"] = (
            sum(h / len(r["expected_chunk_ids"]) for h, r in zip(relevant_counts, reports)) / n
            if n else None
        )
        out[f"Hit@{cutoff}"] = sum(h > 0 for h in relevant_counts) / n if n else None
        out[f"All@{cutoff}"] = (
            sum(h == len(r["expected_chunk_ids"]) for h, r in zip(relevant_counts, reports)) / n
            if n else None
        )
    out["MRR"] = (
        sum(1 / r["rank"] if r["rank"] is not None else 0 for r in reports) / n
        if n else None
    )
    out[f"MRR@{k}"] = out["MRR"]
    out["Sibling-confusion rate"] = (
        sum(r["sibling_confusion"] for r in sibling_cases) / len(sibling_cases)
        if sibling_cases else None
    )
    return out


def breakdown(reports, key, k):
    groups = defaultdict(list)
    for report in reports:
        groups[report[key]].append(report)
    return {name: metrics(items, k) for name, items in sorted(groups.items())}


def compare_languages(reports):
    by_case = defaultdict(dict)
    for report in reports:
        by_case[report["id"]][report["language"]] = report
    result = {"paired_case_count": 0, "both_all_found": 0, "ne_only_all_found": 0,
              "en_only_all_found": 0, "neither_all_found": 0,
              "ne_and_en_differing_case_ids": []}
    for cid, pair in sorted(by_case.items()):
        if set(pair) != {"ne", "en"}:
            continue
        result["paired_case_count"] += 1
        ne, en = (pair[lang]["all_expected_found"] for lang in ("ne", "en"))
        if ne and en:
            result["both_all_found"] += 1
        elif ne:
            result["ne_only_all_found"] += 1
        elif en:
            result["en_only_all_found"] += 1
        else:
            result["neither_all_found"] += 1
        if ne != en:
            result["ne_and_en_differing_case_ids"].append(cid)
    return result


def print_metrics(name, values):
    print(f"\n{name} ({values['query_count']} queries)")
    for metric, value in values.items():
        if metric.endswith("_count"):
            continue
        print(f"  {metric}: {'n/a' if value is None else f'{value:.4f} ({value * 100:.1f}%)'}")


def print_result(report, k):
    status = (
        "FOUND ALL" if report["all_expected_found"]
        else "PARTIAL" if report["hit_at_k"] else "MISS"
    )
    print(f"\nQ{report['id']:03d} [{report['language']}/{report['group']}] "
          f"{status} in top {k}")
    print(f"Question: {report['question']}")
    print(f"Expected: {report['expected_clause']}")
    print(f"Expected IDs/ranks: {report['rank_by_expected_id']}")
    for item in report["retrieved_details"]:
        distance = item["distance"]
        formatted = "n/a" if distance is None else f"{distance:.4f}"
        print(f"  {item['rank']}. {item['chunk_id']} | distance={formatted} | {item['title']}")
    if report["missing_expected_chunk_ids"]:
        print("  Missing:", ", ".join(report["missing_expected_chunk_ids"]))
    if report["sibling_confusion"]:
        print("  Potential sibling confusion:", report["confusing_siblings_found"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=f"Evaluate {DOCUMENT_NAME} retrieval with ChromaDB and BGE-M3."
    )
    parser.add_argument("--language", choices=["ne", "en", "both"], default="both",
                        help="Run Nepali, English, or both (default).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db-path", type=Path, default=DB_PATH)
    parser.add_argument("--chunks-file", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--output", type=Path,
                        help="JSON report path (default: language-specific file in this folder).")
    parser.add_argument("--validate-only", action="store_true",
                        help="Audit case labels against source JSON and existing SQLite DB, no model.")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress individual question logs (JSON still includes every result).")
    args = parser.parse_args(argv)
    if min(args.top_k, args.batch_size, args.max_length) < 1:
        parser.error("--top-k, --batch-size and --max-length must be positive")
    if not args.db_path.is_dir():
        parser.error(f"Existing database directory not found: {args.db_path}")

    validate_corpus(TEST_CASES)
    catalog = load_catalog(TEST_CASES, args.chunks_file)
    stored_ids, dimension = read_sqlite_ids(args.db_path, args.collection)
    require_ids(TEST_CASES, stored_ids, "ChromaDB")
    coverage = expected_ids(TEST_CASES)
    print("=" * 78)
    print(f"{DOCUMENT_NAME} — CHROMADB + BGE-M3 RETRIEVAL EVALUATION")
    print("=" * 78)
    print(f"Bilingual cases: {len(TEST_CASES)}")
    print(f"Unique expected chunks: {len(coverage)}/{len(catalog)} in source JSON")
    print(f"Collection: {args.collection} ({len(stored_ids)} stored records, dimension={dimension})")
    print(f"Database: {args.db_path.resolve()}")
    print(f"Corpus audit: PASS; all expected and candidate-confuser IDs are present.")
    print("Chapters covered:", sorted({catalog[x]["chapter"] for x in coverage}))
    if args.validate_only:
        print("Validation only: no embeddings generated and no retrieval scores calculated.")
        return 0

    output_path = args.output or BASE_DIR / f"{REPORT_PREFIX}_chroma_report_{args.language}.json"
    if (output_path.resolve() in {args.chunks_file.resolve(), Path(__file__).resolve()}
            or args.db_path.resolve() in output_path.resolve().parents):
        parser.error("Report output must not overwrite the source JSON/script or write inside ChromaDB")
    if not stored_ids:
        raise RuntimeError("The selected collection is empty.")
    try:
        import chromadb
        from FlagEmbedding import BGEM3FlagModel
    except ImportError as exc:
        raise RuntimeError(
            "Missing retrieval dependency. Install the project's requirements in your "
            "virtual environment: python -m pip install chromadb FlagEmbedding"
        ) from exc

    # Existing collection only: never rebuild, add, update, upsert, or delete.
    client = chromadb.PersistentClient(path=str(args.db_path))
    collection = client.get_collection(args.collection)
    live_ids = {str(x) for x in collection.get(include=[])["ids"]}
    require_ids(TEST_CASES, live_ids, "Live Chroma collection")
    count = collection.count()
    if count != len(live_ids):
        raise RuntimeError("Collection count changed while checking IDs. Retry against a stable database.")
    k = min(args.top_k, count)
    distance_metric = (collection.metadata or {}).get("hnsw:space", "unknown")
    if k != args.top_k:
        print(f"Requested K={args.top_k}; using K={k} (collection size).")
    if distance_metric not in ("cosine", "unknown"):
        print(f"WARNING: expected cosine distance; collection uses {distance_metric!r}.")
    queries = active_cases(TEST_CASES, args.language)
    print(f"Languages: {args.language}; queries: {len(queries)}; top K: {k}")
    print(f"Loading {args.model} (first run may download weights)")
    model = BGEM3FlagModel(args.model, use_fp16=False)
    reports = retrieve(queries, collection, model, catalog, k, args.batch_size, args.max_length)

    if not args.quiet:
        for report in reports:
            print_result(report, k)

    overall = metrics(reports, k)
    by_language = breakdown(reports, "language", k)
    by_group = breakdown(reports, "group", k)
    by_type = breakdown(reports, "question_type", k)
    print_metrics("OVERALL", overall)
    for lang, summary in by_language.items():
        print_metrics(lang.upper(), summary)
    print("Distances are lower-is-better, not percentages or universal similarity scores.")

    payload = {
        "document": DOCUMENT_NAME,
        "database_path": str(args.db_path.resolve()),
        "source_chunks_path": str(args.chunks_file.resolve()),
        "collection": args.collection,
        "collection_count": count,
        "embedding_model": args.model,
        "embedding_dimension": dimension,
        "distance_metric": distance_metric,
        "language": args.language,
        "bilingual_case_count": len(TEST_CASES),
        "test_case_count": len(queries),
        "query_count": len(queries),
        "requested_top_k": args.top_k,
        "top_k": k,
        "coverage": {
            "unique_expected_chunks": len(coverage),
            "source_chunks": len(catalog),
            "collection_chunks": count,
            "source_coverage": len(coverage) / len(catalog),
            "uncovered_source_ids": sorted(set(catalog) - coverage),
        },
        "metrics": overall,
        "metrics_by_language": by_language,
        "metrics_by_group": by_group,
        "metrics_by_question_type": by_type,
        "metrics_by_language_and_group": {
            lang: breakdown([r for r in reports if r["language"] == lang], "group", k)
            for lang in by_language
        },
        "single_target_metrics": metrics(
            [r for r in reports if len(r["expected_chunk_ids"]) == 1], k
        ),
        "multi_target_metrics": metrics(
            [r for r in reports if len(r["expected_chunk_ids"]) > 1], k
        ),
        "language_comparison": compare_languages(reports) if args.language == "both" else None,
        "failure_count": sum(not r["all_expected_found"] for r in reports),
        "failure_query_ids": [r["query_id"] for r in reports if not r["all_expected_found"]],
        "results": reports,
        "metric_notes": {
            "Recall@K": "Mean fraction of required evidence IDs retrieved per query. "
                        "For one target it equals Hit@K, as in the Karyabidhi evaluator.",
            "Hit@K": "Fraction of queries retrieving at least one required ID.",
            "All@K": "Fraction retrieving every required ID.",
            "MRR": "Mean reciprocal rank of the first required ID, truncated at effective K.",
            "Sibling-confusion rate": "Among cases with nominated candidate confusers, "
                                      "fraction where one appears above the first expected ID "
                                      "or an expected ID is absent while a confuser is present.",
            "distance": "Chroma distance; smaller is better.",
        },
        "ground_truth_note": (
            "Static ground truth based on the supplied project chunk records, not an independent "
            "verification against official legal publications. Candidate sibling confusers are "
            "diagnostic, not proof of irrelevance. Exact-ID retrieval does not establish answer "
            "correctness, current law, or completeness beyond these benchmark labels."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"\nDetailed report saved: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, FileNotFoundError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
