#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIN (2049) retrieval evaluator — 195 bilingual cases / 390 actual queries.
Expanded from this project's 30-case evaluator using the Karyabidhi pattern.
Covers all 181 supplied source chunks, including targeted paraphrases
and multi-evidence questions. No database rebuild or writes to the collection.

Run from the existing ain_vectordb_project folder:
    python test_ain_retrieval.py --validate-only
    python test_ain_retrieval.py
    python test_ain_retrieval.py --language ne
    python test_ain_retrieval.py --language en --top-k 10
    python test_ain_retrieval.py --language both --top-k 10 --quiet

Requires the project requirements for actual retrieval (chromadb and FlagEmbedding).
The --validate-only audit uses only Python's standard library.
Do not equate exact-ID retrieval performance with legal answer correctness.
"""

DOCUMENT_NAME = 'AIN (2049)'
REPORT_PREFIX = 'ain'
COLLECTION_NAME = 'ain_chunks'

# Each row: ID, topic, question type, Nepali question, English question,
# expected clause labels, all required chunk IDs, potential confusing IDs.
# Existing cases 1–30 retained (ambiguous wording/labels corrected where needed).
# Questions and IDs are static: no generation from titles at evaluation time.
_RAW_CASES = [
    (1, 'intro_definitions', 'direct', 'यस ऐनको नाम के हो र यो कहिलेदेखि प्रारम्भ हुन्छ?', 'What is the name of this Act, and when does it commence?', ['Chapter 1, Section 1'], ['ain_ch1_१'], []),
    (2, 'intro_definitions', 'direct', "यस ऐनमा 'सवारी' भन्नाले के बुझिन्छ?", "What does the term 'vehicle' mean under this Act?", ['Chapter 1, Section 2'], ['ain_ch1_२'], []),
    (3, 'vehicle_classification', 'direct', 'दश टनभन्दा बढी वजन भएको सवारीलाई कुन वर्गमा राखिन्छ?', 'How is a vehicle weighing more than ten tons classified?', ['Chapter 2, Section 3'], ['ain_ch2_३'], ['ain_ch2_४', 'ain_ch2_५']),
    (4, 'vehicle_classification', 'direct', 'चारदेखि दश टनसम्म वजन भएको सवारी कुन वर्ग हो?', 'What category applies to a vehicle weighing between four and ten tons?', ['Chapter 2, Section 4'], ['ain_ch2_४'], ['ain_ch2_३', 'ain_ch2_५']),
    (5, 'vehicle_classification', 'direct', 'चार टनभन्दा कम वजन भएको सवारीलाई के भनिन्छ?', 'What is a vehicle weighing less than four tons called?', ['Chapter 2, Section 5'], ['ain_ch2_५'], ['ain_ch2_३', 'ain_ch2_४']),
    (6, 'vehicle_classification', 'direct', 'यातायात सेवा सञ्चालन गर्ने गरी दर्ता भएको सार्वजनिक सवारीको परिभाषा र प्रकार के हुन्?', 'How does the Act define and classify public vehicles registered to provide transport services?', ['Chapter 2, Section 6'], ['ain_ch2_६'], ['ain_ch2_७', 'ain_ch2_८']),
    (7, 'vehicle_classification', 'direct', 'निजी सवारीलाई यातायात सेवा सञ्चालनमा प्रयोग गर्न पाइन्छ कि पाइँदैन?', 'Can a private vehicle be used to operate a transport service?', ['Chapter 2, Section 8'], ['ain_ch2_८'], ['ain_ch2_६', 'ain_ch2_९']),
    (8, 'vehicle_classification', 'direct', 'सरकारी सवारीको पहिचानका लागि कस्तो नम्बर प्लेट राख्नुपर्छ?', 'What number plate must be used to identify a government vehicle?', ['Chapter 2, Section 9'], ['ain_ch2_९'], ['ain_ch2_१०', 'ain_ch2_११']),
    (9, 'vehicle_registration', 'direct', 'विदेशबाट आयात गरिएको सवारीको प्रवेश दर्ता कहाँ गराउनुपर्छ?', 'Where must an imported vehicle be registered on entry into Nepal?', ['Chapter 3, Section 13'], ['ain_ch3_१३'], []),
    (10, 'vehicle_registration', 'direct', 'सवारी खरिद वा आयात गरेपछि कति दिनभित्र दर्ता गराउनुपर्छ?', 'Within how many days must a purchased or imported vehicle be registered?', ['Chapter 3, Section 14'], ['ain_ch3_१४'], ['ain_ch3_१५']),
    (11, 'vehicle_registration', 'direct', 'सवारी दर्ताका लागि दरखास्त दिँदा कुन प्रमाण तथा कागजात पेश गर्नुपर्छ?', 'What proof and documents must accompany an application to register a vehicle?', ['Chapter 3, Section 15'], ['ain_ch3_१५'], ['ain_ch3_१६']),
    (12, 'vehicle_registration', 'direct', 'सवारी दर्ता भएपछि दर्ताको प्रमाणपत्र कसरी दिइन्छ?', 'How is a vehicle registration certificate issued after registration?', ['Chapter 3, Section 16'], ['ain_ch3_१६'], ['ain_ch3_१७']),
    (13, 'vehicle_registration', 'direct', 'सवारी दर्ता गर्नुअघि सडकमा चल्न सक्ने अवस्थाबारे के जाँच गर्नुपर्छ?', 'What roadworthiness check is required before registering a vehicle?', ['Chapter 3, Section 17'], ['ain_ch3_१७'], ['ain_ch3_२३', 'ain_ch3_२४']),
    (14, 'vehicle_registration', 'direct', 'कुन अवस्थामा सवारी अस्थायी रूपमा दर्ता गर्न सकिन्छ?', 'Under what circumstances may a vehicle be temporarily registered?', ['Chapter 3, Section 19'], ['ain_ch3_१९'], ['ain_ch3_२०', 'ain_ch3_२१']),
    (15, 'vehicle_registration', 'direct', 'अस्थायी दर्ताका लागि कसरी दरखास्त दिनुपर्छ?', 'How must an application for temporary vehicle registration be submitted?', ['Chapter 3, Section 20'], ['ain_ch3_२०'], ['ain_ch3_१९', 'ain_ch3_२१']),
    (16, 'vehicle_registration', 'direct', 'एक क्षेत्रमा दर्ता भएको निजी सवारी अर्को क्षेत्रमा एक वर्षभन्दा बढी चलाउनु परे सरुवा दर्ता कसरी गर्ने?', 'How is registration transferred if a private vehicle is to be used in another region for more than one year?', ['Chapter 3, Section 27'], ['ain_ch3_२७'], ['ain_ch3_२५', 'ain_ch3_२६']),
    (17, 'vehicle_registration', 'direct', 'सवारी दर्ताको प्रमाणपत्र नवीकरण गर्ने व्यवस्था के छ?', 'What does the Act provide for renewing a vehicle registration certificate?', ['Chapter 3, Section 31'], ['ain_ch3_३१'], ['ain_ch3_३३', 'ain_ch3_३४']),
    (18, 'vehicle_registration', 'direct', 'सवारीको स्वामित्व अर्को व्यक्तिमा सर्दा नामसारी कसरी गरिन्छ?', 'How is vehicle ownership transferred to another person?', ['Chapter 3, Section 37'], ['ain_ch3_३७'], ['ain_ch3_३८', 'ain_ch3_३९']),
    (19, 'vehicle_registration', 'direct', 'सवारीको दर्ता प्रमाणपत्रको प्रतिलिपि कसरी प्राप्त गर्न सकिन्छ?', 'How can a duplicate vehicle registration certificate be obtained?', ['Chapter 3, Section 43'], ['ain_ch3_४३'], ['ain_ch3_३१']),
    (20, 'driver_licence', 'direct', 'चालक अनुमतिपत्र प्राप्त गर्न अयोग्य हुने अवस्था के के हुन्?', 'What circumstances make a person ineligible for a driving licence?', ['Chapter 4, Section 47'], ['ain_ch4_४७'], ['ain_ch4_४८', 'ain_ch4_४९']),
    (21, 'driver_licence', 'direct', 'चालक अनुमतिपत्रका लागि दरखास्त कसरी दिनुपर्छ?', 'How must a person apply for a driving licence?', ['Chapter 4, Section 48'], ['ain_ch4_४८'], ['ain_ch4_४९', 'ain_ch4_५०']),
    (22, 'driver_licence', 'direct', 'चालक अनुमतिपत्र दिनुअघि दरखास्तवालाको के परीक्षण गरिन्छ?', 'What examination is conducted before issuing a driving licence?', ['Chapter 4, Section 49'], ['ain_ch4_४९'], ['ain_ch4_४८', 'ain_ch4_५०']),
    (23, 'driver_licence', 'direct', 'चालक अनुमतिपत्र जारी गर्ने व्यवस्था के छ?', 'What are the provisions for issuing a driving licence?', ['Chapter 4, Section 50'], ['ain_ch4_५०'], ['ain_ch4_४९', 'ain_ch4_५१']),
    (24, 'driver_licence', 'direct', 'चालक अनुमतिपत्र कति समयसम्म वैध हुन्छ र त्यसमा उल्लेख भएको कुन सवारी चलाउन पाइन्छ?', 'How long is a driving licence valid and which vehicles does it authorise the holder to drive?', ['Chapter 4, Section 54'], ['ain_ch4_५४'], ['ain_ch4_५६', 'ain_ch4_५७']),
    (25, 'driver_licence', 'direct', 'चालक अनुमतिपत्र नवीकरण कसरी गरिन्छ?', 'How is a driving licence renewed?', ['Chapter 4, Section 56'], ['ain_ch4_५६'], ['ain_ch4_५४', 'ain_ch4_५८']),
    (26, 'route_permit', 'direct', 'बाटो इजाजतपत्र नलिई यातायात सेवा सञ्चालन गर्न पाइन्छ?', 'Can a transport service operate without a route permit?', ['Chapter 6, Section 75'], ['ain_ch6_७५'], ['ain_ch6_७६', 'ain_ch6_७७']),
    (27, 'route_permit', 'direct', 'बाटो इजाजतपत्र प्राप्त गर्न के प्रक्रिया अपनाउनुपर्छ?', 'What procedure must be followed to obtain a route permit?', ['Chapter 6, Section 76'], ['ain_ch6_७६'], ['ain_ch6_७५', 'ain_ch6_७७']),
    (28, 'route_permit', 'direct', 'बाटो इजाजतपत्र नवीकरण गर्ने व्यवस्था के छ?', 'What are the provisions for renewing a route permit?', ['Chapter 6, Section 83'], ['ain_ch6_८३'], ['ain_ch6_८४', 'ain_ch6_८६']),
    (29, 'insurance', 'direct', 'यात्रीको दुर्घटना बीमा गराउने दायित्व कसको हो?', 'Who is responsible for arranging passenger accident insurance?', ['Chapter 8, Section 150'], ['ain_ch8_१५०'], ['ain_ch8_१४९', 'ain_ch8_१५२']),
    (30, 'penalties', 'direct', 'सवारी दुर्घटनाबाट मानिसको मृत्यु भएमा हुने सजायको व्यवस्था के छ?', 'What penalties apply when a person dies in a vehicle accident?', ['Chapter 10, Section 161'], ['ain_ch10_१६१'], ['ain_ch10_१६२', 'ain_ch10_१६३']),
    (31, 'vehicle_classification', 'direct', 'विदेशी पर्यटकलाई सेवा दिन दर्ता भएको सवारी कुन प्रकारको सवारी हो?', 'How is a vehicle registered specifically to transport foreign tourists classified?', ['Chapter 2, Section 7'], ['ain_ch2_७'], ['ain_ch2_६', 'ain_ch2_८']),
    (32, 'vehicle_classification', 'direct', 'सरकारको स्वामित्व भएको संस्थानका नाममा दर्ता गरिएको सवारीको पहिचान कसरी गरिन्छ?', 'How is a vehicle registered to a government-owned corporation classified?', ['Chapter 2, Section 10'], ['ain_ch2_१०'], ['ain_ch2_९', 'ain_ch2_११']),
    (33, 'vehicle_classification', 'direct', 'कूटनीतिक नियोगको सवारीलाई कुन दर्ता वर्गमा राखिन्छ?', "What vehicle registration category applies to a diplomatic mission's vehicle?", ['Chapter 2, Section 11'], ['ain_ch2_११'], ['ain_ch2_९', 'ain_ch2_१०']),
    (34, 'vehicle_classification', 'direct', 'दर्ता भएको प्रयोजनभन्दा फरक काममा सवारी प्रयोग गर्न मिल्छ?', 'May a vehicle be used for a purpose other than the one for which it was registered?', ['Chapter 2, Section 12'], ['ain_ch2_१२'], ['ain_ch2_६', 'ain_ch2_८']),
    (35, 'vehicle_registration', 'direct', 'दुई जना मिलेर किनेको गाडी दुवैको नाममा दर्ता गर्न सकिन्छ?', 'Can two people register a jointly purchased vehicle in both of their names?', ['Chapter 3, Section 18'], ['ain_ch3_१८'], ['ain_ch3_१५', 'ain_ch3_३७']),
    (36, 'vehicle_registration', 'direct', 'अस्थायी दर्ताको निवेदन स्वीकृत भएपछि कस्तो प्रमाणपत्र दिइन्छ?', 'What certificate is issued after a temporary registration application is approved?', ['Chapter 3, Section 21'], ['ain_ch3_२१'], ['ain_ch3_१९', 'ain_ch3_२०']),
    (37, 'vehicle_registration', 'direct', 'नामसारी वा इन्जिन परिवर्तनको आवेदन दिँदा गाडी पनि कार्यालयमा लैजानुपर्छ?', 'Must the actual vehicle be brought along when applying for ownership transfer or engine alteration?', ['Chapter 3, Section 22'], ['ain_ch3_२२'], ['ain_ch3_१५', 'ain_ch3_३७', 'ain_ch3_३९']),
    (38, 'vehicle_registration', 'direct', 'दर्ता गर्नुअघि सवारीको यान्त्रिक अवस्था र प्रदूषण जाँच्ने मापदण्ड कसले तोक्न सक्छ?', 'Who can prescribe mechanical condition and pollution standards for vehicle registration inspection?', ['Chapter 3, Section 23'], ['ain_ch3_२३'], ['ain_ch3_१७', 'ain_ch3_२४']),
    (39, 'vehicle_registration', 'direct', 'कुन अवस्थामा अधिकारीले नयाँ सवारी दर्ता गर्न अस्वीकार गर्न सक्छ?', 'When may the authority refuse to register a vehicle?', ['Chapter 3, Section 24'], ['ain_ch3_२४'], ['ain_ch3_१७', 'ain_ch3_२३']),
    (40, 'vehicle_registration', 'direct', 'एउटा क्षेत्रमा दर्ता भएको गाडी अर्को क्षेत्रमा चलाउँदा दर्ताको मान्यता र अवधि के हुन्छ?', "How long is a vehicle's registration valid for use in another region, and what are the exceptions?", ['Chapter 3, Section 25'], ['ain_ch3_२५'], ['ain_ch3_२६', 'ain_ch3_२७']),
    (41, 'vehicle_registration', 'direct', 'अर्को क्षेत्रमा प्रवेश गरेको गाडीबारे प्रहरीलाई कहिले जानकारी दिनुपर्छ?', 'When must the police be notified after a vehicle registered in another region enters the area?', ['Chapter 3, Section 26'], ['ain_ch3_२६'], ['ain_ch3_२५', 'ain_ch3_२७']),
    (42, 'vehicle_registration', 'direct', 'कार्यालयले सवारीको इन्जिन नम्बर, चेसिस नम्बर र धनीको विवरण कहाँ राख्नुपर्छ?', 'Where must the office record the engine number, chassis number and owner details of registered vehicles?', ['Chapter 3, Section 28'], ['ain_ch3_२८'], []),
    (43, 'vehicle_registration', 'direct', 'विदेशमा दर्ता भएको गाडी नेपालभित्र चलाउन अनुमति चाहिन्छ?', 'Is permission required to drive a foreign-registered vehicle in Nepal?', ['Chapter 3, Section 29'], ['ain_ch3_२९'], ['ain_ch3_३०', 'ain_ch3_१३']),
    (44, 'vehicle_registration', 'direct', 'विदेशी दर्ता भएको सवारी नेपालमा चलाउन कति अवधिसम्म अनुमति दिन सकिन्छ?', 'For how long may permission to drive a foreign-registered vehicle in Nepal be granted?', ['Chapter 3, Section 30'], ['ain_ch3_३०'], ['ain_ch3_२९', 'ain_ch3_१९']),
    (45, 'vehicle_registration', 'direct', 'कूटनीतिक सवारीको नवीकरण छुटेमा कुन मन्त्रालयमार्फत सूचना दिन सकिन्छ?', 'Through which ministry can a renewal reminder for a diplomatic vehicle be sent?', ['Chapter 3, Section 32'], ['ain_ch3_३२'], ['ain_ch3_३१', 'ain_ch3_३३']),
    (46, 'vehicle_registration', 'direct', 'निजी तथा सरकारी सवारीको दर्ता एकैपटक पाँच वर्षका लागि नवीकरण गर्न सकिन्छ?', 'Can private and government vehicles have their registration renewed for five years at once?', ['Chapter 3, Section 33'], ['ain_ch3_३३'], ['ain_ch3_३१', 'ain_ch3_३४']),
    (47, 'vehicle_registration', 'direct', 'तोकिएको अवधिसम्म दर्ता नवीकरण नगर्दा प्रमाणपत्र स्वतः के हुन्छ?', 'What happens automatically to a registration certificate that is not renewed within the prescribed period?', ['Chapter 3, Section 34'], ['ain_ch3_३४'], ['ain_ch3_३१', 'ain_ch3_३५']),
    (48, 'vehicle_registration', 'direct', 'नवीकरण नगर्दा रद्द भइसकेको र लगत कट्टा भएको सवारी फेरि दर्ता गर्न मिल्छ?', 'Can a vehicle whose registration was cancelled for non-renewal be registered again?', ['Chapter 3, Section 35'], ['ain_ch3_३५'], ['ain_ch3_३१', 'ain_ch3_३४']),
    (49, 'vehicle_registration', 'direct', 'सवारी धनी नयाँ ठेगानामा सरेपछि कसलाई सूचना दिनुपर्छ?', 'Whom must a vehicle owner notify after changing address?', ['Chapter 3, Section 36'], ['ain_ch3_३६'], ['ain_ch4_५९', 'ain_ch5_७०']),
    (50, 'vehicle_registration', 'direct', 'मालवाहक सवारीलाई यात्रीवाहक सवारीमा दर्ता परिवर्तन गर्न पाइन्छ?', 'Can a vehicle registered to carry goods be reclassified as a passenger vehicle?', ['Chapter 3, Section 38'], ['ain_ch3_३८'], ['ain_ch3_३७', 'ain_ch3_३९']),
    (51, 'vehicle_registration', 'direct', 'सवारीको रङ, स्वरूप वा इन्जिन बदल्नुअघि स्वीकृति लिनुपर्ने हो?', "Is prior approval required before changing a vehicle's colour, design or engine?", ['Chapter 3, Section 39'], ['ain_ch3_३९'], ['ain_ch3_३८', 'ain_ch3_४०']),
    (52, 'vehicle_registration', 'direct', 'अधिकारीले कुन अवस्थामा सवारी दर्ताको प्रमाणपत्र अस्थायी रूपमा स्थगित गर्न सक्छ?', 'Under what circumstances may an authority temporarily suspend a vehicle registration certificate?', ['Chapter 3, Section 40'], ['ain_ch3_४०'], ['ain_ch3_३४', 'ain_ch3_४१']),
    (53, 'vehicle_registration', 'direct', 'सवारीको दर्ता प्रमाणपत्र खारेज गर्ने कानुनी व्यवस्था के छ?', 'What are the provisions for cancelling a vehicle registration certificate?', ['Chapter 3, Section 41'], ['ain_ch3_४१'], ['ain_ch3_३४', 'ain_ch3_४०']),
    (54, 'vehicle_registration', 'direct', 'दुर्घटनापछि एक वर्षभन्दा बढी गाडी चल्न नसके नवीकरण दस्तुर मिनाहा पाउन सकिन्छ?', 'Can registration renewal fees be waived for a vehicle unusable for over a year following an accident?', ['Chapter 3, Section 42'], ['ain_ch3_४२'], ['ain_ch3_३१', 'ain_ch3_४१']),
    (55, 'vehicle_registration', 'direct', 'विदेशबाट सवारी पैठारी गर्ने फर्म वा कम्पनीले मासिक आयात र बिक्रीको विवरण कसलाई बुझाउनुपर्छ?', 'To whom must vehicle-importing firms or companies submit monthly import and sales details?', ['Chapter 3, Section 44'], ['ain_ch3_४४'], ['ain_ch3_१३', 'ain_ch3_१५']),
    (56, 'driver_licence', 'direct', 'चालक अनुमतिपत्र नलिएको व्यक्तिले सवारी चलाउन मिल्छ?', 'May a person drive a vehicle without having obtained a driving licence?', ['Chapter 4, Section 45'], ['ain_ch4_४५'], ['ain_ch4_४६', 'ain_ch4_४७']),
    (57, 'driver_licence', 'direct', 'सवारी धनीले लाइसेन्स नभएको व्यक्तिलाई आफ्नो गाडी चलाउन दिन मिल्छ?', 'Can a vehicle owner allow an unlicensed person to drive their vehicle?', ['Chapter 4, Section 46'], ['ain_ch4_४६'], ['ain_ch4_४५', 'ain_ch4_४७']),
    (58, 'driver_licence', 'direct', 'पहिलो पटक पाएको चालक अनुमतिपत्रको परीक्षणकाल कति हुन्छ र स्थायी कहिले बन्छ?', 'How long is the initial driving licence probation period and when can it become permanent?', ['Chapter 4, Section 51'], ['ain_ch4_५१'], ['ain_ch4_५०', 'ain_ch4_५४']),
    (59, 'driver_licence', 'direct', 'विदेशमा जारी भएको राष्ट्रिय चालक अनुमतिपत्रका आधारमा नेपाली लाइसेन्स लिँदा परीक्षा दिनुपर्छ?', 'Is a test required when obtaining a Nepali driving licence on the basis of a foreign national licence?', ['Chapter 4, Section 52'], ['ain_ch4_५२'], ['ain_ch4_५३', 'ain_ch4_४९']),
    (60, 'driver_licence', 'direct', 'अन्तर्राष्ट्रिय चालक अनुमतिपत्र भएको व्यक्तिले नेपालमा सवारी चलाउन पाउँछ?', 'May a holder of an international driving permit drive in Nepal?', ['Chapter 4, Section 53'], ['ain_ch4_५३'], ['ain_ch4_५२', 'ain_ch4_५४']),
    (61, 'driver_licence', 'direct', 'मसँग मोटरसाइकलको लाइसेन्स छ; अर्को किसिमको सवारी समावेश गर्न के गर्नुपर्छ?', 'I already hold a motorcycle licence; how do I add a different vehicle class?', ['Chapter 4, Section 55'], ['ain_ch4_५५'], ['ain_ch4_४८', 'ain_ch4_५६']),
    (62, 'driver_licence', 'direct', 'तोकिएको समयसम्म चालक अनुमतिपत्र नवीकरण नगरे स्वतः रद्द हुन्छ?', 'Is a driving licence automatically cancelled after failure to renew within the prescribed period?', ['Chapter 4, Section 57'], ['ain_ch4_५७'], ['ain_ch4_५६', 'ain_ch4_६१']),
    (63, 'driver_licence', 'direct', 'चालक अनुमतिपत्र नवीकरण गर्दा स्वास्थ्यसम्बन्धी कुन प्रमाणपत्र पेश गर्नुपर्छ?', 'What medical certificate must be submitted when renewing a driving licence?', ['Chapter 4, Section 58'], ['ain_ch4_५८'], ['ain_ch4_४८', 'ain_ch4_५६']),
    (64, 'driver_licence', 'direct', 'चालकको बसोबासको ठेगाना परिवर्तन भए लाइसेन्ससम्बन्धी सूचना कसलाई दिने?', 'Whom must a licensed driver notify if their residential address changes?', ['Chapter 4, Section 59'], ['ain_ch4_५९'], ['ain_ch3_३६', 'ain_ch5_७०']),
    (65, 'driver_licence', 'direct', 'अधिकारीले चालक अनुमतिपत्र निलम्बन गर्न सक्ने अवस्था के हुन्?', 'When may an official suspend a driving licence?', ['Chapter 4, Section 60'], ['ain_ch4_६०'], ['ain_ch4_५७', 'ain_ch4_६१']),
    (66, 'driver_licence', 'direct', 'कुन अवस्थामा चालक अनुमतिपत्र खारेज गर्न सकिन्छ?', 'Under what circumstances can a driving licence be revoked?', ['Chapter 4, Section 61'], ['ain_ch4_६१'], ['ain_ch4_५७', 'ain_ch4_६०']),
    (67, 'driver_licence', 'direct', 'चालक अनुमतिपत्र हराएपछि त्यसको प्रतिलिपि कसरी लिने?', 'How can a replacement copy of a lost driving licence be obtained?', ['Chapter 4, Section 62'], ['ain_ch4_६२'], ['ain_ch3_४३', 'ain_ch5_७३']),
    (68, 'conductor_licence', 'direct', 'परिचालकको अनुमतिपत्र नलिई बसमा परिचालकको काम गर्न पाइन्छ?', "May someone work as a bus conductor without a conductor's licence?", ['Chapter 5, Section 63'], ['ain_ch5_६३'], ['ain_ch4_४५', 'ain_ch5_६४']),
    (69, 'conductor_licence', 'direct', 'बसका मालिकले परिचालक अनुमतिपत्र नभएको व्यक्तिलाई काममा लगाउन मिल्छ?', "May a bus owner employ someone as a conductor if the person has no conductor's licence?", ['Chapter 5, Section 64'], ['ain_ch5_६४'], ['ain_ch4_४६', 'ain_ch5_६३']),
    (70, 'conductor_licence', 'direct', 'परिचालक अनुमतिपत्र प्राप्त गर्न अयोग्य मानिने व्यक्ति को हुन्?', "Who is ineligible to obtain a conductor's licence?", ['Chapter 5, Section 65'], ['ain_ch5_६५'], ['ain_ch4_४७', 'ain_ch5_६६']),
    (71, 'conductor_licence', 'direct', 'बस परिचालकको अनुमतिपत्र प्राप्त गर्न कसरी दरखास्त दिने?', "How must someone apply for a bus conductor's licence?", ['Chapter 5, Section 66'], ['ain_ch5_६६'], ['ain_ch4_४८', 'ain_ch5_६७']),
    (72, 'conductor_licence', 'direct', 'परिचालक अनुमतिपत्रका लागि निवेदन परेपछि अनुमतिपत्र कसरी जारी गरिन्छ?', "How is a conductor's licence issued after receiving an application?", ['Chapter 5, Section 67'], ['ain_ch5_६७'], ['ain_ch4_५०', 'ain_ch5_६६']),
    (73, 'conductor_licence', 'direct', 'परिचालकको अनुमतिपत्रको म्याद सकिँदा नवीकरण गर्ने व्यवस्था के छ?', 'How does a conductor renew an expiring licence?', ['Chapter 5, Section 68'], ['ain_ch5_६८'], ['ain_ch4_५६', 'ain_ch5_६९']),
    (74, 'conductor_licence', 'direct', 'परिचालक अनुमतिपत्र समयमा नवीकरण नगरे कहिले स्वतः रद्द हुन्छ?', "When is a conductor's licence automatically cancelled for non-renewal?", ['Chapter 5, Section 69'], ['ain_ch5_६९'], ['ain_ch4_५७', 'ain_ch5_६८']),
    (75, 'conductor_licence', 'direct', 'परिचालकको ठेगाना फेरिएपछि कसलाई जानकारी गराउनुपर्छ?', 'Whom must a licensed conductor inform when changing address?', ['Chapter 5, Section 70'], ['ain_ch5_७०'], ['ain_ch3_३६', 'ain_ch4_५९']),
    (76, 'conductor_licence', 'direct', 'परिचालक अनुमतिपत्र निलम्बन गर्ने कानुनी आधार के हो?', "What are the legal grounds for suspending a conductor's licence?", ['Chapter 5, Section 71'], ['ain_ch5_७१'], ['ain_ch4_६०', 'ain_ch5_७२']),
    (77, 'conductor_licence', 'direct', 'परिचालक अनुमतिपत्र कुन अवस्थामा खारेज गर्न सकिन्छ?', "When may a conductor's licence be revoked?", ['Chapter 5, Section 72'], ['ain_ch5_७२'], ['ain_ch4_६१', 'ain_ch5_७१']),
    (78, 'conductor_licence', 'direct', 'बस परिचालकको अनुमतिपत्र हराएमा प्रतिलिपि कसरी पाउने?', "How can a lost conductor's licence be replaced?", ['Chapter 5, Section 73'], ['ain_ch5_७३'], ['ain_ch4_६२', 'ain_ch5_६८']),
    (79, 'route_permit', 'direct', 'यातायात सेवा सञ्चालन हुने बाटो कसले निर्धारण गर्न सक्छ?', 'Who has authority to designate routes for transport services?', ['Chapter 6, Section 74'], ['ain_ch6_७४'], ['ain_ch6_७५', 'ain_ch7_११५']),
    (80, 'route_permit', 'direct', 'बाटो इजाजतपत्रको दरखास्त स्वीकृत भएपछि अधिकारीले के जारी गर्नुपर्छ?', 'What must the authority issue after approving a route permit application?', ['Chapter 6, Section 77'], ['ain_ch6_७७'], ['ain_ch6_७६', 'ain_ch6_७८']),
    (81, 'route_permit', 'direct', 'बाटो इजाजतपत्र दिनुअघि बीमा र जाँचपासलगायत के कुरा जाँच्नुपर्छ?', 'What compliance checks, including insurance and fitness certification, precede a route permit?', ['Chapter 6, Section 78'], ['ain_ch6_७८'], ['ain_ch6_७६', 'ain_ch6_७७']),
    (82, 'route_permit', 'direct', 'पहिलेको इजाजतपत्रमा लेखिएको बाटोको सट्टा नयाँ बाटो प्रयोग गर्न के गर्नुपर्छ?', 'What must a transport operator do to replace its permitted route with another one?', ['Chapter 6, Section 79'], ['ain_ch6_७९'], ['ain_ch6_८०', 'ain_ch6_८१']),
    (83, 'route_permit', 'direct', 'एउटै सार्वजनिक सवारीलाई एकभन्दा बढी बाटोको इजाजतपत्र दिन मिल्छ?', 'May a single public vehicle receive permits for multiple routes?', ['Chapter 6, Section 80'], ['ain_ch6_८०'], ['ain_ch6_७९', 'ain_ch6_८१']),
    (84, 'route_permit', 'direct', 'एक पटकको विशेष यात्राका लागि पटके बाटो इजाजतपत्र कसरी पाइन्छ?', 'How can a temporary one-trip route permit be obtained?', ['Chapter 6, Section 81'], ['ain_ch6_८१'], ['ain_ch6_७६', 'ain_ch6_८०']),
    (85, 'route_permit', 'direct', 'कुन अवस्थामा सार्वजनिक सवारीलाई बाटो इजाजतपत्र दिन अस्वीकार गर्न सकिन्छ?', 'When can a route permit for a public vehicle be refused?', ['Chapter 6, Section 82'], ['ain_ch6_८२'], ['ain_ch6_७७', 'ain_ch6_७८']),
    (86, 'route_permit', 'direct', 'म्यादभित्र बाटो इजाजतपत्र नवीकरण नगर्दा कहिले स्वतः रद्द हुन्छ?', 'When does a route permit lapse automatically for non-renewal?', ['Chapter 6, Section 84'], ['ain_ch6_८४'], ['ain_ch6_८३', 'ain_ch6_८७']),
    (87, 'route_permit', 'direct', 'नवीकरण नभएर रद्द भएको बाटो इजाजतपत्र फेरि लिन सकिन्छ?', 'Can a new route permit be obtained after the previous one lapsed for non-renewal?', ['Chapter 6, Section 85'], ['ain_ch6_८५'], ['ain_ch6_८३', 'ain_ch6_८४']),
    (88, 'route_permit', 'direct', 'गाडी चलाउन नसक्ने भए बाटो इजाजतपत्र स्थगित गर्ने व्यवस्था के छ?', 'What is the provision for suspending the route permit of a vehicle that cannot operate?', ['Chapter 6, Section 86'], ['ain_ch6_८६'], ['ain_ch6_८४', 'ain_ch6_८७']),
    (89, 'route_permit', 'direct', 'अधिकारीले कुन अवस्थामा बाटो इजाजतपत्र रद्द गर्न सक्छ?', 'Under what conditions can an authority cancel a route permit?', ['Chapter 6, Section 87'], ['ain_ch6_८७'], ['ain_ch6_८४', 'ain_ch6_८६']),
    (90, 'route_permit', 'direct', 'बाटो इजाजतपत्र हराए वा नष्ट भए त्यसको प्रतिलिपि कसरी प्राप्त गर्ने?', 'How can a lost or destroyed route permit be replaced?', ['Chapter 6, Section 88'], ['ain_ch6_८८'], ['ain_ch3_४३', 'ain_ch4_६२']),
    (91, 'fitness_test', 'direct', 'यातायात सेवा सञ्चालन गर्न सार्वजनिक सवारीको जाँचपास अनिवार्य छ?', 'Must a public vehicle undergo a fitness inspection before operating a transport service?', ['Chapter 6, Section 89'], ['ain_ch6_८९'], ['ain_ch6_९०', 'ain_ch6_९१']),
    (92, 'fitness_test', 'direct', 'सवारीको जाँचपास गराउन कसरी दरखास्त पेश गर्नुपर्छ?', 'How must an application for a vehicle fitness inspection be submitted?', ['Chapter 6, Section 90'], ['ain_ch6_९०'], ['ain_ch6_८९', 'ain_ch6_९१']),
    (93, 'fitness_test', 'direct', 'प्राविधिक जाँचमा योग्य देखिएको सवारीलाई कुन प्रमाणपत्र दिइन्छ?', 'What certificate is given when a vehicle passes its technical fitness inspection?', ['Chapter 6, Section 91'], ['ain_ch6_९१'], ['ain_ch6_९०', 'ain_ch6_९२']),
    (94, 'fitness_test', 'direct', 'जाँचपास प्रमाणपत्रको अवधि सकिनुअघि वा सकिएपछि पुनः जाँचपास गर्ने व्यवस्था के छ?', "What are the rules for repeat vehicle fitness testing around the certificate's expiry?", ['Chapter 6, Section 92'], ['ain_ch6_९२'], ['ain_ch6_८९', 'ain_ch6_९१']),
    (95, 'transport_service', 'direct', 'यातायात व्यवसाय सञ्चालन गर्न सेवाको नाम पञ्जीकरण आवश्यक छ?', 'Must the name of a transport service be registered before operating the business?', ['Chapter 6, Section 93'], ['ain_ch6_९३'], ['ain_ch6_७५', 'ain_ch6_९४']),
    (96, 'transport_service', 'direct', 'यातायात सेवा सञ्चालन अनुमतिपत्र नवीकरण कसरी गर्नुपर्छ?', 'How must a transport service operating licence be renewed?', ['Chapter 6, Section 94'], ['ain_ch6_९४'], ['ain_ch6_८३', 'ain_ch6_९५']),
    (97, 'transport_service', 'direct', 'यातायात सेवा सञ्चालन अनुमतिपत्र नवीकरण नगरे स्वतः कहिले रद्द हुन्छ?', 'When does a transport service operating licence automatically lapse for non-renewal?', ['Chapter 6, Section 95'], ['ain_ch6_९५'], ['ain_ch6_८४', 'ain_ch6_९४']),
    (98, 'transport_service', 'direct', 'सार्वजनिक यातायातमा यात्रु तथा सामान ढुवानीको भाडा कसले निर्धारण गर्छ?', 'Who determines fares for passengers and goods on public transport?', ['Chapter 6, Section 96'], ['ain_ch6_९६'], []),
    (99, 'transport_service', 'direct', 'सार्वजनिक बसको टिकट बेच्ने कर्मचारीले परिचयपत्र लगाउनु अनिवार्य छ?', 'Must a person selling public bus tickets wear identification?', ['Chapter 6, Section 97'], ['ain_ch6_९७'], ['ain_ch6_९८', 'ain_ch6_१०५']),
    (100, 'transport_service', 'direct', 'यात्री टिकट कुन ढाँचामा जारी गर्नुपर्छ?', 'In what prescribed format must passenger tickets be issued?', ['Chapter 6, Section 98'], ['ain_ch6_९८'], ['ain_ch6_९७', 'ain_ch6_१०५']),
    (101, 'transport_service', 'direct', 'सार्वजनिक मालवाहक सवारीले ढुवानी गर्दा सामानको विवरणसहित कुन कागजात दिनुपर्छ?', 'What document containing details of the consignment must a public goods carrier issue?', ['Chapter 6, Section 99'], ['ain_ch6_९९'], []),
    (102, 'transport_service', 'direct', 'बसमा यात्रा गर्ने यात्रुको सूची कसरी तयार गर्नुपर्छ?', 'How must a passenger list be prepared for transport services?', ['Chapter 6, Section 100'], ['ain_ch6_१००'], ['ain_ch6_९८', 'ain_ch6_१०३']),
    (103, 'transport_service', 'direct', 'यातायात सेवाले यात्रु र सामानलाई गन्तव्यसम्म सुरक्षित पुर्\u200dयाउने जिम्मेवारी कसको हो?', 'Who is responsible for safely delivering passengers and goods to their destination?', ['Chapter 6, Section 101'], ['ain_ch6_१०१'], ['ain_ch6_१०२', 'ain_ch6_११२']),
    (104, 'transport_service', 'direct', 'बसमा तोकिएको सिटभन्दा बढी यात्रु राखेर यात्रा गराउन पाइन्छ?', 'May a public bus carry more passengers than its prescribed seating capacity?', ['Chapter 6, Section 102'], ['ain_ch6_१०२'], ['ain_ch7_११७', 'ain_ch6_१०७']),
    (105, 'transport_service', 'direct', 'लामो यात्रामा यात्रुलाई विश्राम दिने व्यवस्था के छ?', 'What rest breaks must be provided for passengers during a long journey?', ['Chapter 6, Section 103'], ['ain_ch6_१०३'], ['ain_ch6_१०४', 'ain_ch6_१०६']),
    (106, 'transport_service', 'direct', 'लामो दूरीमा सवारी चलाउँदा चालकको पालो फेर्ने व्यवस्था के छ?', 'What does the Act require regarding driver rotation on long journeys?', ['Chapter 6, Section 104'], ['ain_ch6_१०४'], ['ain_ch6_१०३', 'ain_ch7_१४७']),
    (107, 'transport_service', 'direct', 'यात्रीले टिकट नलिई सार्वजनिक सवारीमा यात्रा गर्न मिल्छ?', 'May a passenger travel on public transport without buying a ticket?', ['Chapter 6, Section 105'], ['ain_ch6_१०५'], ['ain_ch6_९७', 'ain_ch6_९८']),
    (108, 'transport_service', 'direct', 'सार्वजनिक यातायातमा बाटोको नक्सा र समयतालिका यात्रुलाई कसरी उपलब्ध गराइन्छ?', 'How must public transport route maps and timetables be made available to passengers?', ['Chapter 6, Section 106'], ['ain_ch6_१०६'], []),
    (109, 'transport_service', 'direct', 'सार्वजनिक बसमा विशेष समूहका यात्रुका लागि सिट सुरक्षित राख्ने व्यवस्था के हो?', 'What seating reservations must public buses provide for designated passenger groups?', ['Chapter 6, Section 107'], ['ain_ch6_१०७'], ['ain_ch6_१०२', 'ain_ch6_११३']),
    (110, 'transport_service', 'direct', 'यात्रीको सुरक्षाका लागि सार्वजनिक सवारीमा सुरक्षाकर्मी राख्न सकिन्छ?', 'May security personnel be placed on a public vehicle for passenger safety?', ['Chapter 6, Section 108'], ['ain_ch6_१०८'], ['ain_ch6_१०७', 'ain_ch6_१०९']),
    (111, 'transport_service', 'direct', 'यात्री, चालक, परिचालक वा सुरक्षाकर्मीसँग कसैले अनुचित व्यवहार गर्न मिल्छ?', 'Is anyone permitted to behave improperly towards passengers, drivers, conductors or security personnel?', ['Chapter 6, Section 109'], ['ain_ch6_१०९'], []),
    (112, 'transport_service', 'direct', 'सार्वजनिक सवारीमा धूम्रपान गर्न पाइन्छ कि पाइँदैन?', 'Is smoking permitted in public vehicles?', ['Chapter 6, Section 110'], ['ain_ch6_११०'], []),
    (113, 'transport_service', 'direct', 'सवारी चलिरहेको बेला चालकसँग कुरा गर्न प्रतिबन्ध छ?', 'Is talking to the driver while a public vehicle is in motion prohibited?', ['Chapter 6, Section 111'], ['ain_ch6_१११'], ['ain_ch7_१२४', 'ain_ch7_१४२']),
    (114, 'transport_service', 'direct', 'यात्रुले बसमा आफ्नो सामान बिर्सेर गएमा फेला परेको सामान कहाँ बुझाउनुपर्छ?', 'Where must property left behind by a passenger on a vehicle be handed in?', ['Chapter 6, Section 112'], ['ain_ch6_११२'], ['ain_ch6_१०१', 'ain_ch7_१२९']),
    (115, 'transport_service', 'direct', 'लोकल सार्वजनिक बस खाली हुँदा यात्रु लिन अस्वीकार गर्न मिल्छ? कुन सेवामा अपवाद छ?', 'May a local public bus refuse a passenger when empty, and which services are exempt?', ['Chapter 6, Section 113'], ['ain_ch6_११३'], ['ain_ch6_१०२', 'ain_ch6_१०९']),
    (116, 'transport_service', 'direct', 'सरकारले यातायात सेवा सञ्चालन गर्न सवारी धनी वा व्यवस्थापकलाई विशेष आदेश दिन सक्छ?', 'Can the government issue a special order to a vehicle owner or manager to operate a transport service?', ['Chapter 6, Section 114'], ['ain_ch6_११४'], ['ain_ch11_१६९', 'ain_ch11_१७६']),
    (117, 'traffic_and_safety', 'direct', 'सार्वजनिक ठाउँमा सवारीको गति सीमा निर्धारण गर्ने अधिकार कसलाई छ?', 'Who has authority to set vehicle speed limits in public places?', ['Chapter 7, Section 115'], ['ain_ch7_११५'], ['ain_ch7_११६', 'ain_ch7_११७']),
    (118, 'traffic_and_safety', 'direct', 'कुनै सार्वजनिक सडकमा सवारीको अधिकतम वजन तोक्न कसले सक्छ?', 'Who can set the maximum vehicle weight allowed in a public place?', ['Chapter 7, Section 116'], ['ain_ch7_११६'], ['ain_ch7_११५', 'ain_ch7_११७']),
    (119, 'traffic_and_safety', 'direct', 'सार्वजनिक सवारीमा मानिसको सङ्ख्या र बोक्न मिल्ने मालको वजन कसले तोक्छ?', 'Who sets the permissible number of people and the weight of goods on a public vehicle?', ['Chapter 7, Section 117'], ['ain_ch7_११७'], ['ain_ch6_१०२', 'ain_ch7_११६']),
    (120, 'traffic_and_safety', 'direct', 'सार्वजनिक सुरक्षाका लागि कुनै ठाउँमा सवारी चलाउन प्रतिबन्ध कसले लगाउन सक्छ?', 'Who can prohibit vehicle use in a public place in the interest of public safety?', ['Chapter 7, Section 118'], ['ain_ch7_११८'], ['ain_ch7_११५', 'ain_ch7_१२०']),
    (121, 'traffic_and_safety', 'direct', 'सडकमा अन्तर्राष्ट्रिय नमुनाका ट्राफिक चिन्ह जडान गर्ने जिम्मेवारी कसको हो?', 'Who is responsible for installing traffic signs conforming to international conventions?', ['Chapter 7, Section 119'], ['ain_ch7_११९'], ['ain_ch7_१२०', 'ain_ch7_१४६']),
    (122, 'traffic_and_safety', 'direct', 'चालकले सडकमा राखिएका ट्राफिक सङ्केत पालना गर्नु अनिवार्य छ?', 'Must drivers obey displayed traffic signs?', ['Chapter 7, Section 120'], ['ain_ch7_१२०'], ['ain_ch7_११९', 'ain_ch7_१३१']),
    (123, 'traffic_and_safety', 'direct', 'सवारी पार्किङ स्थल र बस बिसौनी निर्धारण गर्ने अधिकार कसलाई छ?', 'Who determines designated parking locations and bus stops?', ['Chapter 7, Section 121'], ['ain_ch7_१२१'], ['ain_ch7_१२२', 'ain_ch7_१२५']),
    (124, 'traffic_and_safety', 'direct', 'सडकमा जोखिम हुने गरी सवारी पार्क गरेर छोड्न मिल्छ?', 'May a vehicle be left parked in a manner that creates a road hazard?', ['Chapter 7, Section 122'], ['ain_ch7_१२२'], ['ain_ch7_१२१', 'ain_ch7_१२५']),
    (125, 'traffic_and_safety', 'direct', 'सवारीको यात्रु बस्ने भागबाहेक अन्य भागमा मानिस राख्न मिल्छ?', 'Can people be carried on parts of a vehicle not intended for passengers?', ['Chapter 7, Section 123'], ['ain_ch7_१२३'], ['ain_ch6_१०२', 'ain_ch7_१२४']),
    (126, 'traffic_and_safety', 'direct', 'चालकलाई सवारी चलाउन बाधा पुग्ने काम गर्न मिल्छ?', "Is conduct that obstructs a driver's ability to operate a vehicle permitted?", ['Chapter 7, Section 124'], ['ain_ch7_१२४'], ['ain_ch6_१११', 'ain_ch7_१२३']),
    (127, 'traffic_and_safety', 'direct', 'सडकमा सवारी आवागमनमा बाधा पार्ने कार्य गर्न मिल्छ?', 'Is it permitted to obstruct vehicle movement on the road?', ['Chapter 7, Section 125'], ['ain_ch7_१२५'], ['ain_ch7_१२२', 'ain_ch7_१२८']),
    (128, 'traffic_and_safety', 'direct', 'सार्वजनिक स्थानमा खाल्टो खन्दा सुरक्षाका लागि कुन चिन्ह राख्नुपर्छ?', 'What warning markers must be placed when digging a hole in a public place?', ['Chapter 7, Section 126'], ['ain_ch7_१२६'], ['ain_ch7_११९', 'ain_ch7_१२७']),
    (129, 'traffic_and_safety', 'direct', 'खतरापूर्ण मालसामान ढुवानी गर्ने ट्रकमा कस्तो सूचना चिन्ह राख्नुपर्छ?', 'What warning sign must be displayed on a public goods vehicle carrying hazardous cargo?', ['Chapter 7, Section 127'], ['ain_ch7_१२७'], ['ain_ch7_१२६', 'ain_ch7_११६']),
    (130, 'traffic_and_safety', 'direct', 'सवारीलाई जबरजस्ती बाटो परिवर्तन गराउन वा यात्रुलाई बन्धक बनाउन पाइन्छ?', 'Is forcibly diverting a vehicle or holding its passengers hostage prohibited?', ['Chapter 7, Section 128'], ['ain_ch7_१२८'], ['ain_ch7_१२५', 'ain_ch11_१६५']),
    (131, 'traffic_and_safety', 'direct', 'दुर्घटनामा परेका यात्रुलाई चोट पुर्\u200dयाउने वा उनीहरूको सामान लुट्न नपाउने व्यवस्था के छ?', 'What provision prohibits harming accident victims or taking their belongings?', ['Chapter 7, Section 129'], ['ain_ch7_१२९'], ['ain_ch7_१३३', 'ain_ch11_१६५']),
    (132, 'traffic_and_safety', 'direct', 'सवारी चलाउँदा हेल्मेट र सुरक्षापेटी लगाउनुपर्ने व्यवस्था के छ?', 'What requirements apply to wearing helmets and seat belts while travelling in vehicles?', ['Chapter 7, Section 130'], ['ain_ch7_१३०'], []),
    (133, 'traffic_and_safety', 'direct', 'प्रहरीले जाँच गर्न माग्दा चालक अनुमतिपत्र देखाउनुपर्छ?', 'Must a driver show a driving licence when police request it?', ['Chapter 7, Section 131'], ['ain_ch7_१३१'], ['ain_ch7_१३२', 'ain_ch7_१३९']),
    (134, 'traffic_and_safety', 'direct', 'प्रहरीले रोक्न सङ्केत गर्दा चालकले सवारी रोक्नुपर्छ?', 'Must a driver stop a vehicle when signalled to stop by police?', ['Chapter 7, Section 132'], ['ain_ch7_१३२'], ['ain_ch7_१३१', 'ain_ch7_१२०']),
    (135, 'traffic_and_safety', 'direct', 'सवारी दुर्घटनामा मानिस घाइते भए चालकले तत्काल के गर्नुपर्छ?', 'What must a driver do immediately if someone is injured in a road accident?', ['Chapter 7, Section 133'], ['ain_ch7_१३३'], ['ain_ch7_१३४', 'ain_ch7_१४५']),
    (136, 'traffic_and_safety', 'direct', 'दुर्घटनामा परेको सवारीको निरीक्षण प्रहरीले कसरी गर्न सक्छ?', 'How may police inspect a vehicle involved in an accident?', ['Chapter 7, Section 134'], ['ain_ch7_१३४'], ['ain_ch7_१३३', 'ain_ch7_१४०']),
    (137, 'traffic_and_safety', 'direct', 'सवारी सडकको कुन दिशातर्फ चलाउनुपर्ने कानुनी व्यवस्था छ?', 'On which side of the roadway must vehicles be driven?', ['Chapter 7, Section 135'], ['ain_ch7_१३५'], []),
    (138, 'traffic_and_safety', 'direct', 'पैदलयात्रीले सडकमा कहाँबाट हिँड्नुपर्छ?', 'Where must pedestrians walk along a road?', ['Chapter 7, Section 136'], ['ain_ch7_१३६'], ['ain_ch7_१३७']),
    (139, 'traffic_and_safety', 'direct', 'पैदलयात्रीले सडक काट्न कुन ठाउँ प्रयोग गर्नुपर्छ?', 'Where must a pedestrian cross a road?', ['Chapter 7, Section 137'], ['ain_ch7_१३७'], ['ain_ch7_१३६']),
    (140, 'traffic_and_safety', 'direct', 'सडकमा पाल्तु पशुपन्छी छाड्ने सम्बन्धमा के प्रतिबन्ध छ?', 'What restriction applies to letting domestic animals loose on roads?', ['Chapter 7, Section 138'], ['ain_ch7_१३८'], []),
    (141, 'traffic_and_safety', 'direct', 'प्रहरी वा यातायात निरीक्षकले सवारीको विवरण माग्दा धनीले दिनुपर्छ?', 'Must a vehicle owner supply vehicle information requested by police or a transport inspector?', ['Chapter 7, Section 139'], ['ain_ch7_१३९'], ['ain_ch7_१३१', 'ain_ch7_१४०']),
    (142, 'traffic_and_safety', 'direct', 'ऐन र नियमको पालना जाँच गर्न घुम्ती निरीक्षण कसले गर्न सक्छ?', 'Who may conduct mobile inspections to verify compliance with the Act and regulations?', ['Chapter 7, Section 140'], ['ain_ch7_१४०'], ['ain_ch7_१३९', 'ain_ch9_१५७']),
    (143, 'traffic_and_safety', 'direct', 'चालकले आफ्नो लाइसेन्स अरू व्यक्तिलाई प्रयोग गर्न दिन मिल्छ?', 'May a driver lend their own driving licence to another person?', ['Chapter 7, Section 141'], ['ain_ch7_१४१'], ['ain_ch4_४५', 'ain_ch4_४६']),
    (144, 'traffic_and_safety', 'direct', 'मादक पदार्थ वा लागू पदार्थ सेवन गरेर सवारी चलाउन पाइन्छ?', 'Is driving after consuming alcohol or narcotic substances prohibited?', ['Chapter 7, Section 142'], ['ain_ch7_१४२'], ['ain_ch7_१४७', 'ain_ch4_६०']),
    (145, 'traffic_and_safety', 'direct', 'रातिको समयमा सवारी चलाउँदा बत्ती बाल्नु अनिवार्य छ?', 'Must vehicle lights be used when driving at night?', ['Chapter 7, Section 143'], ['ain_ch7_१४३'], []),
    (146, 'traffic_and_safety', 'direct', 'यान्त्रिक अवस्था ठीक नभएको सवारी सडकमा चलाउन मिल्छ?', 'May an unroadworthy vehicle be driven on the road?', ['Chapter 7, Section 144'], ['ain_ch7_१४४'], ['ain_ch3_१७', 'ain_ch6_८९']),
    (147, 'traffic_and_safety', 'direct', 'दुर्घटनामा परेको अर्को सवारी र त्यसका यात्रुलाई सहयोग गर्नुपर्ने व्यवस्था के हो?', 'What duty is imposed on other vehicles to assist an accident vehicle and its passengers?', ['Chapter 7, Section 145'], ['ain_ch7_१४५'], ['ain_ch7_१३३', 'ain_ch7_१३४']),
    (148, 'traffic_and_safety', 'direct', 'ट्राफिक सङ्केतबारे सर्वसाधारणलाई जनचेतना कार्यक्रम सञ्चालन गर्ने जिम्मेवारी कसको हो?', 'Who must arrange public awareness programmes about traffic signs to prevent accidents?', ['Chapter 7, Section 146'], ['ain_ch7_१४६'], ['ain_ch7_११९', 'ain_ch7_१२०']),
    (149, 'traffic_and_safety', 'direct', 'लापरवाहीपूर्वक सवारी चलाउन नपाउने कानुनी व्यवस्था के हो?', 'What provision prohibits careless driving?', ['Chapter 7, Section 147'], ['ain_ch7_१४७'], ['ain_ch7_१४२', 'ain_ch10_१६१']),
    (150, 'insurance', 'direct', 'प्रत्येक सवारीको बीमा गर्नुपर्ने र बीमा नभए दर्ता नवीकरणमा पर्ने असर के हो?', 'What does the Act require about insuring vehicles and registration renewal when uninsured?', ['Chapter 8, Section 148'], ['ain_ch8_१४८'], ['ain_ch8_१४९', 'ain_ch8_१५०']),
    (151, 'insurance', 'direct', 'सार्वजनिक सवारीमा कार्यरत चालक, परिचालक र अन्य कर्मचारीको बीमा कसले गराउनुपर्छ?', 'Who must insure drivers, conductors and other employees working on public vehicles?', ['Chapter 8, Section 149'], ['ain_ch8_१४९'], ['ain_ch8_१४८', 'ain_ch8_१५०']),
    (152, 'insurance', 'direct', 'सार्वजनिक यातायातमा यात्रुको व्यक्तिगत सामान वा गुन्टाको बीमासम्बन्धी व्यवस्था के हो?', "What insurance is required for passengers' personal luggage on public transport?", ['Chapter 8, Section 151'], ['ain_ch8_१५१'], ['ain_ch8_१५०', 'ain_ch8_१५२']),
    (153, 'insurance', 'direct', 'सवारी दुर्घटनाले तेस्रो पक्षको व्यक्ति वा सम्पत्तिलाई क्षति पुर्\u200dयाए कुन बीमा लागू हुन्छ?', 'What type of insurance covers injury or property damage to third parties caused by a vehicle accident?', ['Chapter 8, Section 152'], ['ain_ch8_१५२'], ['ain_ch8_१४९', 'ain_ch8_१५०']),
    (154, 'transport_administration', 'direct', 'यातायात व्यवस्था विभागका विकास, व्यवस्थापन र निरीक्षणसम्बन्धी अधिकार के के हुन्?', "What are the Department of Transport Management's functions and powers for development, management and inspection?", ['Chapter 9, Section 153'], ['ain_ch9_१५३'], ['ain_ch9_१५४', 'ain_ch9_१५५']),
    (155, 'transport_administration', 'direct', 'यातायात व्यवस्थापन समितिको गठन तथा सदस्य संरचना कस्तो हुन्छ?', 'How is a Transport Management Committee constituted and who are its members?', ['Chapter 9, Section 154'], ['ain_ch9_१५४'], ['ain_ch9_१५३', 'ain_ch9_१५५']),
    (156, 'transport_administration', 'direct', 'यातायात व्यवस्थापन समितिले बाटो, भाडा र सेवा व्यवस्थापनमा के काम गर्छ?', 'What functions does a Transport Management Committee perform in route, fare and service management?', ['Chapter 9, Section 155'], ['ain_ch9_१५५'], ['ain_ch9_१५३', 'ain_ch9_१५४']),
    (157, 'transport_administration', 'direct', 'चालक तथा परिचालक अनुमतिपत्रको परीक्षा सञ्चालन गर्न कुन समिति गठन हुन्छ?', 'What committee is formed to conduct driver and conductor licensing examinations?', ['Chapter 9, Section 156'], ['ain_ch9_१५६'], ['ain_ch9_१५४', 'ain_ch9_१५७']),
    (158, 'transport_administration', 'direct', 'सवारीले ऐन र नियम पालना गरे नगरेको अनुगमन गर्न यातायात निरीक्षक कसले नियुक्त गर्छ?', 'Who may appoint transport inspectors to monitor compliance with the Act and regulations?', ['Chapter 9, Section 157'], ['ain_ch9_१५७'], ['ain_ch7_१४०', 'ain_ch9_१५८']),
    (159, 'transport_administration', 'direct', 'यातायात निरीक्षकलाई सवारीका कागजात, जाँचपास र बाटो इजाजतपत्र जाँच्ने के अधिकार छ?', 'What powers do transport inspectors have to inspect documents, fitness certificates and route permits?', ['Chapter 9, Section 158'], ['ain_ch9_१५८'], ['ain_ch9_१५७', 'ain_ch10_१६४']),
    (160, 'transport_administration', 'direct', 'सवारी चालक तालिम केन्द्र वा अटोमोबाइल वर्कसप खोल्न अनुमति लिनुपर्छ?', 'Is permission needed to open a driver training centre or automobile workshop?', ['Chapter 9, Section 159'], ['ain_ch9_१५९'], []),
    (161, 'penalties', 'direct', 'अर्कै नम्बर प्लेट राखी सवारी चलाउनेलगायत ऐन उल्लङ्घनमा सामान्य दण्ड सजाय के हुन्छ?', 'What general penalties apply to violations such as using a false vehicle number plate?', ['Chapter 10, Section 160'], ['ain_ch10_१६०'], ['ain_ch10_१६१', 'ain_ch10_१६४']),
    (162, 'penalties', 'direct', 'सवारी दुर्घटनाबाट मानिसको अङ्गभङ्ग भए चालकलाई हुने सजायको व्यवस्था के छ?', 'What penalties apply when a vehicle accident causes permanent bodily injury?', ['Chapter 10, Section 162'], ['ain_ch10_१६२'], ['ain_ch10_१६१', 'ain_ch10_१६३']),
    (163, 'penalties', 'direct', 'सवारी दुर्घटनामा मृत्यु वा चोटपटक भए घा खर्च, काजकिरिया खर्च र क्षतिपूर्ति कसरी भराइन्छ?', 'How are medical expenses, funeral expenses and compensation recovered after a vehicle accident?', ['Chapter 10, Section 163'], ['ain_ch10_१६३'], ['ain_ch10_१६१', 'ain_ch10_१६२']),
    (164, 'penalties', 'direct', 'यातायात निरीक्षक वा प्रहरीले कुन उल्लङ्घनमा घटनास्थलमै सजाय गर्न सक्छ?', 'For which violations can police or a transport inspector impose an immediate penalty?', ['Chapter 10, Section 164'], ['ain_ch10_१६४'], ['ain_ch10_१६०', 'ain_ch9_१५८']),
    (165, 'miscellaneous_and_appeals', 'direct', 'कसैले बस तोडफोड गर्ने वा यात्रु तथा कर्मचारीलाई हानि पुर्\u200dयाउन मिल्छ?', 'Is it permitted to vandalise a vehicle or harm its passengers and employees?', ['Chapter 11, Section 165'], ['ain_ch11_१६५'], ['ain_ch7_१२९', 'ain_ch7_१२८']),
    (166, 'miscellaneous_and_appeals', 'direct', 'चालकले तिर्नुपर्ने जरिवाना वा क्षतिपूर्ति कुन परिस्थितिमा सवारी धनीले तिर्नुपर्छ?', 'When must the vehicle owner or manager pay the fine or compensation owed by a driver?', ['Chapter 11, Section 166'], ['ain_ch11_१६६'], ['ain_ch10_१६३', 'ain_ch11_१६७']),
    (167, 'miscellaneous_and_appeals', 'direct', 'चालकको नियन्त्रणबाहिरको परिस्थितिबाट दुर्घटना हुँदा कुन अवस्थामा सजाय हुँदैन?', 'When is a driver exempt from punishment for an accident beyond their control?', ['Chapter 11, Section 167'], ['ain_ch11_१६७'], ['ain_ch10_१६१', 'ain_ch10_१६२']),
    (168, 'miscellaneous_and_appeals', 'direct', 'यातायात सेवा स्वच्छ प्रतिस्पर्धाका आधारमा सञ्चालन गर्नुपर्ने व्यवस्था के छ?', 'What does the Act provide about operating transport services on a fair competitive basis?', ['Chapter 11, Section 168'], ['ain_ch11_१६८'], []),
    (169, 'miscellaneous_and_appeals', 'direct', 'यातायात व्यवसाय र सेवालाई प्रभावकारी बनाउन कसले व्यवसायीलाई निर्देशन दिन सक्छ?', 'Who may issue directions to transport operators to make services more effective and accessible?', ['Chapter 11, Section 169'], ['ain_ch11_१६९'], ['ain_ch6_११४', 'ain_ch11_१७०']),
    (170, 'miscellaneous_and_appeals', 'direct', 'विभाग वा अधिकार प्राप्त अधिकारीले आफ्नो अधिकार अरू अधिकारीलाई प्रत्यायोजन गर्न सक्छ?', 'Can the Department or authorised official delegate its powers to another official or body?', ['Chapter 11, Section 170'], ['ain_ch11_१७०'], ['ain_ch11_१६९', 'ain_ch9_१५३']),
    (171, 'miscellaneous_and_appeals', 'direct', 'यातायात निरीक्षक वा विभागको निर्णयमा चित्त नबुझे कहाँ पुनरावेदन गर्ने?', 'Where can a person appeal a decision of a transport inspector or the Department?', ['Chapter 11, Section 171'], ['ain_ch11_१७१'], ['ain_ch11_१७२', 'ain_ch10_१६४']),
    (172, 'miscellaneous_and_appeals', 'direct', 'कसूरको उजुरी र निर्णयउपर पुनरावेदन गर्न तोकिएको हदम्याद के छ?', 'What are the limitation periods for filing a complaint and lodging an appeal?', ['Chapter 11, Section 172'], ['ain_ch11_१७२'], ['ain_ch11_१७१']),
    (173, 'miscellaneous_and_appeals', 'direct', 'ऐन कार्यान्वयनमा अधिकारी वा निरीक्षकले सहयोग माग्दा कसले सहयोग गर्नुपर्छ?', 'Who must assist an authorised officer or inspector when cooperation is requested to enforce the Act?', ['Chapter 11, Section 173'], ['ain_ch11_१७३'], ['ain_ch7_१४५', 'ain_ch11_१७०']),
    (174, 'miscellaneous_and_appeals', 'direct', 'दर्ता वा चालक अनुमतिपत्र नचाहिने सवारीका चालकले पनि ट्राफिक सङ्केत पालना गर्नुपर्छ?', 'Must drivers of vehicles exempt from registration or licensing still obey traffic signs?', ['Chapter 11, Section 174'], ['ain_ch11_१७४'], ['ain_ch7_१२०', 'ain_ch4_४५']),
    (175, 'miscellaneous_and_appeals', 'direct', 'असल नियतले कर्तव्यपालन गर्दा अधिकारीलाई व्यक्तिगत रूपमा जवाफदेही ठहराउन मिल्छ?', 'Can an official be held personally liable for acts done in good faith while performing statutory duties?', ['Chapter 11, Section 175'], ['ain_ch11_१७५'], ['ain_ch11_१६७']),
    (176, 'miscellaneous_and_appeals', 'direct', 'नेपाल सरकारले कुनै सवारीलाई ऐनको व्यवस्था केही समय लागू नहुने छुट दिन सक्छ?', 'May the government temporarily exempt a vehicle from specified provisions of the Act?', ['Chapter 11, Section 176'], ['ain_ch11_१७६'], ['ain_ch6_११४', 'ain_ch11_१७७']),
    (177, 'miscellaneous_and_appeals', 'direct', 'सवारी दुर्घटनामा ज्यान वा अङ्गभङ्गसम्बन्धी मुद्दामा वादी को हुन्छ?', 'Who is the plaintiff in cases concerning death or maiming under the vehicle accident provisions?', ['Chapter 11, Section 176क'], ['ain_ch11_१७६क'], ['ain_ch10_१६१', 'ain_ch10_१६२']),
    (178, 'miscellaneous_and_appeals', 'direct', 'ऐन कार्यान्वयन गर्दा बाधा अड्काउ परे नेपाल सरकारले कसरी फुकाउन सक्छ?', 'How may the government remove difficulties arising in implementing the Act?', ['Chapter 11, Section 177'], ['ain_ch11_१७७'], ['ain_ch11_१७६', 'ain_ch11_१७९']),
    (179, 'miscellaneous_and_appeals', 'direct', 'ऐनका अनुसूची परिवर्तन गर्न नेपाल सरकारले के प्रक्रिया अपनाउन सक्छ?', "How may the government amend the Act's schedules?", ['Chapter 11, Section 178'], ['ain_ch11_१७८'], ['ain_ch11_१७७', 'ain_ch11_१७९']),
    (180, 'miscellaneous_and_appeals', 'direct', 'यस ऐनको उद्देश्य कार्यान्वयनका लागि नियम बनाउने अधिकार कसलाई छ?', 'Who has the power to make rules to implement the purposes of the Act?', ['Chapter 11, Section 179'], ['ain_ch11_१७९'], ['ain_ch11_१७८']),
    (181, 'miscellaneous_and_appeals', 'direct', 'पुराना सवारी ऐन र राष्ट्रिय यातायात व्यवस्था ऐनअन्तर्गत भएका कामको कानुनी मान्यता के हुन्छ?', 'What happens to actions taken under the repealed vehicle and national transport laws?', ['Chapter 11, Section 180'], ['ain_ch11_१८०'], ['ain_ch11_१७९']),
    (182, 'driver_licence', 'scenario', 'मेरो छोरा १६ वर्षको छ। मोटरसाइकल चलाउने लाइसेन्सका लागि उमेरको योग्यता पुग्छ?', 'My son is 16. Does he meet the age requirement for a motorcycle licence?', ['Chapter 4, Section 47'], ['ain_ch4_४७'], ['ain_ch4_४९', 'ain_ch4_५१']),
    (183, 'driver_licence', 'scenario', 'नयाँ लाइसेन्स पाएको वर्षमा धेरै पटक नियम उल्लङ्घन गरेको छु। स्थायी लाइसेन्समा परिवर्तन गर्ने सर्त के छन्?', 'I violated traffic rules several times in my first year with a licence. What conditions apply to conversion to a permanent licence?', ['Chapter 4, Section 51'], ['ain_ch4_५१'], ['ain_ch4_५०', 'ain_ch4_५४']),
    (184, 'vehicle_registration', 'scenario', 'अर्को क्षेत्रमा दर्ता भएको निजी गाडी एक वर्षभन्दा बढी नयाँ क्षेत्रमा राखेर चलाउने योजना छ। सरुवा दर्ता गर्न के चाहिन्छ?', 'I plan to keep and drive my privately registered car in a new region for more than a year. What is required to transfer registration?', ['Chapter 3, Section 27'], ['ain_ch3_२७'], ['ain_ch3_२५', 'ain_ch3_२६']),
    (185, 'vehicle_registration', 'scenario', 'दुर्घटनाका कारण मेरो गाडी १४ महिनासम्म चल्न सकेन। त्यो अवधिको दर्ता नवीकरण शुल्क मिनाहा गर्ने प्रावधान कहाँ छ?', 'My car was unusable for 14 months after an accident. What provision allows a waiver of registration renewal fees for that period?', ['Chapter 3, Section 42'], ['ain_ch3_४२'], ['ain_ch3_३१', 'ain_ch3_३५']),
    (186, 'driver_licence', 'scenario', 'मसँग विदेशी देशको घरेलु गाडी चलाउने लाइसेन्स छ, अन्तर्राष्ट्रिय परमिट होइन। नेपाली लाइसेन्स लिन फेरि परीक्षा दिनुपर्छ?', 'I hold a foreign domestic driving licence, not an international permit. Do I have to take another test for a Nepali licence?', ['Chapter 4, Section 52'], ['ain_ch4_५२'], ['ain_ch4_५३', 'ain_ch4_४९']),
    (187, 'route_permit', 'scenario', 'एउटा बसले विशेष कामका लागि सात दिनभन्दा नबढ्ने गरी आफ्नो नियमित रुटभन्दा बाहिर चल्न चाहन्छ। कुन किसिमको इजाजतपत्र चाहिन्छ?', 'A bus needs to travel outside its normal route for a special job lasting no more than seven days. What type of permit does it need?', ['Chapter 6, Section 81'], ['ain_ch6_८१'], ['ain_ch6_७९', 'ain_ch6_८०']),
    (188, 'transport_service', 'scenario', 'बसबाट ओर्लिएका यात्रुको झोला कर्मचारीले भेट्यो। कसलाई कति समयभित्र बुझाउनु पर्छ?', 'A bus employee finds a bag left by a passenger. To whom must it be handed in, and by when?', ['Chapter 6, Section 112'], ['ain_ch6_११२'], ['ain_ch6_१०१', 'ain_ch7_१२९']),
    (189, 'transport_service', 'scenario', 'लामो दूरीको बसमा एउटै चालकले लगातार धेरै घण्टा गाडी चलाइरहेको छ। न्यूनतम चालक सङ्ख्या र पालो परिवर्तनको नियम के हो?', 'A long-distance bus has one driver driving continuously for many hours. What are the minimum staffing and driver rotation requirements?', ['Chapter 6, Section 104'], ['ain_ch6_१०४'], ['ain_ch6_१०३', 'ain_ch7_१४७']),
    (190, 'insurance', 'scenario', 'यात्रीको अनिवार्य बीमा नगरिएको बस दुर्घटनामा परेमा यात्रुले पाउने बीमा बराबरको क्षतिपूर्ति कसले तिर्छ?', 'A bus without mandatory passenger insurance is involved in an accident. Who pays compensation equivalent to the passenger insurance amount?', ['Chapter 8, Section 150'], ['ain_ch8_१५०'], ['ain_ch8_१४९', 'ain_ch8_१५१']),
    (191, 'miscellaneous_and_appeals', 'scenario', 'यातायात विभागको निर्णयविरुद्ध अपिल गर्नुपर्ने भए कुन निकायमा जाने?', 'If I need to appeal a decision made by the Department of Transport Management, where do I file it?', ['Chapter 11, Section 171'], ['ain_ch11_१७१'], ['ain_ch11_१७२', 'ain_ch10_१६४']),
    (192, 'multi_evidence', 'multi_evidence', 'लाइसेन्स नलिई गाडी चलाउने व्यक्ति र उसलाई गाडी चलाउन दिने मालिक दुवैलाई लागू हुने प्रतिबन्ध के हुन्?', 'What prohibitions apply both to driving without a licence and to an owner allowing an unlicensed person to drive?', ['Chapter 4, Section 45', 'Chapter 4, Section 46'], ['ain_ch4_४५', 'ain_ch4_४६'], []),
    (193, 'multi_evidence', 'multi_evidence', 'सार्वजनिक बसमा काम गर्ने कर्मचारी र यात्रुका छुट्टाछुट्टै दुर्घटना बीमा दायित्व के हुन्?', 'What are the separate accident insurance obligations for public bus employees and passengers?', ['Chapter 8, Section 149', 'Chapter 8, Section 150'], ['ain_ch8_१४९', 'ain_ch8_१५०'], []),
    (194, 'multi_evidence', 'multi_evidence', 'चालक अनुमतिपत्र कति समय वैध हुन्छ र त्यसको नवीकरण गर्ने प्रक्रिया के हो?', 'How long is a driving licence valid, and what is the renewal procedure?', ['Chapter 4, Section 54', 'Chapter 4, Section 56'], ['ain_ch4_५४', 'ain_ch4_५६'], []),
    (195, 'multi_evidence', 'multi_evidence', 'यातायातसम्बन्धी निर्णयविरुद्ध कहाँ पुनरावेदन गर्ने र कति समयभित्र गर्नुपर्छ?', 'Where can a transport-related decision be appealed, and within what time limit?', ['Chapter 11, Section 171', 'Chapter 11, Section 172'], ['ain_ch11_१७१', 'ain_ch11_१७२'], []),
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
