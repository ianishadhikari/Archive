#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KARYABIDHI (2060) retrieval evaluator — 170 bilingual cases / 340 actual queries.
Expanded from the project's original 64-case evaluator, using the same
common evaluation engine as the improved AIN and NIYAMAWALI scripts.

Covers all 142 supplied source chunks: 129 substantive chunks and 13
empty-body parent/navigation chunks (scored separately). Includes nested
sections, targeted scenario paraphrases, and multi-evidence questions.
No database rebuild or writes to the collection.

Run from the existing karyabidhi_vectordb_project folder:
    python test_chroma_retrieval.py --validate-only
    python test_chroma_retrieval.py
    python test_chroma_retrieval.py --language ne
    python test_chroma_retrieval.py --language en --top-k 10
    python test_chroma_retrieval.py --language both --top-k 10 --quiet

Requires the project requirements for actual retrieval (chromadb and FlagEmbedding).
The --validate-only audit uses only Python's standard library.
Exact-ID retrieval performance is not legal answer correctness.
"""

DOCUMENT_NAME = 'KARYABIDHI (2060)'
REPORT_PREFIX = 'karyabidhi'
COLLECTION_NAME = 'nirdeshika_chunks'

# Each row: ID, topic, question type, Nepali question, English question,
# expected clause labels, all required chunk IDs, nominated confusing IDs.
# Cases 1–64 retain the original numbering; ambiguous labels and wording clarified.
# Corpus labels are static, not generated dynamically from headings at evaluation time.
_RAW_CASES = [
    (1, 'department_staff_duties', 'parent_reference', 'विभागमा कार्यरत कर्मचारीहरूको जिम्मेवारीको विवरण सुरु हुने प्रकरण ८ को मूल शीर्षक के हो?', 'What is the main heading of clause 8 that introduces responsibilities of Department employees?', ['Chapter 2, Clause 8'], ['karya_ch2_८'], []),
    (2, 'office_driver_licence_service', 'parent_reference', 'प्रकरण १४.५ अन्तर्गत नयाँ जारी, वर्ग थप, नवीकरण र प्रतिलिपि सेवाको मूल शीर्षक के हो?', 'What is the main service heading of clause 14.5 covering new licences, category additions, renewals and duplicates?', ['Chapter 5, Clause 14.5'], ['karya_ch5_१४_५'], []),
    (3, 'office_records', 'parent_reference', 'प्रकरण १५ मा कार्यालयको अभिलेख व्यवस्थापनसम्बन्धी मूल शीर्षक के हो?', 'What main heading of clause 15 introduces office record management?', ['Chapter 5, Clause 15'], ['karya_ch5_१५'], []),
    (4, 'multi_evidence', 'multi_evidence', 'विभागमा महानिर्देशक र जनशक्ति व्यवस्थापन शाखाका निर्देशकको छुट्टाछुट्टै जिम्मेवारी के हुन्?', 'What are the separate duties of the Department Director General and the director of the human resource management section?', ['Chapter 2, Clause 8.1', 'Chapter 2, Clause 8.2'], ['karya_ch2_८_१', 'karya_ch2_८_२'], []),
    (5, 'department_staff_duties', 'child', 'महानिर्देशकको जिम्मेवारी के के हुन्?', 'What are the responsibilities of the Director General?', ['Chapter 2, Clause 8.1'], ['karya_ch2_८_१'], []),
    (6, 'department_staff_duties', 'child', 'जनशक्ति व्यवस्थापन शाखाका निर्देशकको जिम्मेवारी के हो?', 'What are the responsibilities of the Director of the Human Resource Management Section?', ['Chapter 2, Clause 8.2'], ['karya_ch2_८_२'], []),
    (7, 'department_staff_duties', 'child', 'सवारी दर्ता तथा परीक्षण व्यवस्थापन शाखाका निर्देशकको जिम्मेवारी के हो?', 'What are the responsibilities of the Director of the Vehicle Registration and Inspection Management Section?', ['Chapter 2, Clause 8.3'], ['karya_ch2_८_३'], []),
    (8, 'department_staff_duties', 'child', 'सवारी तथा सवारी चालक नियमन शाखाका निर्देशकको जिम्मेवारी के हो?', 'What are the responsibilities of the Director of the Vehicle and Driver Regulation Section?', ['Chapter 2, Clause 8.4'], ['karya_ch2_८_४'], []),
    (9, 'office_driver_licence_service', 'nested', 'नयाँ सवारी चालक अनुमतिपत्रको निवेदनदेखि परीक्षा र जारीसम्म कार्यालयको सेवाप्रवाह कसरी हुन्छ?', 'What is the office service workflow from the application for a new driving licence through examination and issue?', ['Chapter 5, Clause 14.5(क)'], ['karya_ch5_१४_५_क'], []),
    (10, 'office_driver_licence_service', 'nested', 'चालक अनुमतिपत्रमा नयाँ वर्ग थप्न निवेदन सफ्टवेयरमा दर्ता भएपछि कार्यालयले के प्रक्रिया अपनाउँछ?', 'What office workflow follows software registration of an application to add a new vehicle category to a driving licence?', ['Chapter 5, Clause 14.5(ख)'], ['karya_ch5_१४_५_ख'], []),
    (11, 'office_driver_licence_service', 'nested', 'कार्यालयमा चालक अनुमतिपत्र नवीकरणको निवेदन परेपछि अभिलेख र दस्तुर जाँच गरी सेवा कसरी दिने?', 'How does the office process a driving licence renewal request after checking records and collecting fees?', ['Chapter 5, Clause 14.5(ग)'], ['karya_ch5_१४_५_ग'], []),
    (12, 'office_driver_licence_service', 'nested', 'सवारी चालक अनुमतिपत्रको प्रतिलिपि कुन कार्यालयबाट जारी गर्नुपर्ने व्यवस्था छ?', 'Which issuing office alone is authorised to provide a duplicate driving licence?', ['Chapter 5, Clause 14.5(ग)'], ['karya_ch5_१४_५_ग'], []),
    (13, 'office_vehicle_registration_service', 'nested', 'नयाँ सवारी दर्ताको निवेदन प्राप्त भएपछि कार्यालयले फाँट र प्राविधिक परीक्षणबीच कसरी सेवा अघि बढाउँछ?', 'How does the office coordinate its registration desk and technical inspection after receiving a new vehicle registration application?', ['Chapter 5, Clause 14.1(क)'], ['karya_ch5_१४_१_क'], []),
    (14, 'office_vehicle_registration_service', 'nested', 'सवारी नामसारीका लागि आवश्यक कागजात प्राप्त भएपछि कार्यालयस्तरको सेवाप्रवाह कसरी हुन्छ?', 'What office service workflow follows receipt of the required documents for vehicle ownership transfer?', ['Chapter 5, Clause 14.1(ख)'], ['karya_ch5_१४_१_ख'], []),
    (15, 'office_vehicle_registration_service', 'nested', 'सवारी दर्ता प्रमाणपत्र नवीकरण गर्ने निवेदन कार्यालयमा परेपछि फाँटबाट के प्रक्रिया अपनाइन्छ?', 'What steps does the office desk undertake after receiving a vehicle registration renewal application?', ['Chapter 5, Clause 14.1(ग)'], ['karya_ch5_१४_१_ग'], []),
    (16, 'office_inspection_service', 'nested', 'सवारी जाँचपासको निवेदन प्राप्त भएपछि कार्यालयको प्राविधिक परीक्षण र प्रमाणपत्र जारी गर्ने सेवाप्रवाह के हो?', 'What service workflow does the office follow for technical inspection and issuance of a vehicle fitness certificate?', ['Chapter 5, Clause 14.2(क)'], ['karya_ch5_१४_२_क'], []),
    (17, 'office_route_service', 'nested', 'नयाँ रुट परमिटको निवेदन कार्यालयमा प्राप्त भएपछि फाँटवालाबाट कागजात रुजु र इजाजत जारी कसरी हुन्छ?', 'How does the route permit desk verify documents and issue a new permit after an application reaches the office?', ['Chapter 5, Clause 14.4(क)'], ['karya_ch5_१४_४_क'], []),
    (18, 'office_records', 'nested', 'चालक अनुमतिपत्र शाखाको फाँटवालाले कुन कागजातको जिम्मा लिनुपर्छ?', 'Which documents must the driving license section staff member be responsible for?', ['Chapter 5, Clause 15.1(छ)'], ['karya_ch5_१५_१_छ'], []),
    (19, 'office_driver_licence_service', 'scenario', 'पहिलो पटक लाइसेन्सको आवेदन स्वीकृत भए फाँटबाट परीक्षा मिति र प्रवेशपत्र कसरी उपलब्ध गराइन्छ?', 'When a first-time licence application is accepted, how does the desk arrange the examination date and provide the admit card?', ['Chapter 5, Clause 14.5(क)'], ['karya_ch5_१४_५_क'], ['karya_ch5_१४_५_ख', 'karya_ch5_१४_५_ग']),
    (20, 'office_driver_licence_service', 'scenario', 'अर्को वर्ग थप्ने आवेदनका लागि कार्यालयबाट प्रयोगात्मक परीक्षाको मिति र प्रवेशपत्र दिने सेवा कसरी सञ्चालन गरिन्छ?', 'How does the office arrange a practical test date and admit card for a licence category-addition application?', ['Chapter 5, Clause 14.5(ख)'], ['karya_ch5_१४_५_ख'], ['karya_ch5_१४_५_क', 'karya_ch5_१४_५_ग']),
    (21, 'office_driver_licence_service', 'scenario', 'पुरानो चालक अनुमतिपत्र नवीकरण गर्दा कार्यालयले निवेदन प्राप्त भएपछि कुन अभिलेख र शुल्कको आधारमा सेवा दिन्छ?', 'On what record and fee basis does the office process renewal of an existing driving licence?', ['Chapter 5, Clause 14.5(ग)'], ['karya_ch5_१४_५_ग'], ['karya_ch5_१४_५_क', 'karya_ch5_१४_५_ख']),
    (22, 'office_route_service', 'scenario', 'रुट परमिटको नयाँ निवेदनमा कार्यालयको फाँटले कुन क्रमले सेवा दिनुपर्छ?', 'In what sequence should the office desk process a new route permit application?', ['Chapter 5, Clause 14.4(क)'], ['karya_ch5_१४_४_क'], ['karya_ch5_१४_५_क']),
    (23, 'office_vehicle_registration_service', 'scenario', 'सवारी दर्ता किताब नबुझिने गरी पुरानो भएमा प्रतिलिपिको कार्यालय सेवाप्रवाहमा कुन कागजात संलग्न गर्ने?', 'When a vehicle registration book is too worn to read, what documents must accompany its replacement request in the office workflow?', ['Chapter 5, Clause 14.1(घ)'], ['karya_ch5_१४_१_घ'], ['karya_ch5_१४_५_ग']),
    (24, 'office_records', 'nested', 'कार्यालय प्रमुखको जिम्मामा रहने कागजात कुन कुन हुन्?', 'Which documents are kept under the responsibility of the office chief?', ['Chapter 5, Clause 15.1(क)'], ['karya_ch5_१५_१_क'], []),
    (25, 'office_records', 'nested', 'चालक अनुमतिपत्र शाखाको अभिलेख कसले व्यवस्थापन गर्छ?', 'Who manages the records of the driving license section?', ['Chapter 5, Clause 15.1(छ)'], ['karya_ch5_१५_१_छ'], []),
    (26, 'record_retention_disposal', 'child', 'कहिल्यै नधुल्याई सुरक्षित राख्नुपर्ने कागजात कुन हुन्?', 'Which documents must be preserved and must never be destroyed?', ['Chapter 5, Clause 16.1'], ['karya_ch5_१६_१'], []),
    (27, 'record_retention_disposal', 'child', 'सरकारी कागजात कुन अवस्थामा धुल्याउन सकिन्छ?', 'Under what circumstances can government documents be destroyed?', ['Chapter 5, Clause 16.2'], ['karya_ch5_१६_२'], []),
    (28, 'intro_and_application', 'direct', 'यो निर्देशिका कुन नामले चिनिन्छ र कहिलेदेखि लागू हुन्छ?', 'What is the name of this directive, and when does it come into effect?', ['Chapter 1, Clause 1'], ['karya_ch1_१'], []),
    (29, 'intro_and_application', 'direct', 'यो निर्देशिका कार्यान्वयन गर्ने निकायहरू कुन-कुन हुन्?', 'Which authorities are responsible for implementing this directive?', ['Chapter 1, Clause 2'], ['karya_ch1_२'], []),
    (30, 'intro_and_application', 'direct', 'निर्देशिकामा प्रयोग भएका प्राविधिक तथा कानुनी शब्दहरूको अर्थ कहाँबाट थाहा पाउन सकिन्छ?', 'Where can the meanings of technical and legal terms used in the directive be found?', ['Chapter 1, Clause 3'], ['karya_ch1_३'], []),
    (31, 'intro_and_application', 'direct', 'निर्देशिका कार्यान्वयन गर्दा कुनै व्यवस्था अस्पष्ट भएमा कसले व्याख्या गर्छ?', 'Who interprets the provisions when an ambiguity arises during implementation of the directive?', ['Chapter 1, Clause 4'], ['karya_ch1_४'], []),
    (32, 'intro_and_application', 'direct', 'निर्देशिकाको व्यवस्था ऐन वा नियमावलीसँग बाझिएमा कुन व्यवस्था लागू हुन्छ?', 'Which provision prevails if this directive conflicts with an Act or regulation?', ['Chapter 1, Clause 5'], ['karya_ch1_५'], []),
    (33, 'department_staff_duties', 'child', 'विभागमा अधिकार प्रत्यायोजन नभएका अनुमति, नवीकरण र बाटो भाडादरसम्बन्धी निर्णय कसरी महानिर्देशकले गर्छन्?', 'What decision-making duties does the Director General have over authorisations, renewals and route fares where powers are not delegated?', ['Chapter 2, Clause 8.1'], ['karya_ch2_८_१'], []),
    (34, 'department_staff_duties', 'child', 'विभागमा कर्मचारी सरुवा, काज, बिदा र कार्यविभाजनको जिम्मेवारी जनशक्ति व्यवस्थापन निर्देशकले कसरी पूरा गर्छन्?', 'How does the human resource management director oversee transfers, deputation, leave and assignment of departmental staff?', ['Chapter 2, Clause 8.2'], ['karya_ch2_८_२'], []),
    (35, 'department_staff_duties', 'child', 'सवारी दर्ता, वर्कसप तथा सवारी परीक्षण व्यवस्थापन निर्देशकले प्रदूषण प्रमाणपत्र र फरक प्रकृतिका सवारी दर्ताको स्वीकृतिमा के काम गर्छन्?', 'What duties does the vehicle registration, workshop and inspection director have for pollution certification and approval of nonstandard vehicle registration?', ['Chapter 2, Clause 8.3'], ['karya_ch2_८_३'], []),
    (36, 'department_route_and_fares', 'child', 'सार्वजनिक सवारीको भाडादर समायोजन गर्नुपर्ने अवस्था आएमा विभागले के प्रक्रिया अपनाउँछ?', 'What procedure does the Department follow when public transport fares need to be adjusted?', ['Chapter 2, Clause 9.2'], ['karya_ch2_९_२'], []),
    (37, 'department_vehicle_certification', 'child', 'नेपालमा आयात वा उत्पादन हुने सवारी साधनले प्रदूषण मापदण्ड पूरा गरेको प्रमाणपत्र कसरी प्राप्त गर्छ?', 'How can imported or locally manufactured vehicles obtain certification that they meet pollution standards?', ['Chapter 2, Clause 9.3'], ['karya_ch2_९_३'], []),
    (38, 'department_vehicle_certification', 'child', 'सवारी साधन सडकमा चलाउन योग्य भएको प्रमाणपत्र कसरी जारी गरिन्छ?', 'How is a roadworthiness certificate issued for a vehicle?', ['Chapter 2, Clause 9.4'], ['karya_ch2_९_४'], []),
    (39, 'department_vehicle_certification', 'child', 'फरक प्रकृतिको सवारी साधन दर्ता गर्न स्वीकृति दिने प्रक्रिया के हो?', 'What is the procedure for obtaining approval to register a vehicle of a different category or type?', ['Chapter 2, Clause 9.5'], ['karya_ch2_९_५'], []),
    (40, 'department_service_registration', 'child', 'सवारी चालक प्रशिक्षण केन्द्र सञ्चालन गर्न अनुमति कसरी प्राप्त गर्ने?', 'How can permission be obtained to operate a driving training center?', ['Chapter 2, Clause 9.9'], ['karya_ch2_९_९'], []),
    (41, 'department_service_registration', 'child', 'यातायात सेवा पञ्जीकरण भइसकेपछि त्यसको नवीकरण कसरी गरिन्छ?', 'How is a registered transport service renewed?', ['Chapter 2, Clause 9.8'], ['karya_ch2_९_८'], []),
    (42, 'vehicle_inspection', 'child', 'सवारी साधनको प्रदूषण परीक्षण गराउन के-कस्ता कुराहरू आवश्यक पर्छन्?', 'What requirements must be fulfilled to have a vehicle undergo a pollution test?', ['Chapter 3, Clause 11.3'], ['karya_ch3_११_३'], []),
    (43, 'route_permit', 'child', 'सार्वजनिक सवारीका लागि बाटो इजाजतपत्र प्राप्त गर्ने प्रक्रिया के हो?', 'What is the procedure for obtaining a route permit for a public vehicle?', ['Chapter 3, Clause 11.4'], ['karya_ch3_११_४'], []),
    (44, 'route_permit', 'child', 'सवारीको हालको बाटो परिवर्तन गर्न वा अर्को बाटो थप्न के आवश्यक पर्छ?', 'What is required to change an existing vehicle route or add another route?', ['Chapter 3, Clause 11.5'], ['karya_ch3_११_५'], []),
    (45, 'route_permit', 'child', 'बाटो इजाजतपत्र स्थगित गर्ने वा बाटो कट्टा गर्ने प्रक्रिया के हो?', 'What is the procedure for suspending or cancelling a route permit?', ['Chapter 3, Clause 11.6'], ['karya_ch3_११_६'], []),
    (46, 'route_permit', 'child', 'बाटो इजाजतपत्र अर्को व्यक्तिको नाममा नामसारी गर्न के गर्नुपर्छ?', "What must be done to transfer a route permit to another person's name?", ['Chapter 3, Clause 11.7'], ['karya_ch3_११_७'], []),
    (47, 'route_permit', 'child', 'बाटो इजाजतपत्रको म्याद सकिएपछि नवीकरण गर्न कुन कागजात चाहिन्छ?', 'Which documents are required to renew an expired route permit?', ['Chapter 3, Clause 11.8'], ['karya_ch3_११_८'], []),
    (48, 'vehicle_registration', 'child', 'सवारी दर्ता किताब, बाटो इजाजतपत्र वा जाँचपास प्रमाणपत्रको प्रतिलिपिको सामान्य निवेदनमा कुन कागजात आवश्यक पर्छन्?', 'Which general application documents are needed for a duplicate registration book, route permit or fitness certificate?', ['Chapter 3, Clause 11.9'], ['karya_ch3_११_९'], []),
    (49, 'vehicle_registration', 'child', 'सवारी दर्ता प्रमाणपत्र नवीकरणका लागि कार्यालयमा कुन कागजात पेस गर्नुपर्छ?', 'Which documents must be submitted to the office to renew a vehicle registration certificate?', ['Chapter 3, Clause 11.10'], ['karya_ch3_११_१०'], []),
    (50, 'vehicle_registration', 'child', 'सवारी साधनको लगतकट्टा गर्न निवेदन दिँदा कुन प्रक्रिया अपनाउनुपर्छ?', 'What procedure must be followed when applying to remove a vehicle from the registration records?', ['Chapter 3, Clause 11.14'], ['karya_ch3_११_१४'], []),
    (51, 'driver_licence_application', 'child', 'कुन उमेर वा शारीरिक अवस्थाका व्यक्तिले सवारी चालक अनुमतिपत्रका लागि आवेदन दिन अयोग्य हुन्छन्?', 'What age or physical conditions may make a person ineligible to apply for a driving license?', ['Chapter 4, Clause 12.2'], ['karya_ch4_१२_२'], []),
    (52, 'driver_licence_application', 'child', 'नयाँ सवारी चालक अनुमतिपत्र लिन आवेदन दिँदा के-कस्ता कागजात पेस गर्नुपर्छ?', 'What documents must be submitted when applying for a new driving license?', ['Chapter 4, Clause 12.3'], ['karya_ch4_१२_३'], []),
    (53, 'driver_licence_application', 'child', 'चालक अनुमतिपत्रको आवेदन स्वीकृत गर्नुअघि फाराम कसरी जाँच गरिन्छ?', 'How is a driving license application form checked before it is approved?', ['Chapter 4, Clause 12.4'], ['karya_ch4_१२_४'], []),
    (54, 'driver_licence_application', 'child', 'नयाँ चालक अनुमतिपत्रका आवेदकको बायोमेट्रिक विवरण कहिले र कसरी सङ्कलन गरिन्छ?', 'When and how are biometric details collected from applicants for a new driving license?', ['Chapter 4, Clause 12.5'], ['karya_ch4_१२_५'], []),
    (55, 'driver_licence_examinations', 'child', 'चालक अनुमतिपत्रको लिखित परीक्षा सञ्चालन गर्दा कुन-कुन व्यवस्था पालना गर्नुपर्छ?', 'What procedures must be followed when conducting the written driving license examination?', ['Chapter 4, Clause 12.9'], ['karya_ch4_१२_९'], []),
    (56, 'driver_licence_examinations', 'child', 'चालक अनुमतिपत्रको लिखित परीक्षाको नतिजा कसरी प्रकाशित गरिन्छ?', 'How are the results of the written driving license examination published?', ['Chapter 4, Clause 12.12'], ['karya_ch4_१२_१२'], []),
    (57, 'driver_licence_management', 'nested', 'विदेशी नागरिकले प्राप्त गरेको चालक अनुमतिपत्र नेपालीकरण गर्न कुन कागजात आवश्यक पर्छ?', 'What documents are required to convert a driving license obtained by a foreign citizen into a Nepali driving license?', ['Chapter 4, Clause 12.18.2'], ['karya_ch4_१२_१८_२'], []),
    (58, 'office_staff_duties', 'child', 'यातायात व्यवस्था कार्यालयको प्रमुखले कार्यालय सञ्चालन र सेवा प्रवाहमा के-कस्ता जिम्मेवारी पूरा गर्नुपर्छ?', 'What responsibilities does the head of a Transport Management Office have in office administration and service delivery?', ['Chapter 5, Clause 13.1'], ['karya_ch5_१३_१'], []),
    (59, 'office_staff_duties', 'child', 'सवारी दर्ता तथा नामसारी शाखामा काम गर्ने फाँटवालाको जिम्मेवारी के हो?', 'What are the responsibilities of the section staff member working in the vehicle registration and ownership transfer section?', ['Chapter 5, Clause 13.3'], ['karya_ch5_१३_३'], []),
    (60, 'office_staff_duties', 'child', 'लेखा शाखाका कर्मचारीले राजस्व, नगद दाखिला र लेखा अभिलेखसम्बन्धी के काम गर्नुपर्छ?', 'What duties do accounting section staff perform regarding revenue, cash deposits, and accounting records?', ['Chapter 5, Clause 13.6'], ['karya_ch5_१३_६'], []),
    (61, 'office_staff_duties', 'child', 'चालक अनुमतिपत्र शाखाको कम्प्युटर अपरेटरले कुन-कुन काम गर्नुपर्छ?', 'What duties must the computer operator in the driving license section perform?', ['Chapter 5, Clause 13.8'], ['karya_ch5_१३_८'], []),
    (62, 'office_records', 'nested', 'दर्ता हुन आउने सवारीको सक्कल भन्सार प्रज्ञापनपत्र, निर्णय फाइल र गोप्य कागजात कार्यालयमा कसको जिम्मामा राख्नुपर्छ?', 'Who has custody of original customs declarations for incoming vehicle registrations, decision files and selected confidential documents at the office?', ['Chapter 5, Clause 15.1(क)'], ['karya_ch5_१५_१_क'], []),
    (63, 'record_retention_disposal', 'child', 'सवारीको दर्ता ढड्डा र भन्सार प्रज्ञापनपत्र जस्ता मूल अभिलेख धुल्याउन पाइन्छ?', 'May core records such as vehicle registration ledgers and customs declarations ever be destroyed?', ['Chapter 5, Clause 16.1'], ['karya_ch5_१६_१'], []),
    (64, 'record_retention_disposal', 'child', 'अन्तिम लेखापरीक्षण र फरफारकपछि नगदी रसिद तथा म्याद समाप्त भएको बाटो इजाजतपत्रका निवेदन धुल्याउने सर्त के हुन्?', 'Under what conditions may cash receipts and expired route permit applications be destroyed after final audit and clearance?', ['Chapter 5, Clause 16.2'], ['karya_ch5_१६_२'], []),
    (65, 'intro_and_application', 'direct', 'निर्देशिकामा संशोधन वा थपघट गर्न विभागले कसको स्वीकृति लिनुपर्छ?', 'Whose approval must the Department obtain to amend or add to this directive?', ['Chapter 1, Clause 6'], ['karya_ch1_६'], ['karya_ch1_५', 'karya_ch1_७']),
    (66, 'intro_and_application', 'direct', 'निर्देशिका पालना नगर्ने कर्मचारीलाई पहिलो पटक र पुनः उल्लङ्घनमा के कारवाही हुन्छ?', 'What action applies to an employee who fails to comply with the directive for the first time and then repeats the violation?', ['Chapter 1, Clause 7'], ['karya_ch1_७'], ['karya_ch1_६']),
    (67, 'department_staff_duties', 'child', 'योजना, कार्यक्रम अनुगमन र सूचना प्रविधि शाखाका निर्देशकले के नीति, प्रणाली तथा मूल्याङ्कनसम्बन्धी जिम्मेवारी पूरा गर्नुपर्छ?', 'What planning, monitoring, information systems and evaluation duties belong to the director of the planning, programme monitoring and IT section?', ['Chapter 2, Clause 8.5'], ['karya_ch2_८_५'], ['karya_ch2_८_२', 'karya_ch2_८_६']),
    (68, 'department_staff_duties', 'child', 'सडक सुरक्षा तथा यातायात सुदृढीकरण शाखाका सिनियर डिभिजनल इन्जिनियरका काम के हुन्?', 'What are the duties of the senior divisional engineer in the road safety and transport strengthening section?', ['Chapter 2, Clause 8.6'], ['karya_ch2_८_६'], ['karya_ch2_८_३', 'karya_ch2_८_५']),
    (69, 'department_staff_duties', 'child', 'आर्थिक प्रशासन शाखाका लेखा उपसचिवको राजस्व र वित्तीय प्रशासनसम्बन्धी जिम्मेवारी के हुन्?', 'What revenue and financial administration duties does the deputy secretary for accounts have at the Department?', ['Chapter 2, Clause 8.7'], ['karya_ch2_८_७'], ['karya_ch2_८_८', 'karya_ch5_१३_६']),
    (70, 'department_staff_duties', 'child', 'विभागका फाँटवालाले फाइल, निवेदन र निर्णयसम्बन्धी के काम गर्नुपर्छ?', 'What file, application and decision-related duties do departmental desk staff perform?', ['Chapter 2, Clause 8.8'], ['karya_ch2_८_८'], ['karya_ch5_१३_३', 'karya_ch5_१३_७']),
    (71, 'department_workflow', 'parent_reference', 'परिच्छेद २ को प्रकरण ९ ले विभागबाट सम्पन्न हुने कार्यविधि र कार्यप्रवाहलाई कुन मूल शीर्षकमा राखेको छ?', "What main heading in Chapter 2, clause 9 introduces the Department's workflows and procedures?", ['Chapter 2, Clause 9'], ['karya_ch2_९'], []),
    (72, 'department_route_and_fares', 'child', 'नयाँ सडक बनेपछि सार्वजनिक यातायात चल्ने बाटो निर्धारण गर्न कुन निर्देशिका अपनाउनुपर्छ?', 'Which directive governs designation of a route for public transport after a new road has been completed?', ['Chapter 2, Clause 9.1'], ['karya_ch2_९_१'], ['karya_ch3_११_४', 'karya_ch5_१४_४_क']),
    (73, 'department_vehicle_certification', 'child', 'ऐन, नियम वा निर्देशिकामा उल्लेख नभएको प्राविधिक विषयमा कार्यालयले निर्देशन माग्दा कुन विवरण तथा विकल्प पेस गर्नुपर्छ?', 'What details and alternatives must a transport office submit to request directions on an unresolved technical matter?', ['Chapter 2, Clause 9.6'], ['karya_ch2_९_६'], ['karya_ch2_९_१५', 'karya_ch2_८_३']),
    (74, 'department_service_registration', 'child', 'नयाँ यातायात सेवाको नाम विभागमा पञ्जीकृत गर्न कुन प्रक्रिया पूरा गर्नुपर्छ?', 'How must the name of a new transport service be registered with the Department?', ['Chapter 2, Clause 9.7'], ['karya_ch2_९_७'], ['karya_ch2_९_८', 'karya_ch2_९_१४']),
    (75, 'department_service_registration', 'child', 'पहिले नै अनुमति पाएको सवारी चालक प्रशिक्षण केन्द्रको अनुमति नवीकरण कसरी हुन्छ?', 'How is an existing driver training centre authorisation renewed?', ['Chapter 2, Clause 9.10'], ['karya_ch2_९_१०'], ['karya_ch2_९_९', 'karya_ch2_९_१२']),
    (76, 'department_service_registration', 'child', 'बस बडी बनाउने कारखाना वा सवारी मर्मत वर्कसप सञ्चालन अनुमति विभागबाट कसरी पाइन्छ?', 'How can an operator obtain departmental authorisation to run a vehicle body factory or workshop?', ['Chapter 2, Clause 9.11'], ['karya_ch2_९_११'], ['karya_ch2_९_१२', 'karya_ch3_११_१६']),
    (77, 'department_service_registration', 'child', 'दर्ता भइसकेको सवारी कारखाना वा वर्कसपको सञ्चालन अनुमतिपत्र नवीकरण के प्रक्रिया अनुसार हुन्छ?', 'What procedure applies to renewal of an existing vehicle workshop or factory operating licence?', ['Chapter 2, Clause 9.12'], ['karya_ch2_९_१२'], ['karya_ch2_९_११', 'karya_ch2_९_१०']),
    (78, 'department_service_registration', 'child', 'चालक प्रशिक्षण केन्द्र, वर्कसप वा यातायात सेवा व्यवसाय दर्ताका लागि विभागको राय कसरी माग्ने?', "How is the Department's opinion obtained for business registration of a training centre, workshop or transport service?", ['Chapter 2, Clause 9.13'], ['karya_ch2_९_१३'], ['karya_ch2_९_१४', 'karya_ch2_९_११']),
    (79, 'department_service_registration', 'child', 'यातायात व्यवसायी संघसंस्था दर्ता गर्दा विभागको राय प्रतिक्रिया कसरी लिने?', "How is the Department's opinion obtained when registering a transport operators' association?", ['Chapter 2, Clause 9.14'], ['karya_ch2_९_१४'], ['karya_ch2_९_१३', 'karya_ch2_९_७']),
    (80, 'department_workflow', 'child', 'यातायात कार्यालयले विभागबाट निर्देशन मागेको अवस्थामा निवेदन कसरी अघि बढाइन्छ?', "How is a transport office's request for departmental instructions processed?", ['Chapter 2, Clause 9.15'], ['karya_ch2_९_१५'], ['karya_ch2_९_६']),
    (81, 'department_workflow', 'child', 'सवारीसाधनसम्बन्धी विभागीय तथ्याङ्क अद्यावधिक गर्ने र मागिएमा उपलब्ध गराउने व्यवस्था के छ?', 'How are departmental vehicle statistics updated and made available upon request?', ['Chapter 2, Clause 9.16'], ['karya_ch2_९_१६'], ['karya_ch2_१०_१०']),
    (82, 'department_records', 'direct', 'विभागीय नीतिगत निर्णय वेब साइटमा राख्न र मन्त्रालयमा पठाउन सम्बन्धित शाखाले के गर्नुपर्छ?', 'What must departmental sections do to file policy decisions, publish them online and provide copies to the ministry?', ['Chapter 2, Clause 10'], ['karya_ch2_१०'], ['karya_ch2_१०_१', 'karya_ch2_१०_११']),
    (83, 'department_records', 'child', 'सरकारका यातायातसम्बन्धी सक्कल नीतिगत निर्णय तथा विदेशी मुलुकसँग भएका सम्झौताका कागजात शाखाका निर्देशकले कसरी जिम्मामा राख्नुपर्छ?', "Which original government policy decisions and international transport agreement documents are held under the relevant departmental director's responsibility?", ['Chapter 2, Clause 10.1'], ['karya_ch2_१०_१'], ['karya_ch2_१०_२', 'karya_ch2_१०_३']),
    (84, 'department_records', 'child', 'विभागका प्रशासन निर्देशकले परिपत्र, कार्यालय निरीक्षण र कर्मचारीको जिम्मेवारीसम्बन्धी कुन अभिलेख राख्नुपर्छ?', "Which circulars, inspection records and staff responsibility documents must the Department's administration director keep?", ['Chapter 2, Clause 10.2'], ['karya_ch2_१०_२'], ['karya_ch2_१०_३', 'karya_ch2_१०_४']),
    (85, 'department_records', 'child', 'योजना निर्देशकको जिम्मामा लक्ष्य र प्रगतिका फाइल तथा विभागीय नीतिगत निर्देशनमध्ये कुन कागजात रहन्छन्?', "What target and progress files and departmental policy instructions fall under the planning director's record custody?", ['Chapter 2, Clause 10.3'], ['karya_ch2_१०_३'], ['karya_ch2_१०_२', 'karya_ch2_१०_४']),
    (86, 'department_records', 'child', 'सवारी शाखाका निर्देशकले विभागीय निर्णय, कर्मचारी जिम्मेवारी र निरीक्षणका कुन कागजात सुरक्षित राख्नुपर्छ?', 'Which departmental decision, personnel assignment and inspection records must the director for vehicles retain?', ['Chapter 2, Clause 10.4'], ['karya_ch2_१०_४'], ['karya_ch2_१०_३', 'karya_ch2_१०_५']),
    (87, 'department_records', 'child', 'प्राविधिक निर्देशकको जिम्मामा कार्यक्रम, प्रगति र आफूमातहतका कर्मचारीसम्बन्धी कुन अभिलेख राख्नुपर्छ?', "Which programme, progress and subordinate staff records are held by the Department's technical director?", ['Chapter 2, Clause 10.5'], ['karya_ch2_१०_५'], ['karya_ch2_१०_४', 'karya_ch2_१०_६']),
    (88, 'department_records', 'child', 'सिनियर डिभिजनल इन्जिनियरले कुन परिपत्र, योजना, निरीक्षण र जिम्मा दिइएका कागजात संरक्षण गर्नुपर्छ?', 'Which circulars, programme files, inspection records and assigned documents must the senior divisional engineer preserve?', ['Chapter 2, Clause 10.6'], ['karya_ch2_१०_६'], ['karya_ch2_१०_५', 'karya_ch2_१०_७']),
    (89, 'department_records', 'child', 'विभागका लेखा उपसचिवको जिम्मामा नीतिगत निर्देशन तथा आर्थिक प्रशासनसँग सम्बन्धित कुन अभिलेख पर्छन्?', 'Which policy and financial administration records are under the custody of the departmental deputy secretary for accounts?', ['Chapter 2, Clause 10.7'], ['karya_ch2_१०_७'], ['karya_ch2_१०_९', 'karya_ch2_१०_१२']),
    (90, 'department_records', 'child', 'शाखा अधिकृत वा मेकानिकल इन्जिनियरको जिम्मामा विभागका परिपत्र निर्णयका फाइल रहन्छन्?', 'Which files of departmental circular decisions must be held by the section officer or mechanical engineer?', ['Chapter 2, Clause 10.8'], ['karya_ch2_१०_८'], ['karya_ch2_१०_११', 'karya_ch2_१०_६']),
    (91, 'department_records', 'child', 'विभागका लेखा अधिकृतले आर्थिक प्रशासन र लेखा उपसचिवबाट जिम्मा पाएका कुन कागजात राख्नुपर्छ?', 'Which financial administration documents and files entrusted by the deputy secretary for accounts must the departmental accounts officer keep?', ['Chapter 2, Clause 10.9'], ['karya_ch2_१०_९'], ['karya_ch2_१०_७', 'karya_ch2_१०_१२']),
    (92, 'department_records', 'child', 'VRS, DLRS, इम्बोस्ड नम्बर प्लेट प्रणाली र सवारी तथा लाइसेन्स डाटाको ब्याकअप कसको जिम्मामा पर्छ?', 'Who is responsible for custody of VRS, DLRS, embossed number plate system records and backups of vehicle and licence data?', ['Chapter 2, Clause 10.10'], ['karya_ch2_१०_१०'], ['karya_ch2_९_१६', 'karya_ch2_१०_११']),
    (93, 'department_records', 'child', 'विभागको फाँटवालाको जिम्मामा आफ्नो फाँटका निर्णय, जारी परिपत्र र पत्राचारका कुन फाइल राखिन्छन्?', 'Which desk decisions, circulars and correspondence files are kept under departmental desk staff custody?', ['Chapter 2, Clause 10.11'], ['karya_ch2_१०_११'], ['karya_ch2_१०_८', 'karya_ch2_१०_१२']),
    (94, 'department_records', 'child', 'राजस्व नगदी रसिद, लेजर, लेखापरीक्षण र बेरुजु फर्छ्योटका कागजात विभागका लेखापालले कसरी जिम्मा लिनुपर्छ?', "Which revenue cash receipts, ledgers, audit reports and audit clearance records fall under the departmental accountant's custody?", ['Chapter 2, Clause 10.12'], ['karya_ch2_१०_१२'], ['karya_ch2_१०_९', 'karya_ch5_१५_१_च']),
    (95, 'department_records', 'child', 'सरुवा वा अवकाशमा जाने विभागका कर्मचारीले आफ्नो जिम्माका कागजात कसरी बुझबुझारथ गर्नुपर्छ?', 'How must a departmental employee hand over documents when transferred or retiring?', ['Chapter 2, Clause 10.13'], ['karya_ch2_१०_१३'], ['karya_ch2_१०_११', 'karya_ch2_१०_१२']),
    (96, 'transport_office_administration', 'parent_reference', 'परिच्छेद ३ को प्रकरण ११ को मूल शीर्षकबाट कुन यातायात कार्यालयका सेवा कार्यविधि सुरु हुन्छन्?', 'Which transport office service procedures are introduced by the main heading of Chapter 3, clause 11?', ['Chapter 3, Clause 11'], ['karya_ch3_११'], []),
    (97, 'vehicle_registration', 'child', 'स्वदेशमा उत्पादित वा आयातित सवारी दर्ताअघि कुन प्रदूषण र रोड वर्दिनेस प्रमाणपत्र आवश्यक पर्छन् र दर्ताका प्रकार के हुन्?', 'Which pollution and roadworthiness certificates are required before registering imported or domestically produced vehicles, and what registration types are listed?', ['Chapter 3, Clause 11.1'], ['karya_ch3_११_१'], ['karya_ch3_११_१_१', 'karya_ch2_९_३', 'karya_ch2_९_४']),
    (98, 'vehicle_registration', 'nested', 'नयाँ आयातित सवारीको पहिलो दर्ताका लागि भन्सार र कर कागजात तथा प्राविधिक निरीक्षणका सर्त के हुन्?', 'What customs and tax documents and technical inspection requirements apply to first registration of a newly imported vehicle?', ['Chapter 3, Clause 11.1.1'], ['karya_ch3_११_१_१'], ['karya_ch3_११_१_२', 'karya_ch3_११_१_३', 'karya_ch5_१४_१_क']),
    (99, 'vehicle_registration', 'nested', 'निश्चित अवधिको परियोजनामा प्रयोग गर्ने र पछि विदेश फिर्ता लगिने सवारी अस्थायी दर्ता कसरी गरिन्छ?', 'How is temporary registration arranged for a vehicle used in a time-limited project and later returned abroad?', ['Chapter 3, Clause 11.1.2'], ['karya_ch3_११_१_२'], ['karya_ch3_११_१_१', 'karya_ch3_११_१_३']),
    (100, 'vehicle_registration', 'nested', 'अर्को यातायात कार्यालयमा सवारीको सरुवा दर्ता गर्न सहमतिपत्र र भन्सार कागजात कसरी पठाउनुपर्छ?', 'How must transfer consent and customs documents be sent when transferring vehicle registration to another transport office?', ['Chapter 3, Clause 11.1.3'], ['karya_ch3_११_१_३'], ['karya_ch3_११_१_४', 'karya_ch3_११_१_८']),
    (101, 'vehicle_registration', 'nested', 'सवारीको किसिम वा स्वरूप बदल्न हेरफेर दर्तामा कुन प्रतिबन्ध र प्राविधिक परीक्षण लागू हुन्छ?', "What restrictions and technical checks apply to alteration registration when changing a vehicle's type or structure?", ['Chapter 3, Clause 11.1.4'], ['karya_ch3_११_१_४'], ['karya_ch3_११_१_३', 'karya_ch3_११_१_५']),
    (102, 'vehicle_registration', 'nested', 'भन्सार वा सरकारी निकायबाट लिलाममा किनेको सवारीको दर्ता प्रक्रिया के हो?', 'What registration procedure applies to a vehicle bought at auction from customs or a government body?', ['Chapter 3, Clause 11.1.5'], ['karya_ch3_११_१_५'], ['karya_ch3_११_१_४', 'karya_ch3_११_१_६']),
    (103, 'vehicle_registration', 'nested', 'दर्ता नवीकरण फेल भएको पाँच वर्ष नाघेको सवारीलाई पुनः दर्ता गर्दा कुन शुल्क, बीमा र परीक्षण आवश्यक हुन्छ?', 'What fees, insurance and inspection are required to re-register a vehicle whose registration renewal has lapsed for over five years?', ['Chapter 3, Clause 11.1.6'], ['karya_ch3_११_१_६'], ['karya_ch3_११_१०', 'karya_ch3_११_१_५']),
    (104, 'vehicle_registration', 'nested', 'विदेशी नागरिकले नेपालमा आफ्नो सवारी दर्ता गर्न भिसा, दूतावास र स्थानीय तहबाट कुन प्रमाण पेस गर्नुपर्छ?', 'What visa, embassy and local authority documents must a foreign citizen provide to register a vehicle in Nepal?', ['Chapter 3, Clause 11.1.7'], ['karya_ch3_११_१_७'], ['karya_ch3_११_१_१', 'karya_ch3_११_१_८']),
    (105, 'vehicle_registration', 'nested', 'सवारी बिक्री वा धनीको मृत्युमा नामसारीका लागि किन्ने बेच्ने व्यक्ति वा हकवालाले कुन कागजात र प्रक्रिया पूरा गर्नुपर्छ?', "What documents and attendance requirements apply to ownership transfer by sale or inheritance after the owner's death?", ['Chapter 3, Clause 11.1.8'], ['karya_ch3_११_१_८'], ['karya_ch3_११_१_३', 'karya_ch5_१४_१_ख']),
    (106, 'vehicle_inspection', 'child', 'सार्वजनिक सवारीको फिटनेस परीक्षण गराउँदा आवश्यक कागजात र प्राविधिक जाँचको व्यवस्था के हो?', 'What documents and technical checks are required for public vehicle fitness inspection?', ['Chapter 3, Clause 11.2'], ['karya_ch3_११_२'], ['karya_ch3_११_३', 'karya_ch5_१४_२_क']),
    (107, 'transport_office_administration', 'child', 'अर्को कार्यालयमा दर्ता भएको सवारीको कर दाखिला गर्दा कुन प्रमाणका आधारमा राजस्व असुल गर्ने?', 'On the basis of what records may an office collect vehicle tax for a vehicle registered at another office?', ['Chapter 3, Clause 11.11'], ['karya_ch3_११_११'], ['karya_ch3_११_१०', 'karya_ch3_११_१३']),
    (108, 'transport_office_administration', 'child', 'बीमा रकमको रसिद मात्र पर्याप्त हुन्छ कि बीमा कम्पनीको पोलिसी वा प्रमाणपत्र पनि आवश्यक हुन्छ?', 'Is a receipt for insurance payment sufficient, or must an insurance policy or certificate also be obtained?', ['Chapter 3, Clause 11.12'], ['karya_ch3_११_१२'], ['karya_ch3_११_२', 'karya_ch2_९_४']),
    (109, 'transport_office_administration', 'child', 'सवारी तथा यातायातसम्बन्धी उल्लङ्घनमा जरिवाना असुल गर्ने कार्यविधि कुन हो?', 'What procedure governs the collection of fines for vehicle and transport violations?', ['Chapter 3, Clause 11.13'], ['karya_ch3_११_१३'], ['karya_ch3_११_११', 'karya_ch3_११_१५']),
    (110, 'transport_office_administration', 'child', 'यातायात कार्यालयले आफ्नो क्षेत्रमा यातायात सञ्चालनको अनुगमन महिनामा कम्तीमा कति पटक र कसको सहभागितामा गर्नुपर्छ?', 'How often each month must a transport office monitor regional transport operations, and who should participate?', ['Chapter 3, Clause 11.15'], ['karya_ch3_११_१५'], ['karya_ch3_११_१३', 'karya_ch3_११_१६']),
    (111, 'transport_office_administration', 'child', 'कारखाना र वर्कसपको निरीक्षण तथा अनुगमन गर्दा कुन सञ्चालन निर्देशिका र मापदण्ड अपनाउनुपर्छ?', 'Which operating directive and standards govern inspections and monitoring of factories and workshops?', ['Chapter 3, Clause 11.16'], ['karya_ch3_११_१६'], ['karya_ch2_९_११', 'karya_ch2_९_१२']),
    (112, 'transport_office_administration', 'child', 'यातायात कार्यालयमा दर्ता भएका सवारीका ढड्डा र फाइलको छुट्टै लगत कसरी तयार गर्ने तथा कर्मचारी सरुवा हुँदा कसरी बुझबुझारथ गर्ने?', 'How must a transport office inventory vehicle registers and files, and hand them over when staff are transferred?', ['Chapter 3, Clause 11.17'], ['karya_ch3_११_१७'], []),
    (113, 'driver_licence_application', 'parent_reference', 'परिच्छेद ४ मा चालक अनुमतिपत्रसम्बन्धी दरखास्त सङ्कलन र स्वीकृतिको मूल प्रकरण कुन हो?', 'Which main provision in Chapter 4 introduces collection and approval of driving licence applications?', ['Chapter 4, Clause 12'], ['karya_ch4_१२'], []),
    (114, 'driver_licence_application', 'child', 'चालक अनुमतिपत्रको आवेदन र परीक्षा सञ्चालनका लागि कार्यालयले कसरी कार्यतालिका बनाउँछ?', 'How does a transport office prepare the timetable for driving licence applications and examinations?', ['Chapter 4, Clause 12.1'], ['karya_ch4_१२_१'], ['karya_ch4_१२_२३', 'karya_ch4_१२_९']),
    (115, 'driver_licence_application', 'child', 'चालक अनुमतिपत्रका दरखास्तवालाको नामावली कहिले र कसरी प्रकाशन गर्नुपर्छ?', 'When and how must the list of driving licence applicants be published?', ['Chapter 4, Clause 12.6'], ['karya_ch4_१२_६'], ['karya_ch4_१२_१२', 'karya_ch4_१२_७']),
    (116, 'driver_licence_application', 'child', 'चालक अनुमतिपत्रको लिखित परीक्षा नेपाली वा अङ्ग्रेजी कुन भाषामा दिन सकिन्छ र अङ्ग्रेजीका लागि कहिले अनुरोध गर्ने?', 'In which languages may the driving licence theory examination be taken, and when must a candidate request English?', ['Chapter 4, Clause 12.7'], ['karya_ch4_१२_७'], ['karya_ch4_१२_२', 'karya_ch4_१२_६']),
    (117, 'driver_licence_examinations', 'child', 'सवारी चालक अनुमतिपत्रको लिखित परीक्षाका प्रश्नपत्र तयार गर्ने प्रक्रिया के हो?', 'How are question papers prepared for the driving licence written examination?', ['Chapter 4, Clause 12.8'], ['karya_ch4_१२_८'], ['karya_ch4_१२_९', 'karya_ch4_१२_१०']),
    (118, 'driver_licence_examinations', 'child', 'लिखित परीक्षाका उत्तरपुस्तिका कसले परीक्षण गरी अङ्क चढाउँछ र कसलाई बुझाउँछ?', 'Who marks and scores written examination answer sheets and to whom are they submitted?', ['Chapter 4, Clause 12.10'], ['karya_ch4_१२_१०'], ['karya_ch4_१२_११', 'karya_ch4_१२_१२']),
    (119, 'driver_licence_examinations', 'child', 'लिखित उत्तरपुस्तिका रुजु गर्दा सबै उत्तरको अङ्क र कुल जोड कसरी जाँच गर्नुपर्छ?', 'How must marking completeness and total scores be verified during review of written answer sheets?', ['Chapter 4, Clause 12.11'], ['karya_ch4_१२_११'], ['karya_ch4_१२_१०', 'karya_ch4_१२_१२']),
    (120, 'driver_licence_examinations', 'child', 'लाइसेन्सको अर्को वर्ग थप्ने वा प्रयोगात्मक परीक्षामा अनुत्तीर्ण भएपछि पुनः ट्रायल दिने व्यवस्था के छ?', 'What provisions allow addition of a licence class or a practical examination retake after failure?', ['Chapter 4, Clause 12.13'], ['karya_ch4_१२_१३'], ['karya_ch4_१२_१४', 'karya_ch5_१४_५_ख']),
    (121, 'driver_licence_examinations', 'child', 'प्रयोगात्मक परीक्षामा हरियो वा रातो झन्डाबाट नतिजा देखाउने र उत्तीर्णपछि राजस्व तिर्ने व्यवस्था के छ?', 'How are practical examination outcomes signalled with green or red flags, and what are the post-pass fee requirements?', ['Chapter 4, Clause 12.14'], ['karya_ch4_१२_१४'], ['karya_ch4_१२_१५', 'karya_ch4_१२_१२']),
    (122, 'driver_licence_examinations', 'child', 'प्रयोगात्मक परीक्षा सञ्चालनपछि विशेषज्ञ टोलीले तयार गर्ने माइन्युट, हाजिरी र प्रतिवेदनका आधारमा अन्तिम नतिजा कसरी प्रकाशित हुन्छ?', "How is the final practical test result published based on the expert team's minutes, attendance and report?", ['Chapter 4, Clause 12.15'], ['karya_ch4_१२_१५'], ['karya_ch4_१२_१४', 'karya_ch4_१२_१०']),
    (123, 'driver_licence_management', 'child', 'कार्यालयले दैनिक जारी भएका चालक अनुमतिपत्रको नाम, नम्बर र वर्गसहितको प्रिन्ट अभिलेख कसरी सुरक्षित राख्नुपर्छ?', 'How must the office preserve printed daily records containing issued driving licence names, numbers and classes?', ['Chapter 4, Clause 12.16'], ['karya_ch4_१२_१६'], ['karya_ch5_१५_१_छ', 'karya_ch4_१२_२५']),
    (124, 'driver_licence_management', 'child', 'चालक अनुमतिपत्र नवीकरण गर्दा म्याद, ढड्डा प्रिन्ट र गलत विवरण सच्याउने प्रक्रिया के हुन्छ?', 'What deadlines, record printouts and correction procedure apply to driving licence renewal?', ['Chapter 4, Clause 12.17'], ['karya_ch4_१२_१७'], ['karya_ch4_१२_२०', 'karya_ch5_१४_५_ग']),
    (125, 'driver_licence_management', 'child', 'विदेशी चालक अनुमतिपत्र नेपालीकरण गर्दा दूतावास प्रमाणीकरण, सवारी वर्ग र पहिले नेपाली लाइसेन्स भएको अवस्थाबारे सामान्य सर्त के हुन्?', 'What general embassy verification, category and prior Nepali licence conditions govern conversion of a foreign driving licence?', ['Chapter 4, Clause 12.18'], ['karya_ch4_१२_१८'], ['karya_ch4_१२_१८_१', 'karya_ch4_१२_१८_२', 'karya_ch4_१२_१८_३']),
    (126, 'driver_licence_management', 'nested', 'विदेशबाट लाइसेन्स लिएका नेपाली नागरिकले नेपालीकरणका लागि कुन कागजात बुझाउनुपर्छ?', 'What documents must a Nepali citizen who holds a foreign driving licence submit for conversion?', ['Chapter 4, Clause 12.18.1'], ['karya_ch4_१२_१८_१'], ['karya_ch4_१२_१८_२', 'karya_ch4_१२_१८_३']),
    (127, 'driver_licence_management', 'nested', 'कूटनीतिक नागरिकले आफ्नो विदेशी चालक अनुमतिपत्र नेपालीकरण गर्न के कागजात पेस गर्नुपर्छ?', 'What documents must a person with diplomatic status submit for Nepali driving licence conversion?', ['Chapter 4, Clause 12.18.3'], ['karya_ch4_१२_१८_३'], ['karya_ch4_१२_१८_१', 'karya_ch4_१२_१८_२']),
    (128, 'driver_licence_management', 'child', 'ऐनबमोजिम अयोग्यता प्रमाणित भएमा चालक अनुमतिपत्र खारेज र फिर्ता बुझाउने व्यवस्था के छ?', 'What is the procedure for revocation and surrender of a driving licence when statutory disqualification is established?', ['Chapter 4, Clause 12.19'], ['karya_ch4_१२_१९'], ['karya_ch4_१२_२', 'karya_ch4_१२_२१']),
    (129, 'driver_licence_management', 'child', 'स्मार्ट लाइसेन्स हराए, च्यातिए वा चिप्स उप्किएमा प्रतिलिपि लिन कुन प्रमाण र कार्यालय प्रक्रिया आवश्यक छ?', 'What documents and office procedure are required for a replacement smart driving licence if lost, damaged or its chip is detached?', ['Chapter 4, Clause 12.20'], ['karya_ch4_१२_२०'], ['karya_ch4_१२_१७', 'karya_ch5_१४_५_ग']),
    (130, 'driver_licence_management', 'child', 'चालक अनुमतिपत्र प्राप्त व्यक्तिको मृत्यु भएपछि नजिकको नातेदारले कति दिनभित्र कुन कागजात बुझाउनुपर्छ?', "Within what period must a close relative submit the death certificate and licence after a licensed driver's death?", ['Chapter 4, Clause 12.21'], ['karya_ch4_१२_२१'], ['karya_ch4_१२_१९']),
    (131, 'driver_licence_examinations', 'child', 'लिखित तथा प्रयोगात्मक परीक्षाको मूल्याङ्कनमा गोपनीयता कायम गर्ने जिम्मा कसको हो?', 'Who is responsible for maintaining confidentiality in written and practical examination evaluations?', ['Chapter 4, Clause 12.22'], ['karya_ch4_१२_२२'], ['karya_ch4_१२_२४', 'karya_ch4_१२_२५']),
    (132, 'driver_licence_examinations', 'child', 'कार्यालयको कार्यबोझ र स्थानीय आवश्यकताअनुसार परीक्षा सम्पन्न गर्ने समयसीमा कसले निर्धारण गर्न सक्छ?', 'Who may set examination completion time limits according to office workload and local demand?', ['Chapter 4, Clause 12.23'], ['karya_ch4_१२_२३'], ['karya_ch4_१२_१', 'karya_ch4_१२_२६']),
    (133, 'driver_licence_examinations', 'child', 'परीक्षा केन्द्रमा सुरक्षा व्यवस्था मिलाउने जिम्मेवारी कुन निकायको हो?', 'Which body is responsible for arranging security at examination centres?', ['Chapter 4, Clause 12.24'], ['karya_ch4_१२_२४'], ['karya_ch4_१२_२२', 'karya_ch4_१२_२६']),
    (134, 'driver_licence_examinations', 'child', 'लिखित परीक्षामा सफल र असफल भएका परीक्षार्थीका उत्तरपुस्तिका तथा प्रयोगात्मक मूल्याङ्कनका कागजात कति समय राख्नुपर्छ?', 'How long must answer sheets of successful and unsuccessful theory candidates and practical assessment documents be preserved?', ['Chapter 4, Clause 12.25'], ['karya_ch4_१२_२५'], ['karya_ch4_१२_१६', 'karya_ch5_१६_२']),
    (135, 'driver_licence_examinations', 'child', 'तीन सदस्यीय परीक्षा समितिको सिफारिस निर्णयमा सदस्यको उपस्थिति र सहमतिको सर्त के छ?', 'What attendance and unanimity requirements govern recommendations by the three-member examination committee?', ['Chapter 4, Clause 12.26'], ['karya_ch4_१२_२६'], ['karya_ch4_१२_२३', 'karya_ch4_१२_२४']),
    (136, 'driver_licence_management', 'child', 'चालक अनुमतिपत्र नम्बरका अगाडि यातायात क्षेत्र र कार्यालयका कोड नम्बर कसरी राखिन्छन्?', 'How are transport region and issuing-office codes incorporated into driving licence numbers?', ['Chapter 4, Clause 12.27'], ['karya_ch4_१२_२७'], ['karya_ch4_१२_१६', 'karya_ch5_१४_५_क']),
    (137, 'office_staff_duties', 'parent_reference', 'परिच्छेद ५ को प्रकरण १३ मा कार्यालयमा कार्यरत कर्मचारीहरूको जिम्मेवारीको मूल शीर्षक कुन हो?', 'What main heading of Chapter 5, clause 13 introduces staff responsibilities in transport offices?', ['Chapter 5, Clause 13'], ['karya_ch5_१३'], []),
    (138, 'office_staff_duties', 'child', 'यातायात कार्यालयका शाखा अधिकृतले कर्मचारी परिचालन, कागजात र सेवा अनुगमनमा के काम गर्नुपर्छ?', 'What responsibilities does a transport office section officer have in staff deployment, documents and service monitoring?', ['Chapter 5, Clause 13.2'], ['karya_ch5_१३_२'], ['karya_ch5_१३_१', 'karya_ch5_१३_३']),
    (139, 'office_staff_duties', 'child', 'बाटो इजाजतपत्र शाखाका फाँटवालाले निवेदन रुजु, बाटो विवरण तथा अभिलेखमा के काम गर्नुपर्छ?', 'What duties do route permit desk staff have for reviewing applications, route details and maintaining records?', ['Chapter 5, Clause 13.4'], ['karya_ch5_१३_४'], ['karya_ch5_१३_३', 'karya_ch5_१३_५']),
    (140, 'office_staff_duties', 'child', 'प्राविधिक शाखाका फाँटवालाले सवारी परीक्षण, अभिलेख र कागजातसम्बन्धी के जिम्मेवारी निर्वाह गर्नुपर्छ?', 'What vehicle inspection, records and documentation duties fall to technical section desk staff?', ['Chapter 5, Clause 13.5'], ['karya_ch5_१३_५'], ['karya_ch5_१३_४', 'karya_ch5_१३_७']),
    (141, 'office_staff_duties', 'child', 'चालक अनुमतिपत्र शाखाको फाँटवालाले अनलाइन आवेदन रुजु, बायोमेट्रिकका लागि पठाउने, प्रवेशपत्र र स्मार्ट कार्ड वितरणमा के काम गर्छ?', 'What responsibilities do driving licence desk staff have for online application review, biometrics referral, admit cards and smart card distribution?', ['Chapter 5, Clause 13.7'], ['karya_ch5_१३_७'], ['karya_ch5_१३_८', 'karya_ch5_१३_३']),
    (142, 'office_staff_duties', 'child', 'यातायात कार्यालयका चिकित्सकले चालक अनुमतिपत्र आवेदकको स्वास्थ्य परीक्षणमा के जिम्मेवारी पूरा गर्नुपर्छ?', 'What responsibilities does the transport office medical practitioner have for health assessment of licence applicants?', ['Chapter 5, Clause 13.9'], ['karya_ch5_१३_९'], ['karya_ch5_१३_७', 'karya_ch4_१२_७']),
    (143, 'office_service_delivery', 'parent_reference', 'परिच्छेद ५ को प्रकरण १४ अन्तर्गत कार्यालयबाट गरिने सेवा प्रवाहको मूल शीर्षक कुन हो?', 'What main heading in Chapter 5, clause 14 introduces delivery of services by transport offices?', ['Chapter 5, Clause 14'], ['karya_ch5_१४'], []),
    (144, 'office_vehicle_registration_service', 'parent_reference', 'प्रकरण १४.१ अन्तर्गत दर्ता, नामसारी, नवीकरण तथा प्रतिलिपिका उपखण्ड कुन सेवाफाँटको शीर्षकमा पर्छन्?', 'Under which vehicle office desk heading in clause 14.1 do registration, ownership transfer, renewal and duplicate services appear?', ['Chapter 5, Clause 14.1'], ['karya_ch5_१४_१'], []),
    (145, 'office_inspection_service', 'parent_reference', 'प्रकरण १४.२ मा जाँचपास र प्रतिलिपि जारी गर्ने सेवाको मूल शीर्षक कुन हो?', 'What is the main service heading of clause 14.2 covering fitness inspection and its duplicate certificate?', ['Chapter 5, Clause 14.2'], ['karya_ch5_१४_२'], []),
    (146, 'office_inspection_service', 'nested', 'सवारीको जाँचपास प्रमाणपत्र हराएमा कार्यालयबाट प्रतिलिपि जारी गर्ने प्रक्रिया के हो?', 'How does the office issue a duplicate vehicle fitness certificate when the original has been lost?', ['Chapter 5, Clause 14.2(ख)'], ['karya_ch5_१४_२_ख'], ['karya_ch5_१४_१_घ', 'karya_ch5_१४_२_क']),
    (147, 'office_inspection_service', 'child', 'सवारीको प्रदूषण परीक्षणको निवेदन प्राप्त भएपछि कार्यालयको सेवाप्रवाह र राजस्व प्रक्रिया के हो?', 'What office service and revenue procedure follows receipt of a vehicle pollution test application?', ['Chapter 5, Clause 14.3'], ['karya_ch5_१४_३'], ['karya_ch3_११_३', 'karya_ch5_१४_२_क']),
    (148, 'office_route_service', 'parent_reference', 'नयाँ बाटो इजाजतपत्र सेवाको प्रकरण १४.४ मा मूल शीर्षक के हो?', 'What main heading in clause 14.4 introduces the route permit service?', ['Chapter 5, Clause 14.4'], ['karya_ch5_१४_४'], []),
    (149, 'office_records', 'parent_reference', 'प्रकरण १५.१ ले कार्यालयका पदाधिकारी र फाँटवालाको जिम्मामा रहने अभिलेख कुन मूल शीर्षकअन्तर्गत छुट्याउँछ?', 'What heading of clause 15.1 introduces the allocation of office record custody among officials and desk staff?', ['Chapter 5, Clause 15.1'], ['karya_ch5_१५_१'], []),
    (150, 'office_records', 'nested', 'कार्यालय प्रमुखले लिखित रूपमा जिम्मा दिएका कागजात तथा लिलाम र सरुवा सहमतिका फाइल कसको जिम्मामा रहन्छन्?', 'Who keeps the documents assigned in writing by the office chief and the auction and registration transfer consent files?', ['Chapter 5, Clause 15.1(ख)'], ['karya_ch5_१५_१_ख'], ['karya_ch5_१५_१_क', 'karya_ch5_१५_१_ग']),
    (151, 'office_records', 'nested', 'सवारी दर्ता, नामसारी, रोक्का र कारवाहीका फाइल तथा ढड्डा दर्ता फाँटका फाँटवालाले कसरी जिम्मा राख्नुपर्छ?', 'Which vehicle registration, ownership transfer, hold and proceeding files and registers must the registration desk staff retain?', ['Chapter 5, Clause 15.1(ग)'], ['karya_ch5_१५_१_ग'], ['karya_ch5_१५_१_ख', 'karya_ch5_१५_१_घ']),
    (152, 'office_records', 'nested', 'बाटो इजाजतका निवेदन, इजाजतपत्र रजिस्टर, तथा स्थायी र अस्थायी रुट विवरण कसको जिम्मामा रहन्छन्?', 'Who keeps route permit applications, issuance registers and permanent and temporary route details?', ['Chapter 5, Clause 15.1(घ)'], ['karya_ch5_१५_१_घ'], ['karya_ch5_१५_१_ग', 'karya_ch5_१५_१_ङ']),
    (153, 'office_records', 'nested', 'जाँचपास र प्रदूषण परीक्षणका निवेदन, प्राविधिक रजिस्टर र पत्रु सवारीका इन्जिन तथा चेसिस विवरण कसको जिम्मामा रहन्छन्?', 'Who retains fitness and pollution test applications, technical registers and scrap vehicle engine and chassis records?', ['Chapter 5, Clause 15.1(ङ)'], ['karya_ch5_१५_१_ङ'], ['karya_ch5_१५_१_घ', 'karya_ch5_१५_१_च']),
    (154, 'office_records', 'nested', 'कार्यालयको लेखा शाखाले नगदी रसिदको कार्यालय प्रति, राजस्व लेजर, लेखापरीक्षण र बेरुजु फर्छ्योटका कुन अभिलेख राख्छ?', 'Which receipt copies, revenue ledgers, audit reports and audit clearance records must office accounting desk staff keep?', ['Chapter 5, Clause 15.1(च)'], ['karya_ch5_१५_१_च'], ['karya_ch2_१०_१२', 'karya_ch5_१५_१_ङ']),
    (155, 'record_retention_disposal', 'parent_reference', 'प्रकरण १६ ले स्थायी संरक्षण र निर्धारित समयपछि धुल्याइने कागजातको व्यवस्थालाई कुन मूल शीर्षकमा राखेको छ?', 'What main heading of clause 16 introduces permanent retention and scheduled disposal of office documents?', ['Chapter 5, Clause 16'], ['karya_ch5_१६'], []),
    (156, 'vehicle_registration', 'scenario', 'उत्पादन भएको १५ वर्ष पुगेको गाडीको सरुवा दर्ता गर्न चाहेको छु। काठमाडौँ उपत्यकाबाट बाहिर लैजाँदा अपवाद छ?', 'I want to transfer registration of a vehicle manufactured 15 years ago. Is there an exception for transfer out of Kathmandu Valley?', ['Chapter 3, Clause 11.1.3'], ['karya_ch3_११_१_३'], ['karya_ch3_११_१_४', 'karya_ch3_११_१_८']),
    (157, 'vehicle_registration', 'scenario', 'म विदेशी नागरिक हुँ र नेपालमा काम गर्छु। मेरो गाडी दर्ता गर्न दूतावासको नो अब्जेक्सन पत्र चाहिन्छ?', 'I am a foreign citizen working in Nepal. Do I need an embassy no-objection letter to register my vehicle?', ['Chapter 3, Clause 11.1.7'], ['karya_ch3_११_१_७'], ['karya_ch3_११_१_१', 'karya_ch3_११_१_८']),
    (158, 'vehicle_registration', 'scenario', 'मेरो बुबाको मृत्यु भएपछि उहाँको नामको गाडी आफ्नो नाममा सार्न स्थानीय तहबाट कुन सिफारिस ल्याउनुपर्छ?', 'My father has died. What local authority recommendation is needed to transfer his vehicle into my name?', ['Chapter 3, Clause 11.1.8'], ['karya_ch3_११_१_८'], ['karya_ch3_११_१_३', 'karya_ch3_११_१०']),
    (159, 'vehicle_registration', 'scenario', 'मेरो गाडीको ब्लुबुक छ वर्षदेखि नवीकरण भएको छैन। सामान्य नवीकरणको सट्टा पुनःदर्ता गर्दा कार्यालयमा गाडी ल्याउनुपर्छ?', 'My vehicle registration has not been renewed for six years. For re-registration rather than ordinary renewal, must I bring the vehicle to the office?', ['Chapter 3, Clause 11.1.6'], ['karya_ch3_११_१_६'], ['karya_ch3_११_१०', 'karya_ch5_१४_१_ग']),
    (160, 'transport_office_administration', 'scenario', 'कार्यालयमा मेरो सवारीको फाइल र दर्ता ढड्डा दुवै भेटिएनन्। दर्ता अभिलेख पुनः तयार गर्न कुन सक्कल प्रमाण चाहिन्छ?', 'The office cannot find either my vehicle file or its registration ledger. What original evidence is required to reconstruct the registration record?', ['Chapter 3, Clause 11.17'], ['karya_ch3_११_१७'], ['karya_ch5_१५_१_ग', 'karya_ch5_१६_१']),
    (161, 'driver_licence_application', 'scenario', 'म नेपालीभन्दा अङ्ग्रेजीमा लिखित परीक्षा दिन सहज मान्छु। आवेदन दिँदा कसरी अनुरोध गर्न सक्छु?', 'I prefer taking the driving theory exam in English rather than Nepali. How can I request this when applying?', ['Chapter 4, Clause 12.7'], ['karya_ch4_१२_७'], ['karya_ch4_१२_२', 'karya_ch4_१२_९']),
    (162, 'driver_licence_examinations', 'scenario', 'मैले लिखित पास गरेँ तर पहिलो ट्रायलमा फेल भएँ। पुनः ट्रायल दिन कति समय र कति प्रयास बाँकी हुन्छन्?', 'I passed the written test but failed my first practical test. How long do I have and how many further attempts are allowed?', ['Chapter 4, Clause 12.13'], ['karya_ch4_१२_१३'], ['karya_ch4_१२_१४', 'karya_ch5_१४_५_ख']),
    (163, 'driver_licence_examinations', 'scenario', 'ट्रायलमा उत्तीर्ण भएँ तर सोही आर्थिक वर्षभित्र लाइसेन्सको राजस्व बुझाइनँ। अब के हुन्छ?', 'I passed the practical test but did not pay the licence fee within the same fiscal year. What happens next?', ['Chapter 4, Clause 12.14'], ['karya_ch4_१२_१४'], ['karya_ch4_१२_१५', 'karya_ch4_१२_१२']),
    (164, 'driver_licence_management', 'scenario', 'मेरो स्मार्ट लाइसेन्स चोरी भयो। प्रतिलिपिका लागि ट्राफिक प्रहरीबाट सिफारिस आवश्यक छ?', 'My smart driving licence was stolen. Is a recommendation from the traffic police required for a duplicate?', ['Chapter 4, Clause 12.20'], ['karya_ch4_१२_२०'], ['karya_ch4_१२_१७', 'karya_ch5_१४_५_ग']),
    (165, 'driver_licence_management', 'scenario', 'मसँग भारतबाट जारी भएको गैरस्मार्ट कार्ड चालक अनुमतिपत्र छ। नेपालीकरणका लागि भारतीय लाइसेन्सको स्वरूपबारे के सर्त छ?', 'I hold an Indian driving licence that is not a smart card. What format requirement applies to conversion of an Indian licence?', ['Chapter 4, Clause 12.18'], ['karya_ch4_१२_१८'], ['karya_ch4_१२_१८_१', 'karya_ch4_१२_१८_२']),
    (166, 'record_retention_disposal', 'scenario', 'बाटो इजाजतपत्रको म्याद सकिएको छ तर त्यससम्बन्धी कागजातको अन्तिम लेखापरीक्षण भएको छैन। निवेदन धुल्याउन मिल्छ?', 'A route permit has expired but the final audit of its application documents is incomplete. May those documents be destroyed?', ['Chapter 5, Clause 16.2'], ['karya_ch5_१६_२'], ['karya_ch5_१६_१', 'karya_ch4_१२_२५']),
    (167, 'multi_evidence', 'multi_evidence', 'नयाँ सवारी दर्ताका लागि परिच्छेद ३ अनुसार आवश्यक प्रमाण र परिच्छेद ५ अनुसार कार्यालयको सेवा प्रवाह चरणहरू के हुन्?', 'What evidence is required for first vehicle registration under Chapter 3 and what service-delivery steps follow at the office under Chapter 5?', ['Chapter 3, Clause 11.1.1', 'Chapter 5, Clause 14.1(क)'], ['karya_ch3_११_१_१', 'karya_ch5_१४_१_क'], []),
    (168, 'multi_evidence', 'multi_evidence', 'नयाँ चालक अनुमतिपत्रको आवेदनमा कागजात के चाहिन्छ र कार्यालयले सफ्टवेयर दर्ता तथा परीक्षा कसरी अघि बढाउँछ?', 'Which documents accompany a new driving licence application and how does the office then register it in software and arrange examinations?', ['Chapter 4, Clause 12.3', 'Chapter 5, Clause 14.5(क)'], ['karya_ch4_१२_३', 'karya_ch5_१४_५_क'], []),
    (169, 'multi_evidence', 'multi_evidence', 'जाँचपास प्रमाणपत्र हराएपछि सामान्य प्रतिलिपि आवेदनमा चाहिने कागजात र जाँचपास शाखाले जारी गर्ने प्रतिलिपिको विशिष्ट प्रक्रिया के के हुन्?', 'For a lost fitness certificate, what are the general duplicate application documents and the specific duplicate issuing process at the fitness desk?', ['Chapter 3, Clause 11.9', 'Chapter 5, Clause 14.2(ख)'], ['karya_ch3_११_९', 'karya_ch5_१४_२_ख'], []),
    (170, 'multi_evidence', 'multi_evidence', 'यातायात कार्यालयका कुन मूल अभिलेख कहिल्यै धुल्याउन हुँदैन र अन्य कागजात के सर्त तथा अवधिपछि धुल्याउनुपर्छ?', 'Which core transport office records must be retained permanently, and under what conditions and retention periods may other records be destroyed?', ['Chapter 5, Clause 16.1', 'Chapter 5, Clause 16.2'], ['karya_ch5_१६_१', 'karya_ch5_१६_२'], []),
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
CHUNKS_PATH = BASE_DIR / "karyabidhi_chunks_with_new_embeddings.json"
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
            "Put this script beside karyabidhi_chunks_with_new_embeddings.json or use --chunks-file."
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
    navigation_ids = {x for x in coverage if not str(catalog[x].get("content") or "").strip()}
    print(f"Navigation-only chunks: {len(navigation_ids)}; substantive chunks: {len(coverage - navigation_ids)}")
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
    evidence_reports = [r for r in reports if r["question_type"] != "parent_reference"]
    navigation_reports = [r for r in reports if r["question_type"] == "parent_reference"]
    print_metrics("OVERALL", overall)
    print_metrics("SUBSTANTIVE EVIDENCE", metrics(evidence_reports, k))
    print_metrics("PARENT NAVIGATION", metrics(navigation_reports, k))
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
            "navigation_only_chunks": len(navigation_ids),
            "navigation_only_ids": sorted(navigation_ids),
            "substantive_chunks": len(coverage - navigation_ids),
        },
        "metrics": overall,
        "substantive_evidence_metrics": metrics(evidence_reports, k),
        "parent_navigation_metrics": metrics(navigation_reports, k),
        "substantive_metrics_by_language": breakdown(evidence_reports, "language", k),
        "parent_navigation_metrics_by_language": breakdown(navigation_reports, "language", k),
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
            "Static ground truth based on the supplied project chunk records, not independently "
            "verified against official legal publications. Parent-reference questions test "
            "navigation only: their source body text is empty and they do not establish "
            "substantive evidence. Consult substantive_evidence_metrics separately from "
            "overall. Candidate sibling confusers are "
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
