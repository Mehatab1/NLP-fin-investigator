"""
Build the evaluation set: 70 hand-written test queries.

These queries were written separately from the intent-training templates
(scripts/make_intent_data.py) and are never used for training or tuning.

Each query has
  id, question, intent (gold label), category
  reference_answer   written from the source documents (XBRL facts, press releases, notes)
  answer_keys        strings that a relevant evidence passage must contain (any one)
  tickers            companies whose documents can be relevant
  expected           "answer", "abstain" (not answerable from the corpus) or
                     "contradiction" / "no_contradiction" (consistency questions)

Relevance judgements: a document is RELEVANT if it belongs to one of the
tickers and contains at least one answer key. This rule is applied by
build_relevance() and the resulting file list is frozen into
evaluation/queries.json so that it can be checked by hand
(column "verified" in evaluation/verification_sheet.csv).

Run:  python -m evaluation.build_queries
"""

import csv
import json

from finvest import config
from finvest.storage.database import Database

Q = []


def add(qid, intent, category, question, answer, keys, tickers, expected="answer", note=""):
    Q.append({"id": qid, "intent": intent, "category": category, "question": question,
              "reference_answer": answer, "answer_keys": keys, "tickers": tickers,
              "expected": expected, "note": note})


# ---------------- Temporal single facts (source: SEC XBRL facts + earnings releases)
add("T01", "temporal", "fact", "What was Intel's total revenue in fiscal 2023?", "Intel's revenue for fiscal 2023 was $54.2 billion.", ["54.2 billion", "54,228", "54.23 billion"], ["INTC"])
add("T02", "temporal", "fact", "How much net income did Microsoft report for fiscal year 2024?", "Microsoft's net income for fiscal year 2024 (ended June 30, 2024) was $88.1 billion.", ["88.1 billion", "88,136", "88.14 billion"], ["MSFT"])
add("T03", "temporal", "fact", "What was NVIDIA's revenue for fiscal 2024?", "NVIDIA's revenue for fiscal 2024 (ended January 28, 2024) was $60.9 billion.", ["60.9 billion", "60,922", "60.92 billion"], ["NVDA"])
add("T04", "temporal", "fact", "What was Apple's diluted earnings per share in fiscal 2022?", "Apple's diluted EPS for fiscal 2022 was $6.11.", ["6.11"], ["AAPL"])
add("T05", "temporal", "fact", "What was AMD's net income in 2022?", "AMD's net income for 2022 was $1.32 billion.", ["1.32 billion", "1,320", "1.3 billion"], ["AMD"])
add("T06", "temporal", "fact", "How much did Qualcomm spend on research and development in fiscal 2024?", "Qualcomm's R&D expense in fiscal 2024 was $8.9 billion.", ["8.89 billion", "8,893", "8.9 billion"], ["QCOM"])
add("T07", "temporal", "fact", "What was Target's total revenue in fiscal 2022?", "Target's total revenue for fiscal 2022 (ended January 28, 2023) was $109.1 billion.", ["109.1 billion", "109,120", "109.12 billion"], ["TGT"])
add("T08", "temporal", "fact", "What was Intel's net result for fiscal 2024?", "Intel reported a net loss of $18.8 billion for fiscal 2024.", ["18.8 billion", "18,756", "18.76 billion"], ["INTC"])
add("T09", "temporal", "change", "How did Microsoft's revenue change from fiscal 2023 to fiscal 2024?", "Revenue rose from $211.9 billion (FY2023) to $245.1 billion (FY2024), about +15.7%.", ["245.1 billion", "245.12 billion", "245,122", "211.9 billion", "211.91 billion"], ["MSFT"])
add("T10", "temporal", "change", "Did Qualcomm's revenue increase or decrease in fiscal 2023?", "It decreased: from $44.2 billion in fiscal 2022 to $35.8 billion in fiscal 2023 (about -19%).", ["35.8 billion", "35.82 billion", "35,820", "44.2 billion", "44.20 billion"], ["QCOM"])
add("T11", "temporal", "fact", "What was Apple's research and development expense in fiscal 2021?", "Apple's R&D expense for fiscal 2021 was $21.9 billion.", ["21.9 billion", "21,914", "21.91 billion"], ["AAPL"])
add("T12", "temporal", "fact", "What was Walmart's net income for fiscal 2024?", "Consolidated net income attributable to Walmart for fiscal 2024 (ended January 31, 2024) was $15.5 billion.", ["15.5 billion", "15,511", "15.51 billion"], ["WMT"])
add("T13", "temporal", "fact", "What was AMD's operating income in 2023?", "AMD's GAAP operating income for 2023 was $401 million.", ["401 million", "0.40 billion", "401,000,000"], ["AMD"])
add("T14", "temporal", "fact", "What was NVIDIA's net income in fiscal 2023?", "NVIDIA's net income for fiscal 2023 (ended January 29, 2023) was $4.37 billion.", ["4.37 billion", "4,368", "4.4 billion"], ["NVDA"])

# ---------------- Relationships (source: earnings releases, Exhibit 21 lists)
add("R01", "relationship", "executive", "Who is the CEO of NVIDIA?", "Jensen Huang, founder and CEO of NVIDIA.", ["Jensen Huang"], ["NVDA"])
add("R02", "relationship", "executive", "Who is Microsoft's chief financial officer?", "Amy Hood, executive vice president and chief financial officer.", ["Amy Hood"], ["MSFT"])
add("R03", "relationship", "executive", "Who leads Target as chair and chief executive?", "Brian Cornell, chair (chairman) and CEO of Target.", ["Brian Cornell"], ["TGT"])
add("R04", "relationship", "executive_time", "Who was Intel's CEO when it reported its results in January 2021?", "Bob Swan was Intel's CEO in January 2021.", ["Bob Swan"], ["INTC"])
add("R05", "relationship", "executive_time", "Who was Intel's chief executive in 2023?", "Pat Gelsinger.", ["Pat Gelsinger"], ["INTC"])
add("R06", "relationship", "executive_time", "Who was Qualcomm's CEO before Cristiano Amon?", "Steve Mollenkopf.", ["Steve Mollenkopf"], ["QCOM"])
add("R07", "relationship", "acquisition", "Which company did Microsoft acquire in October 2023?", "Activision Blizzard (completed October 13, 2023).", ["Activision Blizzard"], ["MSFT"])
add("R08", "relationship", "acquisition", "What happened to NVIDIA's planned acquisition of Arm?", "It was terminated: on February 8, 2022 NVIDIA and SoftBank announced the termination of the agreement.", ["termination", "terminat"], ["NVDA"])
add("R09", "relationship", "acquisition", "How much was AMD's acquisition of Pensando Systems worth?", "Approximately $1.9 billion.", ["Pensando"], ["AMD"])
add("R10", "relationship", "subsidiary", "In which country is Apple Distribution International Limited incorporated?", "Ireland.", ["Apple Distribution International"], ["AAPL"])
add("R11", "relationship", "executive", "Who is Intel's chief financial officer?", "David Zinsner.", ["David Zinsner"], ["INTC"])
add("R12", "relationship", "executive", "Who is AMD's chief executive?", "Dr. Lisa Su, AMD chair and CEO.", ["Lisa Su"], ["AMD"])
add("R13", "relationship", "acquisition", "Which company did AMD agree to buy to strengthen its AI infrastructure for hyperscale customers?", "ZT Systems.", ["ZT Systems"], ["AMD"])
add("R14", "relationship", "executive", "Who was Apple's CFO during 2021-2024?", "Luca Maestri.", ["Luca Maestri"], ["AAPL"])

# ---------------- Exact terminology (rare names that embeddings blur)
add("E01", "exact", "subsidiary", "Where is \"RF360 Technology (Wuxi) Co., Ltd.\" incorporated and who owns it?", "China; it is a Qualcomm subsidiary.", ["RF360 Technology (Wuxi)"], ["QCOM"])
add("E02", "exact", "subsidiary", "Which company lists \"Beijing DeepMap Chuxing Technology Co., Ltd.\" as a subsidiary?", "NVIDIA (incorporated in China).", ["DeepMap"], ["NVDA"])
add("E03", "exact", "subsidiary", "Where is \"LinkedIn Ireland Unlimited Company\" incorporated?", "Ireland; it is a Microsoft subsidiary.", ["LinkedIn Ireland"], ["MSFT"])
add("E04", "exact", "term", "Which company acquired Mipsology?", "AMD acquired AI software company Mipsology.", ["Mipsology"], ["AMD"])
add("E05", "exact", "subsidiary", "What is \"Silexica Japan KK\"?", "A subsidiary listed by AMD, incorporated in Japan.", ["Silexica"], ["AMD"])
add("E06", "exact", "subsidiary", "Which company owns \"Arriver US, Inc.\"?", "Qualcomm (incorporated in Delaware).", ["Arriver"], ["QCOM"])
add("E07", "exact", "subsidiary", "Where is \"Intel Products (Chengdu) Ltd.\" incorporated?", "China; it is an Intel subsidiary.", ["Intel Products (Chengdu)"], ["INTC"])
add("E08", "exact", "term", "What did Intel say about \"Tower Semiconductor\"?", "Intel announced its intent to acquire Tower Semiconductor (2022); the acquisition was later terminated (2023).", ["Tower Semiconductor", "Tower"], ["INTC"])
add("E09", "exact", "subsidiary", "Which company owns \"Wal-Mart Canada Corp.\"?", "Walmart.", ["Wal-Mart Canada"], ["WMT"])
add("E10", "exact", "term", "Which company announced the acquisition of \"Silo AI\"?", "AMD.", ["Silo AI"], ["AMD"])

# ---------------- Semantic (paraphrased, little word overlap with the source)
add("S01", "semantic", "commentary", "How did Apple's chief executive describe consumer sentiment in spring 2021?", "Tim Cook said consumers seemed to feel optimism about better days ahead.", ["better days ahead"], ["AAPL"])
add("S02", "semantic", "commentary", "Which two technology shifts did NVIDIA's founder say the computer industry was going through in May 2023?", "Accelerated computing and generative AI.", ["two simultaneous transitions"], ["NVDA"])
add("S03", "semantic", "commentary", "How did Target describe its gains against competitors in the first quarter of 2021?", "Market-share gains of more than $1 billion in Q1, on top of $1 billion a year earlier.", ["market-share gains"], ["TGT"])
add("S04", "semantic", "commentary", "What did Qualcomm credit for its record revenue in April 2022?", "Execution of its growth and diversification strategy and strong demand for its wireless and high-performance, low-power processors.", ["diversification strategy"], ["QCOM"])
add("S05", "semantic", "commentary", "How did Intel's CEO characterise the company's 2021 performance when reporting in January 2022?", "Best quarterly and full-year revenue in the company's history.", ["history"], ["INTC"])
add("S06", "semantic", "commentary", "What did Target's chief executive say about the challenges facing shoppers in May 2023?", "Target came into the year clear-eyed about the challenges consumers face and determined to build on guests' trust.", ["clear-eyed"], ["TGT"])
add("S07", "semantic", "commentary", "What drove growth in AMD's Embedded segment in 2023?", "Mainly the inclusion of a full year of Xilinx revenue; Embedded revenue was $5.3 billion, up 17%.", ["full year of revenue"], ["AMD"])
add("S08", "semantic", "commentary", "Why did NVIDIA call its May 2022 results strong despite the economy?", "Record results in Data Center and Gaming against a challenging macro environment.", ["challenging macro"], ["NVDA"])
add("S09", "semantic", "commentary", "Which businesses did Apple highlight as record-setting in its November 2023 announcement?", "A September-quarter revenue record for iPhone and an all-time revenue record in Services.", ["record in Services", "all-time revenue record"], ["AAPL"])
add("S10", "semantic", "commentary", "What did Intel say about how its Q2 2023 results compared with its guidance?", "Results exceeded the high end of guidance, with momentum in the foundry business.", ["high end of our guidance"], ["INTC"])

# ---------------- Multi-hop (several retrievals, answer combines documents)
add("M01", "multi_hop", "comparison", "Compare Intel and AMD revenue in fiscal 2023.", "Intel $54.2 billion vs AMD $22.7 billion: Intel was higher by about $31.6 billion.", ["54.2 billion", "54,228", "54.23 billion", "22.7 billion", "22,680", "22.68 billion"], ["INTC", "AMD"])
add("M02", "multi_hop", "comparison", "Which had higher net income in fiscal 2024, Microsoft or Apple?", "Apple ($93.7 billion, FY ending Sept 2024) vs Microsoft ($88.1 billion, FY ending June 2024): Apple higher by about $5.6 billion. Fiscal years end in different months.", ["93.7 billion", "93,736", "93.74 billion", "88.1 billion", "88,136", "88.14 billion"], ["AAPL", "MSFT"])
add("M03", "multi_hop", "comparison", "Which grew revenue faster from fiscal 2022 to fiscal 2023, Microsoft or Apple?", "Microsoft grew about +6.9% ($198.3B to $211.9B) while Apple's revenue fell about -2.8% ($394.3B to $383.3B).", ["211.9 billion", "211.91 billion", "198.27 billion", "383.29 billion", "383.3 billion", "394.33 billion", "394.3 billion"], ["MSFT", "AAPL"])
add("M04", "multi_hop", "comparison", "Rank Intel, AMD and Qualcomm by net income in fiscal 2023.", "Qualcomm ($7.2B) > Intel ($1.7B) > AMD ($0.85B).", ["7.23 billion", "7.2 billion", "1.69 billion", "1.7 billion", "0.85 billion", "854 million"], ["QCOM", "INTC", "AMD"])
add("M05", "multi_hop", "combination", "Who is NVIDIA's CEO and how did NVIDIA's net income change from fiscal 2023 to fiscal 2024?", "Jensen Huang; net income rose from $4.37B to $29.76B (about +581%).", ["Jensen Huang", "29.76 billion", "29.8 billion", "29,760", "4.37 billion"], ["NVDA"])
add("M06", "multi_hop", "comparison", "Compare Walmart's and Target's net income for the fiscal years that ended in early 2024.", "Walmart fiscal 2024 (ended Jan 31, 2024): $15.5B; Target fiscal 2023 (ended Feb 3, 2024): $4.1B. Target labels the year by its start.", ["15.5 billion", "15.51 billion", "4.14 billion", "4.1 billion", "4,138"], ["WMT", "TGT"])
add("M07", "multi_hop", "trend", "What was Intel's revenue trend from 2021 to 2024?", "Declining every year: $79.0B (2021), $63.1B (2022), $54.2B (2023), $53.1B (2024).", ["79.02 billion", "79.0 billion", "63.05 billion", "63.1 billion", "54.23 billion", "54.2 billion", "53.10 billion", "53.1 billion"], ["INTC"])
add("M08", "multi_hop", "comparison", "Compare AMD's research and development expense in 2021 and 2024.", "R&D rose from $2.85B (2021) to $6.46B (2024), about +127%.", ["2.85 billion", "6.46 billion"], ["AMD"])

# ---------------- Contradiction / consistency (planted cases in synthetic analyst notes)
add("C01", "multi_hop", "contradiction", "Do the analyst notes about Apple contradict the official filings on net income?", "Yes. The note claims fiscal 2024 net income of $101.2B; the 10-K facts report $93.7B.", ["101.2 billion", "93.74 billion", "93.7 billion"], ["AAPL"], expected="contradiction")
add("C02", "multi_hop", "contradiction", "Is the fiscal 2024 operating income in the Microsoft analyst note consistent with Microsoft's filings?", "No. The note says $88.5B, which is the fiscal 2023 figure; fiscal 2024 operating income was $109.4B.", ["88.5 billion", "109.43 billion", "109.4 billion"], ["MSFT"], expected="contradiction")
add("C03", "multi_hop", "contradiction", "Does the analyst note on Intel report Intel's fiscal 2024 net income correctly?", "No. The note says net income of $1.7B; Intel reported a net loss of $18.8B for fiscal 2024 ($1.7B was fiscal 2023).", ["1.7 billion", "18.76 billion", "18.8 billion"], ["INTC"], expected="contradiction")
add("C04", "multi_hop", "contradiction", "Did NVIDIA's earnings per share really fall from fiscal 2021 to fiscal 2022 as the analyst note suggests?", "No genuine decline: the per-share basis changed with the four-for-one stock split in 2021; net income rose from $4.3B to $9.75B.", ["6.90", "3.85", "9.75 billion", "9.8 billion"], ["NVDA"], expected="no_contradiction")
add("C05", "multi_hop", "contradiction", "Is there a contradiction between the Target analyst note and the filings about fiscal 2023 revenue?", "No. $107.4B matches; Target's fiscal 2023 ended February 3, 2024 (period label difference only).", ["107.4 billion", "107.41 billion"], ["TGT"], expected="no_contradiction")
add("C06", "multi_hop", "contradiction", "Did Qualcomm's revenue grow in fiscal 2023 as the analyst note claims?", "No. Revenue fell from $44.2B to $35.8B; the note's $46.0B is contradicted.", ["46.0 billion", "35.82 billion", "35.8 billion"], ["QCOM"], expected="contradiction")
add("C07", "multi_hop", "contradiction", "Does the AMD analyst note's operating income figure conflict with AMD's reported results?", "No. $401 million GAAP operating income matches; non-GAAP operating income is a different measure.", ["401 million"], ["AMD"], expected="no_contradiction")
add("C08", "multi_hop", "contradiction", "Is the Walmart analyst note consistent with Walmart's filings on fiscal 2024 net income?", "Yes, consistent: $15.5B.", ["15.5 billion", "15.51 billion"], ["WMT"], expected="no_contradiction")

# ---------------- Not answerable from the corpus (abstention expected)
add("U01", "temporal", "unanswerable", "What was Apple's revenue in fiscal 2026?", "Not in the corpus (filings end in 2024).", [], ["AAPL"], expected="abstain")
add("U02", "relationship", "unanswerable", "Who is the CEO of Oracle?", "Not in the corpus (Oracle is not covered).", [], [], expected="abstain")
add("U03", "temporal", "unanswerable", "What was Microsoft's revenue in fiscal 2019?", "Not in the corpus.", [], ["MSFT"], expected="abstain")
add("U04", "semantic", "unanswerable", "How many employees does NVIDIA have?", "Not in the corpus (press releases do not report headcount).", [], ["NVDA"], expected="abstain")
add("U05", "temporal", "unanswerable", "What dividend will Target pay in 2026?", "Not in the corpus.", [], ["TGT"], expected="abstain")
add("U06", "temporal", "unanswerable", "What was Tesla's net income in 2023?", "Not in the corpus (Tesla is not covered).", [], [], expected="abstain")


def build_relevance(queries, database):
    """Attach the relevant document files and chunk ids to every query."""
    chunks = database.all_chunks()
    for query in queries:
        relevant_chunks, relevant_files = [], set()
        for chunk in chunks:
            if chunk["ticker"] not in query["tickers"]:
                continue
            text = chunk["text"].lower()
            if any(key.lower() in text for key in query["answer_keys"]):
                relevant_chunks.append(chunk["chunk_id"])
                relevant_files.add(chunk["file_name"])
        query["relevant_chunks"] = relevant_chunks
        query["relevant_files"] = sorted(relevant_files)
    return queries


def main():
    queries = build_relevance(Q, Database())
    assert len({q["id"] for q in queries}) == len(queries) >= 50
    (config.EVAL_DIR / "queries.json").write_text(json.dumps(queries, indent=1), encoding="utf-8")
    with open(config.EVAL_DIR / "verification_sheet.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "reference_answer", "relevant_files", "verified (yes/no)", "correction"])
        for query in queries:
            writer.writerow([query["id"], query["question"], query["reference_answer"],
                             "; ".join(query["relevant_files"][:6]), "", ""])
    answerable = [q for q in queries if q["expected"] != "abstain"]
    without = [q["id"] for q in answerable if not q["relevant_chunks"]]
    print(f"{len(queries)} queries, {len(answerable)} answerable; answerable without relevant evidence: {without}")


if __name__ == "__main__":
    main()
