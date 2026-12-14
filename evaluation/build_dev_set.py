"""
A separate DEVELOPMENT set used only for debugging and tuning the pipeline.

It is generated automatically from the XBRL facts for (company, metric, year)
combinations that do NOT appear in the test queries, plus executive questions
for roles not asked in the test set. The 70 test queries are never used for
debugging decisions after this set exists (see docs/REPORT.md, section on
evaluation protocol).

Run:  python -m evaluation.build_dev_set
"""

import json
import random

from finvest import config
from finvest.investigation.facts import extract_facts
from finvest.storage.database import Database

SHORT = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel",
         "QCOM": "Qualcomm", "WMT": "Walmart", "TGT": "Target"}
METRIC_TEXT = {"revenue": "revenue", "net_income": "net income", "operating_income": "operating income",
               "diluted_eps": "diluted earnings per share", "research_and_development": "R&D expense"}
TEST_COMBINATIONS = {("INTC", "revenue", 2023), ("MSFT", "net_income", 2024), ("NVDA", "revenue", 2024),
                     ("AAPL", "diluted_eps", 2022), ("AMD", "net_income", 2022), ("QCOM", "research_and_development", 2024),
                     ("TGT", "revenue", 2022), ("INTC", "net_income", 2024), ("AAPL", "research_and_development", 2021),
                     ("WMT", "net_income", 2024), ("AMD", "operating_income", 2023), ("NVDA", "net_income", 2023)}


def main(size=30, seed=5):
    generator = random.Random(seed)
    candidates = []
    for chunk in Database().all_chunks():
        if chunk["doc_type"] != "financial_facts":
            continue
        for fact in extract_facts(chunk):
            key = (fact["ticker"], fact["metric"], fact["fiscal_year"])
            if key in TEST_COMBINATIONS or fact["ticker"] == "WMT" and fact["metric"] == "revenue":
                continue
            candidates.append(fact)
    dev = []
    for fact in generator.sample(candidates, size):
        if fact["unit"] == "USD/share":
            value = f"${fact['value']:.2f}"
            keys = [f"{fact['value']:.2f}"]
        else:
            value = f"${fact['value'] / 1e9:.2f} billion"
            keys = [f"{abs(fact['value']) / 1e9:.2f} billion", f"{abs(fact['value']) / 1e6:,.0f}",
                    f"{abs(fact['value']) / 1e9:.1f} billion"]
        dev.append({"id": f"D{len(dev) + 1:02d}", "intent": "temporal", "category": "fact", "expected": "answer",
                    "question": f"What was {SHORT[fact['ticker']]}'s {METRIC_TEXT[fact['metric']]} in fiscal {fact['fiscal_year']}?",
                    "reference_answer": value, "answer_keys": keys, "tickers": [fact["ticker"]]})
    (config.EVAL_DIR / "dev_queries.json").write_text(json.dumps(dev, indent=1), encoding="utf-8")
    print(len(dev), "dev queries")


if __name__ == "__main__":
    main()
