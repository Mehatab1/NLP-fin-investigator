"""
Extract and classify the risk factors of all indexed 10-K Item 1A documents and store
them in the SQLite table risk_factors (run after scripts/build_index).

Run:  python -m scripts.build_risks
"""

import csv
import time

from finvest import config
from finvest.nlp import risk
from finvest.storage.database import Database


def main():
    database = Database()
    with open(config.DATA_DIR / "manifest.csv", encoding="utf-8") as handle:
        paths = {row["file"].split("/")[-1]: config.DATA_DIR / row["file"] for row in csv.DictReader(handle)}
    documents = [d for d in database.documents("indexed") if d["doc_type"] == "risk_factors"]
    chunks = database.all_chunks()
    rows = []
    started = time.perf_counter()
    for document in documents:
        text = paths[document["file_name"]].read_text(encoding="utf-8")
        rows += risk.document_risk_rows(text, document, chunks)   # same code path as an upload
    risk.classify_rows(rows)
    database.replace_risks(rows)
    print(f"{len(rows)} risk factors from {len(documents)} documents classified in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
