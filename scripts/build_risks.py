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
        doc_chunks = [c for c in chunks if c["doc_id"] == document["doc_id"]]
        for item in risk.segment_risks(text):
            probe = " ".join(item["title"].split()[:8])
            chunk_id = next((c["chunk_id"] for c in doc_chunks if probe in c["text"]), doc_chunks[0]["chunk_id"])
            rows.append({"doc_id": document["doc_id"], "chunk_id": chunk_id, "ticker": document["ticker"],
                         "filing_year": int(document["document_date"][:4]), "header": item["header"],
                         "header_category": risk.header_category(item["header"]), "title": item["title"],
                         "text": item["text"], "keyword_category": risk.keyword_classify(item["text"])})
    predictions = risk.zero_shot_classify([row["text"] for row in rows])
    for row, (category, score) in zip(rows, predictions):
        row["category"], row["score"] = category, score
    database.replace_risks(rows)
    print(f"{len(rows)} risk factors from {len(documents)} documents classified in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
