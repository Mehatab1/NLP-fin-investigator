"""
Build the knowledge base from data/manifest.csv.

Steps
  1. Train the document classifier (TF-IDF + logistic regression) and report
     its 5-fold cross-validated macro-F1.
  2. Ingest every document of the manifest one by one (the same code path the
     app uses for uploads), then the duplicate test files.
  3. Save all indexes and write a JSON summary to evaluation/results/.

Run from the project root:   python -m scripts.build_index [--fresh]
"""

import argparse
import csv
import json
import shutil
import time

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, f1_score

from finvest import config
from finvest.ingestion import parsers, preprocessing
from finvest.nlp import document_classifier
from finvest.storage.knowledge_base import KnowledgeBase


def train_document_classifier(rows):
    texts = [preprocessing.preprocess(parsers.parse_document(config.DATA_DIR / r["file"])) for r in rows]
    labels = [r["doc_type"] for r in rows]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = cross_val_predict(document_classifier.build_classifier(),
                                    [t[:document_classifier.CHARACTERS_USED] for t in texts], labels, cv=folds)
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    macro_f1 = f1_score(labels, predictions, average="macro")
    print(f"Document classifier 5-fold CV macro-F1: {macro_f1:.3f}")
    classifier = document_classifier.train(texts, labels)
    document_classifier.save(classifier)
    return {"cv_macro_f1": macro_f1, "report": report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="delete the existing index first")
    args = parser.parse_args()
    if args.fresh and config.INDEX_DIR.exists():
        shutil.rmtree(config.INDEX_DIR)

    with open(config.DATA_DIR / "manifest.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    summary = {"document_classifier": train_document_classifier(rows)}

    knowledge_base = KnowledgeBase()
    started = time.perf_counter()
    results = []
    for number, row in enumerate(rows, start=1):
        result = knowledge_base.add_document(config.DATA_DIR / row["file"], hints=row)
        results.append(result)
        if number % 20 == 0:
            print(f"  {number}/{len(rows)} documents, {time.perf_counter() - started:.0f}s")
    for path in sorted((config.RAW_DIR / "duplicates").iterdir()):
        result = knowledge_base.add_document(path, hints={"origin": "duplicate test file"})
        results.append(result)
        print("  duplicate test:", result)
    knowledge_base.save()

    statuses = {}
    for result in results:
        statuses[result["status"]] = statuses.get(result["status"], 0) + 1
    summary.update({
        "documents_processed": len(results),
        "status_counts": statuses,
        "chunks": knowledge_base.bm25.num_documents,
        "relations": len(knowledge_base.database.all_relations()),
        "ingestion_seconds": round(time.perf_counter() - started, 1),
        "ingestion_log": results,
    })
    output = config.EVAL_DIR / "results" / "ingestion_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("ingestion_log", "document_classifier")}, indent=2))


if __name__ == "__main__":
    main()
