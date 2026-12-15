"""
Citation accuracy (requirement E4): does each shown claim cite the passage that supports it?

For every question the investigator runs as in the app. Every claim that is shown to the user
(label "supported") is reported with the citation the generator wrote and the citation that is
displayed after alignment (verifier.align_citations), plus the passage text, so a person can label it.

Automated metrics (computed by the verifier, NOT a human judgement):
  claims                     factual claims of all answers (abstention / computed sentences excluded)
  claim_support_rate         share of those claims labelled supported
  shown_claims               supported claims (the ones a user sees)
  precision_before           among shown claims WITH a generated citation: share whose cited passage
                             supports the claim on its own (what the user saw before alignment)
  precision_after            among shown claims with a displayed citation: share whose displayed passage
                             supports the claim on its own
  incorrect_citation_rate    1 - precision (before / after)
  citation_recall_after      share of shown claims that end with a passage that supports them on their own
  status_counts              correct / corrected / added / computed

Answers computed from the stored tables (risk, relation, fact table, scan) cite the rows' own passages
and are counted separately (table_claims).

Output (a new folder, nothing existing is overwritten):
  <out>/citation_metrics.json     the metrics above
  <out>/citation_review.csv       one row per shown claim, with an empty "human_label" column
                                  (correct / wrong / partial) for manual review

Run:  python -m evaluation.citation_eval --set regression30 --out reports/citation_evaluation
"""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from finvest import config

TABLE_STRATEGIES = {"risk_table", "relation_table", "fact_table", "contradiction_scan"}


def load_questions(name):
    if name == "regression30":
        path = config.PROJECT_ROOT / "reports/unseen_question_evaluation/unseen_questions_30.csv"
        with open(path, encoding="utf-8") as handle:
            return [(row["id"], row["question"]) for row in csv.DictReader(handle)]
    if name == "test70":
        queries = json.loads((config.EVAL_DIR / "queries.json").read_text(encoding="utf-8"))
        return [(q["id"], q["question"]) for q in queries if q["expected"] != "abstain"]
    raise ValueError(f"unknown set {name}")


def summarise(records):
    llm = [r for r in records if not r["table_answer"]]
    factual = [r for r in llm if r["label"] != "abstention"]
    shown = [r for r in factual if r["label"] == "supported"]
    with_original = [r for r in shown if r["original_citations"]]
    with_display = [r for r in shown if r["displayed_citations"]]
    precise_before = [r for r in with_original if r["citation_status"] == "correct"]
    precise_after = [r for r in with_display if r["citation_status"] in ("correct", "corrected", "added")]

    def share(part, whole):
        return round(len(part) / len(whole), 3) if whole else None
    return {
        "answers": len({r["id"] for r in records}),
        "claims": len(factual), "claim_support_rate": share(shown, factual), "shown_claims": len(shown),
        "shown_with_generated_citation": len(with_original), "shown_with_displayed_citation": len(with_display),
        "precision_before": share(precise_before, with_original),
        "precision_after": share(precise_after, with_display),
        "incorrect_citation_rate_before": None if not with_original else round(1 - len(precise_before) / len(with_original), 3),
        "incorrect_citation_rate_after": None if not with_display else round(1 - len(precise_after) / len(with_display), 3),
        "citation_recall_after": share(precise_after, shown),
        "status_counts": dict(Counter(r["citation_status"] for r in shown)),
        "table_claims": dict(Counter(r["label"] for r in records if r["table_answer"])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="regression30", choices=["regression30", "test70"])
    parser.add_argument("--out", default="reports/citation_evaluation")
    args = parser.parse_args()
    out = config.PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    from finvest.investigation.investigator import Investigator
    from finvest.nlp.intent import load_intent_classifier
    from finvest.retrieval.retrievers import Retriever
    from finvest.storage.knowledge_base import KnowledgeBase
    investigator = Investigator(Retriever(KnowledgeBase(), load_intent_classifier()))

    records, started = [], time.perf_counter()
    for question_id, question in load_questions(args.set):
        result = investigator.investigate(question)
        context = result.get("context") or []
        table = result["strategy"] in TABLE_STRATEGIES
        for claim in result["verification"]["claims"] if result.get("verification") else []:
            shown = claim.get("citations", [])
            passages = [context[n - 1] for n in shown if 1 <= n <= len(context)]
            records.append({
                "id": question_id, "question": question, "table_answer": table, "claim": claim["claim"],
                "label": claim["label"], "citation_status": claim.get("citation_status", "table" if table else ""),
                "original_citations": claim.get("original_citations", shown),
                "displayed_citations": shown,
                "passage_files": " | ".join(p.get("file_name", "") for p in passages),
                "passage_text": " | ".join(p.get("text", "")[:600] for p in passages),
                "reason": claim.get("reason", ""),
            })
        print(question_id, result.get("verification_status"), flush=True)

    metrics = summarise(records)
    metrics.update({"set": args.set, "seconds": round(time.perf_counter() - started, 1),
                    "note": "automated metrics computed by the verifier; human_label in citation_review.csv is "
                            "for manual review and is empty until a person fills it in"})
    (out / f"citation_metrics_{args.set}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fields = ["id", "question", "table_answer", "claim", "label", "citation_status", "original_citations",
              "displayed_citations", "passage_files", "passage_text", "reason", "human_label"]
    with open(out / f"citation_review_{args.set}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            if record["label"] == "supported":
                writer.writerow({**record, "human_label": ""})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
