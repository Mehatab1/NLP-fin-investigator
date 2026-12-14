"""
Failure analysis of the final evaluation run (no re-running of the system).

Every test query of the full system is assigned to one outcome:
  correct                    automatic check passed
  retrieval_miss             no relevant passage in the adaptive top-5 (single-step view)
  abstained_with_evidence    relevant evidence was retrieved but the verifier/LLM abstained
  answered_incorrectly       an answer was accepted but failed the automatic check
  unanswerable_not_abstained the question is outside the corpus but an answer was given
Also computes the semantic similarity between the final answer and the reference
answer (cosine of MiniLM embeddings) as a softer quality signal, because the
automatic check requires exact numbers or key phrases.

Run:  python -m evaluation.analyse_failures
"""

import json

import pandas as pd

from finvest import config
from finvest.retrieval.dense import Embedder

RESULTS = config.EVAL_DIR / "results"


def outcome(row, retrieval_hit):
    if row["answer_correct"]:
        return "correct"
    if row["category"] == "unanswerable":
        return "unanswerable_not_abstained"
    if not retrieval_hit and row["company_coverage"] < 1:
        return "retrieval_miss"
    if row["decision"] == "abstain":
        return "abstained_with_evidence"
    return "answered_incorrectly"


def main():
    answers = pd.read_csv(RESULTS / "answers_per_query.csv")
    retrieval = pd.read_csv(RESULTS / "retrieval_per_query.csv")
    hits = retrieval[retrieval["strategy"] == "adaptive"].set_index("id")["Hit@5"].to_dict()
    queries = {q["id"]: q for q in json.loads((config.EVAL_DIR / "queries.json").read_text(encoding="utf-8"))}

    embedder = Embedder()
    full = answers[answers["system"] == "full_system"].copy()
    full["outcome"] = [outcome(row, hits.get(row["id"], 0) > 0) for _, row in full.iterrows()]
    answer_vectors = embedder.encode_passages(full["final_answer"].fillna("").tolist())
    reference_vectors = embedder.encode_passages([queries[i]["reference_answer"] for i in full["id"]])
    full["answer_reference_similarity"] = (answer_vectors * reference_vectors).sum(axis=1).round(3)

    table = pd.crosstab(full["category"], full["outcome"])
    table.to_csv(RESULTS / "failure_outcomes_by_category.csv")
    full[["id", "category", "outcome", "decision", "answer_reference_similarity", "final_answer"]].to_csv(
        RESULTS / "failure_analysis.csv", index=False)
    summary = {
        "outcome_counts": full["outcome"].value_counts().to_dict(),
        "mean_similarity_by_outcome": full.groupby("outcome")["answer_reference_similarity"].mean().round(3).to_dict(),
        "mean_similarity_by_category": full.groupby("category")["answer_reference_similarity"].mean().round(3).to_dict(),
    }
    (RESULTS / "failure_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
