"""
Stress test with 18 questions written by the student after the audit (two per capability,
including the defects found in the audit). They are run before and after the audit fixes;
the outputs are stored for manual inspection (there is no automatic gold standard).

Run:  python -m evaluation.stress_test [--label after]
"""

import argparse
import json

from finvest import config
from finvest.investigation.investigator import Investigator
from finvest.nlp.intent import load_intent_classifier
from finvest.retrieval.retrievers import Retriever
from finvest.storage.knowledge_base import KnowledgeBase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="after")
    args = parser.parse_args()
    questions = json.loads((config.EVAL_DIR / "stress_test_questions.json").read_text(encoding="utf-8"))
    investigator = Investigator(Retriever(KnowledgeBase(), load_intent_classifier()))
    results = []
    for item in questions:
        result = investigator.investigate(item["question"])
        verification = result["verification"]
        results.append({**item, "route": result["strategy"], "intent": result["intent"],
                        "decision": verification["decision"], "supported_ratio": verification["supported_ratio"],
                        "final_answer": result["final_answer"], "missing": result["missing"],
                        "conflicts": [(p["fact_a"]["file_name"], p["fact_b"]["file_name"])
                                      for p in result["contradictions"]["genuine_contradictions"]],
                        "evidence": [e["file_name"] for e in result["context"]],
                        "latency_s": result["timings"].get("total")})
        print(item["id"], result["strategy"], verification["decision"], result["final_answer"][:150].replace("\n", " "))
    output = config.EVAL_DIR / "results" / f"stress_test_{args.label}.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
