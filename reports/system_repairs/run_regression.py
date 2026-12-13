"""
Versioned regression run for a repair stage (never overwrites historical results).
  70 test queries  -> reports/system_repairs/<tag>_answers_70.csv
  30 regression questions (formerly "unseen", UQ01-UQ30) -> reports/system_repairs/<tag>_responses_30.jsonl
Usage: python -m reports.system_repairs.run_regression --tag stage3a
"""
import argparse, json, time
from pathlib import Path
import pandas as pd
from evaluation.run_evaluation import load_queries, run_system
from finvest.storage.knowledge_base import KnowledgeBase
from finvest.retrieval.retrievers import Retriever
from finvest.nlp.intent import load_intent_classifier
from finvest.investigation.investigator import Investigator

OUT = Path("reports/system_repairs")
parser = argparse.ArgumentParser(); parser.add_argument("--tag", required=True); args = parser.parse_args()
retriever = Retriever(KnowledgeBase(), load_intent_classifier())
rows = run_system(retriever, load_queries(), args.tag)
pd.DataFrame(rows).to_csv(OUT / f"{args.tag}_answers_70.csv", index=False)
investigator = Investigator(retriever)
questions = pd.read_csv("reports/unseen_question_evaluation/unseen_questions_30.csv")
with open(OUT / f"{args.tag}_responses_30.jsonl", "w") as out:
    for _, q in questions.iterrows():
        started = time.perf_counter()
        r = investigator.investigate(q["question"].strip(), strategy="adaptive")
        v = r.get("verification") or {}
        out.write(json.dumps({"id": q["id"], "final_answer": r.get("final_answer"), "raw_answer": r.get("answer"),
                              "decision": v.get("decision"), "strategy": r.get("strategy"),
                              "claims": [{"claim": c.get("claim"), "label": c.get("label"), "citations": c.get("citations"),
                                          "fact_check": c.get("fact_check"), "reason": c.get("reason"),
                                          "citation_corrected": c.get("citation_corrected")} for c in v.get("claims", [])],
                              "evidence": [e.get("file_name") for e in r.get("evidence", [])],
                              "latency_s": round(time.perf_counter() - started, 2)}, default=str) + "\n")
        print(q["id"], v.get("decision"), flush=True)
print("done")
