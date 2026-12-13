"""Stage 3(b) impact: which regression questions get different years / quarters / periods (real fiscal calendar)."""
import json, subprocess, types, sys
import pandas as pd
from finvest.retrieval import query_analysis as new_qa
from finvest.retrieval.normalise import normalise_query
src = subprocess.run(["git", "show", "repair/stage3a:finvest/retrieval/query_analysis.py"], capture_output=True, text=True, check=True).stdout
old_qa = types.ModuleType("qa_old"); exec(compile(src, "qa_old", "exec"), old_qa.__dict__)
qs = [(q["id"], q["question"]) for q in json.load(open("evaluation/queries.json"))]
qs += list(pd.read_csv("reports/unseen_question_evaluation/unseen_questions_30.csv")[["id", "question"]].itertuples(index=False, name=None))
rows = []
for qid, text in qs:
    o_years, o_q = old_qa.find_years(text), old_qa.find_quarters(text)
    a = new_qa.analyse(text)
    if (o_years, o_q) != (a["years"], a["quarters"]) or a["periods"]:
        rows.append({"id": qid, "years_before": o_years, "years_after": a["years"], "quarters_before": o_q,
                     "quarters_after": a["quarters"], "periods": [(p["ticker"], p["fiscal_year"], p["quarter"]) for p in a["periods"]],
                     "normalised": normalise_query(text)})
pd.DataFrame(rows).to_csv("reports/system_repairs/stage3b_question_analysis_changes.csv", index=False)
for r in rows: print(r["id"], r["years_before"], "->", r["years_after"], "| q", r["quarters_before"], "->", r["quarters_after"], "|", r["periods"])
print(len(rows), "of", len(qs), "questions analysed differently")
