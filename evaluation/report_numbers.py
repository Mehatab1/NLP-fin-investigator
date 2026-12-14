"""Small helper that prints the numbers used in docs/REPORT.md from the saved result files."""
import json
import pandas as pd
from evaluation import metrics
from evaluation.run_evaluation import summarise
from finvest import config

R = config.EVAL_DIR / "results"
queries = {q["id"]: q for q in json.loads((config.EVAL_DIR / "queries.json").read_text(encoding="utf-8"))}

# v1 (first run, 1.5B model) rescored with the corrected metric, for a fair comparison
v1 = pd.read_csv(R / "v1_initial" / "answers_per_query.csv")
v1["answer_correct"] = [metrics.answer_is_correct(queries[i], str(a)) for i, a in zip(v1["id"], v1["final_answer"].fillna(""))]
v1_summary = summarise(v1)
(R / "v1_initial" / "answer_summary_rescored.json").write_text(json.dumps(v1_summary, indent=2), encoding="utf-8")
print("V1", {k: {m: v[m] for m in ["answer_accuracy_answerable", "precision_of_given_answers", "false_abstention_rate"]} for k, v in v1_summary.items()})

final = pd.read_csv(R / "answers_per_query.csv")
multi = final[final["intent"] == "multi_hop"]
print("MULTI-HOP subset accuracy:", multi.groupby("system")["answer_correct"].mean().round(3).to_dict())
print("MULTI-HOP wrong answers given:", multi.groupby("system").apply(
    lambda g: int(((~g["answer_correct"].astype(bool)) & [not metrics.is_abstention(str(a)) for a in g["final_answer"]]).sum())).to_dict())
full = final[final["system"] == "full_system"]
print("by category full:", full.groupby("category")["answer_correct"].mean().round(2).to_dict())
print("intent accuracy of router on test:", round((full["predicted_intent"] == full["intent"]).mean(), 3))
