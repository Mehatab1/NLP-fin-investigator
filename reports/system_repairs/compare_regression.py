"""Before/after comparison for a repair stage. Baselines are the historical files, read only."""
import argparse, json
from pathlib import Path
import pandas as pd
from evaluation.metrics import is_abstention

OUT = Path("reports/system_repairs")
parser = argparse.ArgumentParser(); parser.add_argument("--tag", required=True); args = parser.parse_args()

def summary(frame):
    a = frame[frame.category != "unanswerable"]; u = frame[frame.category == "unanswerable"]
    shown = [not is_abstention(str(x)) for x in a.final_answer.fillna("")]
    wrong = [s and not c for s, c in zip(shown, a.answer_correct)]
    return {"accuracy_answerable": round(a.answer_correct.astype(float).mean(), 3),
            "unanswerable_declined": f"{int(u.answer_correct.sum())}/{len(u)}",
            "answered_rate": round(sum(shown) / len(a), 3), "wrong_shown_rate": round(sum(wrong) / len(a), 3)}

before = pd.read_csv("evaluation/results/paraphrase_original_answers_after.csv").set_index("id")
after = pd.read_csv(OUT / f"{args.tag}_answers_70.csv").set_index("id")
rows70 = []
for qid in after.index:
    b, a = bool(before.loc[qid, "answer_correct"]), bool(after.loc[qid, "answer_correct"])
    rows70.append({"set": "70-query test (regression)", "id": qid, "before_correct": b, "after_correct": a,
                   "before_decision": before.loc[qid, "decision"], "after_decision": after.loc[qid, "decision"],
                   "change": "fixed" if a and not b else "REGRESSION" if b and not a else "same"})
old30 = {json.loads(l)["id"]: json.loads(l) for l in open("reports/unseen_question_evaluation/raw_responses.jsonl")}
new30 = {json.loads(l)["id"]: json.loads(l) for l in open(OUT / f"{args.tag}_responses_30.jsonl")}
rows30 = []
for qid in sorted(new30):
    o, n = old30[qid], new30[qid]
    rows30.append({"set": "30-question regression (formerly unseen)", "id": qid,
                   "before_decision": o["decision"], "after_decision": n["decision"],
                   "answer_changed": (o["final_answer"] or "").strip() != (n["final_answer"] or "").strip(),
                   "before_answer": (o["final_answer"] or "")[:300], "after_answer": (n["final_answer"] or "")[:300]})
pd.DataFrame(rows70 + rows30).to_csv(OUT / f"{args.tag}_regression_detail.csv", index=False)
result = {"70_before": summary(before), "70_after": summary(after),
          "70_fixed": [r["id"] for r in rows70 if r["change"] == "fixed"],
          "70_regressions": [r["id"] for r in rows70 if r["change"] == "REGRESSION"],
          "30_changed": [r["id"] for r in rows30 if r["answer_changed"] or r["before_decision"] != r["after_decision"]]}
(OUT / f"{args.tag}_comparison.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=1))
for r in rows30:
    if r["id"] in result["30_changed"]:
        print("==", r["id"], r["before_decision"], "->", r["after_decision"]); print("  BEFORE:", r["before_answer"][:260]); print("  AFTER: ", r["after_answer"][:260])
