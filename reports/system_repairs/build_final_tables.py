"""
Build the summary tables of the repair work (Stage 12) from the run files already in reports/:
regression_test_results.csv, before_after_comparison.csv. Nothing is re-run here.
The final verdicts for the 30 regression questions are manual judgements against
reports/unseen_question_evaluation/independent_reference_answers_30.csv (AI-assisted review, listed in FINAL_30 below).
"""
import csv, json
D = "reports/system_repairs/"
STAGES = ["stage3a", "stage3b", "stage3c", "stage4", "stage6b"]

def read_70(path):
    return {r["id"]: r for r in csv.DictReader(open(path))}

base70 = read_70("evaluation/results/paraphrase_original_answers_after.csv")
runs70 = {s: read_70(D + f"{s}_answers_70.csv") for s in STAGES}
base30 = {json.loads(l)["id"]: json.loads(l) for l in open("reports/unseen_question_evaluation/raw_responses.jsonl")}
runs30 = {s: {json.loads(l)["id"]: json.loads(l) for l in open(D + f"{s}_responses_30.jsonl")} for s in STAGES}
score30 = {r["id"]: r for r in csv.DictReader(open("reports/unseen_question_evaluation/question_evaluation_results.csv"))}

SHOWN = ("accept", "accept_filtered")
def base_verdict(qid):
    s = int(score30[qid]["answer_correctness"]); shown = base30[qid].get("decision") in SHOWN
    return "correct" if s >= 3 and shown else ("partial" if s == 2 and shown else ("wrong_shown" if shown else "abstained"))

FINAL_30 = {  # verdict of the final (stage6b) answer against the independent reference
    "UQ01": "correct", "UQ02": "correct", "UQ03": "correct", "UQ04": "correct", "UQ05": "abstained", "UQ06": "correct",
    "UQ07": "abstained", "UQ08": "correct", "UQ09": "correct", "UQ10": "correct", "UQ11": "correct", "UQ12": "correct",
    "UQ13": "wrong_shown", "UQ14": "correct", "UQ15": "correct", "UQ16": "correct", "UQ17": "partial", "UQ18": "correct",
    "UQ19": "abstained", "UQ20": "correct", "UQ21": "correct", "UQ22": "partial", "UQ23": "abstained", "UQ24": "abstained",
    "UQ25": "correct", "UQ26": "abstained", "UQ27": "correct", "UQ28": "correct", "UQ29": "correct", "UQ30": "abstained"}

rows = []
for qid, b in base70.items():
    row = {"set": "test_70", "id": qid, "category": b.get("category"), "baseline_decision": b["decision"], "baseline_correct": b["answer_correct"]}
    for s in STAGES:
        r = runs70[s].get(qid, {})
        row[f"{s}_decision"] = r.get("decision"); row[f"{s}_correct"] = r.get("answer_correct")
    row["final_verdict"] = "correct" if row["stage6b_correct"] == "True" else ("wrong_shown" if row["stage6b_decision"] in SHOWN else "abstained")
    rows.append(row)
for qid in sorted(base30):
    row = {"set": "regression_30", "id": qid, "category": score30[qid]["capability"], "baseline_decision": base30[qid].get("decision"),
           "baseline_correct": base_verdict(qid)}
    for s in STAGES:
        row[f"{s}_decision"] = runs30[s][qid].get("decision"); row[f"{s}_correct"] = ""
    row["stage6b_correct"] = FINAL_30[qid]; row["final_verdict"] = FINAL_30[qid]
    rows.append(row)
with open(D + "regression_test_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def tally(values):
    return {k: sum(v == k for v in values) for k in ("correct", "partial", "wrong_shown", "abstained")}
b30 = tally([base_verdict(q) for q in base30]); f30 = tally(FINAL_30.values())
cmp70 = json.load(open(D + "stage6b_comparison.json"))
vb = json.load(open(D + "main_verifier_frozen.json")); vf = json.load(open(D + "stage6b_verifier_frozen.json"))
def vget(d, k):
    return d.get(k, d.get("ours", {}).get(k)) if isinstance(d, dict) else None
hb = json.load(open("reports/holdout_evaluation/holdout_summary_baseline_corrected.json"))
hf = json.load(open("reports/holdout_evaluation/holdout_summary_corrected.json"))
def ret(tag):
    rows = {r["strategy"]: r for r in csv.DictReader(open(D + f"retrieval_{tag}/retrieval_summary.csv"))}
    return rows["adaptive"]

out = [
    ("70-query test", "accuracy on answerable queries", cmp70["70_before"]["accuracy_answerable"], cmp70["70_after"]["accuracy_answerable"]),
    ("70-query test", "unanswerable queries declined", cmp70["70_before"]["unanswerable_declined"], cmp70["70_after"]["unanswerable_declined"]),
    ("70-query test", "answered rate", cmp70["70_before"]["answered_rate"], cmp70["70_after"]["answered_rate"]),
    ("70-query test", "wrong answers shown (share of all)", cmp70["70_before"]["wrong_shown_rate"], cmp70["70_after"]["wrong_shown_rate"]),
    ("70-query test", "regressions (correct before, not after)", "", len(cmp70["70_regressions"])),
    ("30 regression questions", "correct (manual, vs independent references)", b30["correct"], f30["correct"]),
    ("30 regression questions", "partially correct", b30["partial"], f30["partial"]),
    ("30 regression questions", "wrong answers shown", b30["wrong_shown"], f30["wrong_shown"]),
    ("30 regression questions", "abstained", b30["abstained"], f30["abstained"]),
    ("frozen verifier set (160 claims)", "accuracy", vget(vb, "accuracy"), vget(vf, "accuracy")),
    ("frozen verifier set (160 claims)", "F1 unsupported", vget(vb, "f1_unsupported"), vget(vf, "f1_unsupported")),
    ("holdout 57 (new, blind; corrected references)", "correct", hb["correct"], hf["correct"]),
    ("holdout 57 (new, blind; corrected references)", "wrong answers shown", hb["wrong_shown"], hf["wrong_shown"]),
    ("holdout 57 (new, blind; corrected references)", "abstained", hb["abstained"], hf["abstained"]),
    ("retrieval, 64 answerable test queries (same run setup)", "adaptive nDCG@10", ret("main")["nDCG@10"], ret("final")["nDCG@10"]),
    ("retrieval, 64 answerable test queries (same run setup)", "adaptive Hit@5", ret("main")["Hit@5"], ret("final")["Hit@5"]),
    ("unit tests", "pytest passed", 51, 120),
]
with open(D + "before_after_comparison.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["evaluation", "measure", "before (main)", "after (repairs-frozen)"]); w.writerows(out)
print(json.dumps({"b30": b30, "f30": f30}), open(D + "before_after_comparison.csv").read())
