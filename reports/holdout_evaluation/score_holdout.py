"""
Score the holdout run against the frozen references (rules fixed in questions_frozen.json before the run).
  number        accepted answer contains the reference value (1 % tolerance, or 0.01 for per-share values)
  both_numbers  accepted answer contains both reference values
  winner        accepted answer names the expected company before any other corpus company
  contains      accepted answer contains the expected text
  set           accepted answer's company names vs expected set: correct if precision and recall >= 0.75
  abstain       system declines or asks for clarification (decision not accept/accept_filtered, or a clarification note)
A shown answer (accept / accept_filtered) that is not correct counts as "wrong shown".
"""
import csv, json, re, sys
D = "reports/holdout_evaluation/"
Q = {q["id"]: q for q in json.load(open(D + "questions_frozen.json"))}
# --corrected: apply reference_corrections.json (reference errors found after the run; documented there)
# --baseline: score raw_responses_baseline.jsonl (the same frozen questions run on the main branch, before the repairs)
RESPONSES = "raw_responses_baseline.jsonl" if "--baseline" in sys.argv else "raw_responses.jsonl"
SUFFIX = "_baseline" if "--baseline" in sys.argv else ""
if "--corrected" in sys.argv:
    SUFFIX += "_corrected"
    for qid, fix in json.load(open(D + "reference_corrections.json")).items():
        if not qid.startswith("_"):
            Q[qid] = {**Q[qid], **fix}
NAMES = ["Apple", "Microsoft", "NVIDIA", "AMD", "Intel", "Qualcomm", "Walmart", "Target"]
SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3}

def numbers(text):
    found = []
    for m in re.finditer(r"\$?\s?(\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand|B\b|M\b)?", text or ""):
        v = float(m.group(1).replace(",", ""))
        s = (m.group(2) or "").lower()
        s = {"b": "billion", "m": "million"}.get(s, s)
        found.append(v * SCALE.get(s, 1))
    return found

def has_value(text, value, unit):
    for n in numbers(text):
        if unit.startswith("USD/") and abs(n - value) <= 0.011:
            return True
        if not unit.startswith("USD/") and value and abs(abs(n) - abs(value)) <= 0.01 * abs(value) + 5e6:
            return True
    return False

def first_company(text):
    positions = [(m.start(), n) for n in NAMES for m in [re.search(rf"\b{n}\b", text or "")] if m]
    return min(positions)[1] if positions else None

rows = []
for line in open(D + RESPONSES):
    r = json.loads(line); q = Q[r["id"]]
    answer = r.get("final_answer") or ""
    shown = r.get("decision") in ("accept", "accept_filtered")
    body = answer.split("\n\nCoverage note:")[0].split("\n\nAmbiguity note:")[0]
    rule = q["scoring"]
    if rule == "abstain":
        correct = (not shown) or "Please name the company" in answer or "not in the corpus" in answer
    elif not shown:
        correct = False
    elif rule == "number":
        correct = has_value(body, q["value"], q["unit"])
    elif rule == "both_numbers":
        correct = all(has_value(body, v, "USD") for v in q["values"])
    elif rule == "winner":
        correct = first_company(body) == q["winner"]
    elif rule == "contains":
        correct = q["expected"].lower() in body.lower()
    elif rule == "set":
        named = {n for n in NAMES if re.search(rf"\b{n}\b", body)}
        expected = set(q["expected"])
        precision = len(named & expected) / len(named) if named else 0
        recall = len(named & expected) / len(expected) if expected else float(not named)
        correct = precision >= 0.75 and recall >= 0.75
    outcome = "correct" if correct else ("wrong_shown" if shown else "abstained")
    rows.append({"id": r["id"], "kind": q["kind"], "question": q["question"], "reference": q["reference"], "decision": r.get("decision"),
                 "outcome": outcome, "final_answer": answer[:600], "latency_s": r.get("latency_s"), "error": r.get("error")})
with open(D + f"holdout_scored{SUFFIX}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary = {"n": len(rows), "correct": sum(r["outcome"] == "correct" for r in rows),
           "wrong_shown": sum(r["outcome"] == "wrong_shown" for r in rows), "abstained": sum(r["outcome"] == "abstained" for r in rows)}
by_kind = {}
for r in rows:
    k = by_kind.setdefault(r["kind"], {"n": 0, "correct": 0, "wrong_shown": 0, "abstained": 0})
    k["n"] += 1; k[r["outcome"]] += 1
summary["by_kind"] = by_kind
json.dump(summary, open(D + f"holdout_summary{SUFFIX}.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
