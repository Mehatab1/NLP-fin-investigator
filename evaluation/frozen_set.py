"""
Check, run and score a frozen question set (the holdout protocol, for reports/fresh_holdout/ and similar folders).

    python -m evaluation.frozen_set selftest                              # scorer reproduces the stored holdout scores
    python -m evaluation.frozen_set check --dir reports/fresh_holdout     # hash + verification sheet; no model
    python -m evaluation.frozen_set run   --dir reports/fresh_holdout     # ONE blind run (GPU); refuses if check fails
    python -m evaluation.frozen_set score --dir reports/fresh_holdout
    python -m evaluation.frozen_set score-verified --dir reports/fresh_holdout   # after the person's check; no rerun

The scoring rules are those of reports/holdout_evaluation/score_holdout.py, unchanged; "selftest" proves it by
re-scoring the stored 13 Dec holdout responses. Nothing is overwritten: "run" refuses if raw_responses.jsonl exists
and "score" refuses if its outputs exist. Reference corrections found by the student before the run go to
reference_corrections.json in the set's folder and are always applied when scoring.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback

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


def score_one(q, r):
    answer = r.get("final_answer") or ""
    shown = r.get("decision") in ("accept", "accept_filtered")
    body = answer.split("\n\nCoverage note:")[0].split("\n\nAmbiguity note:")[0]
    rule = q["scoring"]
    if rule == "manual" and not shown:
        return "abstained"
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
    elif rule == "all_of":           # every listed term must appear in the shown answer
        correct = all(term.lower() in body.lower() for term in q["expected"])
    elif rule == "manual":           # judged by a person against the frozen rubric (manual_scores.csv)
        return "manual_review" if shown else "abstained"
    elif rule == "set":
        named = {n for n in NAMES if re.search(rf"\b{n}\b", body)}
        expected = set(q["expected"])
        precision = len(named & expected) / len(named) if named else 0
        recall = len(named & expected) / len(expected) if expected else float(not named)
        correct = precision >= 0.75 and recall >= 0.75
    else:
        raise ValueError(rule)
    return "correct" if correct else ("wrong_shown" if shown else "abstained")


def score(questions, responses_path, corrections=None):
    Q = {q["id"]: dict(q) for q in questions}
    for qid, fix in (corrections or {}).items():
        if not qid.startswith("_"):
            Q[qid].update(fix)
    rows = []
    for line in open(responses_path):
        r = json.loads(line)
        q = Q[r["id"]]
        rows.append({"id": r["id"], "kind": q["kind"], "question": q["question"], "reference": q["reference"],
                     "decision": r.get("decision"), "outcome": score_one(q, r),
                     "final_answer": (r.get("final_answer") or "")[:600], "latency_s": r.get("latency_s"),
                     "error": r.get("error")})
    summary = {"n": len(rows)}
    outcomes = ["correct", "wrong_shown", "abstained"] + (["manual_review"] if any(r["outcome"] == "manual_review" for r in rows) else [])
    for k in outcomes:
        summary[k] = sum(r["outcome"] == k for r in rows)
    by_kind = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"n": 0, **{o: 0 for o in outcomes}})
        k["n"] += 1
        k[r["outcome"]] += 1
    summary["by_kind"] = by_kind
    return rows, summary


def selftest():
    d = "reports/holdout_evaluation/"
    questions = json.load(open(d + "questions_frozen.json"))
    corrections = json.load(open(d + "reference_corrections.json"))
    ok = True
    for responses, corrected, stored in [("raw_responses_baseline.jsonl", False, "holdout_summary_baseline.json"),
                                         ("raw_responses_baseline.jsonl", True, "holdout_summary_baseline_corrected.json"),
                                         ("raw_responses.jsonl", False, "holdout_summary.json"),
                                         ("raw_responses.jsonl", True, "holdout_summary_corrected.json")]:
        _, summary = score(questions, d + responses, corrections if corrected else None)
        same = summary == json.load(open(d + stored))
        ok &= same
        print(("OK  " if same else "DIFF"), stored, summary["correct"], summary["wrong_shown"], summary["abstained"])
    return ok


def check(folder):
    problems = []
    digest = hashlib.sha256(open(folder + "questions_frozen.json", "rb").read()).hexdigest()
    if digest not in open(folder + "FROZEN.txt").read():
        problems.append("questions_frozen.json changed after freezing")
    questions = json.load(open(folder + "questions_frozen.json"))
    sheet = {r["id"]: r for r in csv.DictReader(open(folder + "verification_sheet.csv"))}
    corrections_path = folder + "reference_corrections.json"
    corrections = json.load(open(corrections_path)) if os.path.exists(corrections_path) else {}
    for q in questions:
        row = sheet.get(q["id"])
        if not row or row["verdict"].strip().lower() not in ("yes", "corrected") or not row["checked_by"].strip():
            problems.append(f"{q['id']}: reference not verified by a person (verdict yes/corrected + checked_by)")
        elif row["verdict"].strip().lower() == "corrected" and q["id"] not in corrections:
            problems.append(f"{q['id']}: marked corrected but no entry in reference_corrections.json")
    return digest, questions, corrections, problems


def run(folder):
    digest, questions, _, problems = check(folder)
    if problems:
        sys.exit("refusing to run:\n  " + "\n  ".join(problems[:10]) + (f"\n  ... {len(problems)} problems" if len(problems) > 10 else ""))
    out = folder + "raw_responses.jsonl"
    if os.path.exists(out):
        sys.exit(f"{out} exists - a frozen set is run once; earlier responses are never overwritten")
    dirty = subprocess.run(["git", "status", "--porcelain", "finvest", "app"], capture_output=True, text=True).stdout
    if dirty.strip():
        sys.exit("uncommitted changes in finvest/ or app/ - the run must use a committed code version")
    import torch
    from finvest import config
    from finvest.investigation.investigator import Investigator
    from finvest.nlp.intent import load_intent_classifier
    from finvest.retrieval.retrievers import Retriever
    from finvest.storage.knowledge_base import KnowledgeBase
    investigator = Investigator(Retriever(KnowledgeBase(), load_intent_classifier()))
    meta = {"commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "questions_sha256": digest, "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "generator": config.GENERATOR_MODEL,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(out, "w") as f:
        for q in questions:       # only the question text reaches the system, as in the app
            record = {"id": q["id"], "question": q["question"]}
            started = time.perf_counter()
            try:
                r = investigator.investigate(q["question"], strategy="adaptive")
                v = r.get("verification") or {}
                record.update({"final_answer": r.get("final_answer"), "raw_answer": r.get("answer"),
                               "decision": v.get("decision"), "strategy": r.get("strategy"), "intent": r.get("intent"),
                               "evidence": [e.get("file_name") for e in r.get("evidence", [])][:8],
                               "claims": [{"claim": c.get("claim"), "label": c.get("label"), "reason": c.get("reason"),
                                           "citations": c.get("citations")} for c in v.get("claims", [])],
                               "full_result": r, "error": None})   # logging only: the system's output is not changed
            except Exception as error:
                record.update({"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
            record["latency_s"] = round(time.perf_counter() - started, 2)
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()
            print(q["id"], record.get("decision"), record["latency_s"], flush=True)
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump(meta, open(folder + "run_metadata.json", "w"), indent=2)


def score_folder(folder):
    _, questions, corrections, _ = check(folder)
    scored, summary_path = folder + "scored.csv", folder + "summary.json"
    if os.path.exists(scored) or os.path.exists(summary_path):
        sys.exit("score outputs exist - never overwritten")
    rows, summary = score(questions, folder + "raw_responses.jsonl", corrections)
    with open(scored, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(summary_path, "w"), indent=1)
    print(json.dumps(summary, indent=1))


def score_verified(folder):
    """After the person has verified the references (check passes): score the EXISTING responses again with any
    reference corrections applied. The system is not run again; the first score files are kept unchanged."""
    _, questions, corrections, problems = check(folder)
    if problems:
        sys.exit("references not verified yet:\n  " + "\n  ".join(problems[:10]))
    scored, summary_path = folder + "scored_verified.csv", folder + "summary_verified.json"
    if os.path.exists(scored) or os.path.exists(summary_path):
        sys.exit("verified score outputs exist - never overwritten")
    rows, summary = score(questions, folder + "raw_responses.jsonl", corrections)
    summary["reference_corrections"] = sorted(k for k in corrections if not k.startswith("_"))
    with open(scored, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(summary_path, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["selftest", "check", "run", "score", "score-verified"])
    parser.add_argument("--dir", default="reports/fresh_holdout")
    args = parser.parse_args()
    folder = args.dir.rstrip("/") + "/"
    if args.command == "selftest":
        sys.exit(0 if selftest() else 1)
    if args.command == "check":
        digest, questions, _, problems = check(folder)
        print(f"{len(questions)} questions, sha256 {digest}")
        print("READY to run" if not problems else f"NOT READY ({len(problems)} problems):\n  " + "\n  ".join(problems[:10]))
        sys.exit(1 if problems else 0)
    {"run": run, "score": score_folder, "score-verified": score_verified}[args.command](folder)
