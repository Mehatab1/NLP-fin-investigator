"""
Evaluation-independence audit (requirement V4).

Read-only for every existing file: it reads all question banks and stored per-query results and writes ONLY to
reports/evaluation_independence/. No model is loaded (CPU, about a minute).

    python -m evaluation.audit_independence

For every evaluation item (dev 30, test 70, paraphrase sets 2 x 70, stress 18, UQ 30, holdout 57) it records
  1. text overlap with every other bank: exact, normalised (case, punctuation, possessives, FY/fiscal spellings)
     and near-duplicate (difflib ratio >= 0.85 on the normalised text). Banks: the intent classifier's training and
     validation data, all evaluation sets, the app's example questions and question strings in tests/;
  2. fact overlap: the same (company, metric, fiscal year) as an item of another bank (rule-based extraction;
     Target names its fiscal year by the year in which it starts, so both readings count as used);
  3. process contamination: whether the item, or its whole set, guided code changes before a given run
     (RUNS and targeted_items() below, each with the document or file that shows it).
Stored per-query results are then split into clean and affected subsets WITHOUT re-running the system.
Outputs: overlap_pairs.csv, item_status.csv, results_split.csv, used_fact_keys.json, summary.json.
"""
import ast
import csv
import datetime
import difflib
import glob
import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

OUT = Path("reports/evaluation_independence")
NEAR = 0.85
EVAL_SETS = ["dev30", "test70", "paraphrase1", "paraphrase2", "stress18", "uq30", "holdout57"]
# banks a set must not overlap with: everything the system was trained, tuned or debugged on before the set's first run.
# Unit-test questions are not in this list: they were written after the sets' first runs, so a test that copies an
# evaluation question is evidence that the question guided a code change (counted as "targeted", see main()).
_BEFORE_TEST = ["intent_train", "intent_validation", "dev30", "app_examples"]
LEAK_BANKS = {"test70": _BEFORE_TEST,
              "uq30": _BEFORE_TEST + ["test70", "paraphrase1", "paraphrase2", "stress18"],
              "holdout57": _BEFORE_TEST + ["test70", "paraphrase1", "paraphrase2", "stress18", "uq30"]}
COMPANIES = {"AAPL": r"\bapple\b", "MSFT": r"\bmicrosoft\b", "NVDA": r"\bnvidia\b",
             "AMD": r"\bamd\b|advanced micro devices", "INTC": r"\bintel\b", "QCOM": r"\bqualcomm\b",
             "WMT": r"\bwal-?mart\b", "TGT": r"\bTarget\b"}          # "Target" only capitalised
METRICS = {"revenue": r"revenue|net sales|top line|total sales|\bsales\b",
           "net_income": r"net income|net earnings|bottom line|net loss|\bprofits?\b|\bearn(?:ed)?\b",
           "operating_income": r"operating income|income from operations|operating (?:profit|loss)|from operations",
           "research_and_development": r"\br ?& ?d\b|research and development",
           "diluted_eps": r"\beps\b|earnings per share|per diluted share"}
LOCAL = ".git/cleanup_backups/p_out/"     # run outputs of 14-15 Dec kept outside git; skipped when absent
QUESTION_FILES = {"intent_train": "data/intent/train.json", "intent_validation": "data/intent/validation.json",
                  "dev30": "evaluation/dev_queries.json", "test70": "evaluation/queries.json",
                  "paraphrase1": "evaluation/paraphrase_queries.json",
                  "paraphrase2": "evaluation/paraphrase_queries_heldout.json",
                  "stress18": "evaluation/stress_test_questions.json",
                  "uq30": "reports/unseen_question_evaluation/questions_frozen.json",
                  "holdout57": "reports/holdout_evaluation/questions_frozen.json",
                  "app_examples": "app/streamlit_app.py"}


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def norm(text):
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"'s\b", "", t)
    t = re.sub(r"\bfy\s*'?(\d{4})\b", r"fiscal \1", t)
    t = re.sub(r"\bfy\s*'?(\d{2})\b", r"fiscal 20\1", t)
    t = re.sub(r"\bfiscal year\b", "fiscal", t)
    t = re.sub(r"[^a-z0-9&$% ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def years(text):
    found = set()
    for m in re.finditer(r"\b(?:fy|fiscal(?: year)?)\s*'?(\d{4}|\d{2})\b|\b(20[12]\d)\b", text or "", re.I):
        y = m.group(1) or m.group(2)
        found.add(int(y) if len(y) == 4 else 2000 + int(y))
    return found


def fact_keys(text):
    """(ticker, metric, year) triples a question asks about; dataset-wide questions count for every company."""
    text = text or ""
    tickers = {t for t, p in COMPANIES.items() if re.search(p, text, 0 if t == "TGT" else re.I)}
    if not tickers and re.search(r"\bamong\b|which compan|eight companies|all companies|\bhighest\b|\blowest\b", text, re.I):
        tickers = set(COMPANIES)
    keys = set()
    for t in tickers:
        for m, p in METRICS.items():
            if re.search(p, text, re.I):
                for y in years(text):
                    keys.add((t, m, y))
                    if t == "TGT":
                        keys.add((t, m, y + 1))
    return keys


def app_examples():
    for node in ast.walk(ast.parse(open(QUESTION_FILES["app_examples"]).read())):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "EXAMPLE_QUESTIONS" for t in node.targets):
            return ast.literal_eval(node.value)
    return []


def test_strings():
    found = []
    for path in sorted(glob.glob("tests/**/*.py", recursive=True)):
        for node in ast.walk(ast.parse(open(path).read())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 15 \
                    and node.value.strip().endswith("?"):
                found.append((f"{path}:{node.lineno}", node.value.strip()))
    return found


def load_banks():
    def items(path, field="question"):
        data = json.load(open(path))
        if isinstance(data, dict):
            return [(k, v) for k, v in data.items()]
        return [(x["id"], x[field]) for x in data]
    banks = {
        "intent_train": [(f"train:{k}", x["query"]) for k, x in enumerate(json.load(open(QUESTION_FILES["intent_train"])))],
        "intent_validation": [(f"val:{k}", x["query"])
                              for k, x in enumerate(json.load(open(QUESTION_FILES["intent_validation"])))],
        "app_examples": [(f"app:{k}", q) for k, q in enumerate(app_examples())],
        "unit_tests": test_strings()}
    for name in EVAL_SETS:
        banks[name] = items(QUESTION_FILES[name])
    return banks


def signature(text):
    """Names (capitalised words after the first word), numbers and the metric asked for: two near-identical questions
    about different companies, years or metrics share a template, not the question."""
    words = re.findall(r"[A-Za-z][\w&.'-]*|\d[\d.,]*", text or "")
    names = {w.rstrip("?.,'s").lower() for w in words[1:] if w[0].isupper() or w[0].isdigit()}
    metrics = {m for m, p in METRICS.items() if re.search(p, text or "", re.I)}
    return names | {"metric:" + m for m in metrics}


def text_overlaps(banks):
    flat = [(b, i, t, norm(t)) for b in banks for i, t in banks[b]]
    rows = []
    for eb in EVAL_SETS:
        for i, t in banks[eb]:
            n = norm(t)
            for ob, j, u, m in flat:
                if ob == eb:
                    continue
                if t.strip().lower() == u.strip().lower():
                    level, sim = "exact", 1.0
                elif n == m:
                    level, sim = "normalised", 1.0
                else:
                    sm = difflib.SequenceMatcher(None, n, m, autojunk=False)
                    if sm.real_quick_ratio() < NEAR or sm.quick_ratio() < NEAR:
                        continue
                    sim = sm.ratio()
                    if sim < NEAR:
                        continue
                    # same wording AND same names, years and metric = the same question; otherwise only the template is shared
                    level = "near_duplicate" if signature(t) == signature(u) else "template_similar"
                by_design = i == j and {eb, ob} <= {"test70", "paraphrase1", "paraphrase2"}
                rows.append({"set": eb, "id": i, "question": t, "other_bank": ob, "other_id": j, "other_text": u,
                             "level": level, "similarity": round(sim, 3), "by_design": by_design})
    return rows


def generating_template(text):
    """Template of scripts/make_intent_data.py that produces the text, if any (explains how a leak arose)."""
    src = open("scripts/make_intent_data.py").read()
    if text in src:
        return "literal string in scripts/make_intent_data.py"
    matches = []
    for tpl in re.findall(r'"([^"\n]*\{[a-z_]+\}[^"\n]*)"', src):
        parts = re.split(r"\{[a-z_]+\}", tpl)
        if len("".join(parts).strip()) >= 8 and re.fullmatch("[^?]+?".join(re.escape(p) for p in parts), text):
            matches.append(tpl)
    if matches:     # the most specific template (longest fixed wording)
        return "template '%s'" % max(matches, key=lambda t: len(re.sub(r"\{[a-z_]+\}", "", t)))
    return "not found"


def targeted_items():
    """Items whose results were used to choose or check a code change, with the evidence."""
    out = defaultdict(list)
    for path in sorted(glob.glob("reports/system_repairs/stage*_comparison.json")):
        for qid in json.load(open(path)).get("70_fixed", []):
            out[("test70", qid)].append(f"listed as fixed in {os.path.basename(path)}")
    out[("test70", "T08")].append("REPORT 12: post-audit fixes motivated partly by T08 (Intel net loss)")
    before13 = pd.read_csv("evaluation/results/answers_per_query.csv")
    for _, r in before13[before13.system == "full_system"].iterrows():
        if not bool(r.answer_correct):
            out[("test70", r.id)].append("wrong or declined before the stage 3-8 repairs; REPORT 13: every wrong or "
                                         "missing answer traced to a root cause")
    uq = pd.read_csv("reports/unseen_question_evaluation/question_evaluation_results.csv")
    for _, r in uq.iterrows():
        if r.result != "Pass":     # "Partial Pass" or "Fail"
            out[("uq30", r.id)].append(f"{r.result} in the first run; traced in REPORT 13 repairs")
    out[("uq30", "UQ09")].append("REPORT 14: fix for UQ09 (superlative check)")
    hold = pd.read_csv("reports/holdout_evaluation/holdout_scored_corrected.csv")
    for _, r in hold.iterrows():
        if r.outcome != "correct":
            out[("holdout57", r.id)].append(f"{r.outcome} at a370205; REPORT 14: wrong answers still shown were traced")
    out[("holdout57", "H44")].append("REPORT 14 / commit 6e13c05: H44 fix (risk topic 'labor shortages')")
    patterns = {"test70": r"\b[TRESMCU]\d{2}\b", "uq30": r"\bUQ\d{2}\b", "holdout57": r"\bH\d{2}\b"}
    for path in sorted(glob.glob("finvest/**/*.py", recursive=True) + glob.glob("app/**/*.py", recursive=True)
                       + glob.glob("scripts/**/*.py", recursive=True) + glob.glob("tests/**/*.py", recursive=True)):
        for no, line in enumerate(open(path, errors="ignore"), 1):
            for name, pat in patterns.items():
                for qid in re.findall(pat, line):
                    out[(name, qid)].append(f"named in code {path}:{no}")
    return {k: sorted(set(v)) for k, v in out.items()}


# --- stored runs -------------------------------------------------------------------------------------------------
def local_commit(folder):
    path = os.path.join(LOCAL, folder, "git_head.txt")
    return open(path).read().split()[0][:7] if os.path.exists(path) else ""


TEST_RUNS = [
    ("v1_initial", "evaluation/results/v1_initial/answers_per_query.csv", "933f23e", "2026-12-11", "first_contact",
     "first run on the test set (old system: 1.5B generator, MiniLM)"),
    ("minilm_run", "evaluation/results/minilm_run/answers_per_query.csv", "22ab3cc", "2026-12-11", "repeated_exposure",
     "second run; configuration chosen on the dev set (REPORT 8.1)"),
    ("final_8_3", "evaluation/results/pre_audit/answers_per_query.csv", "22ab3cc", "2026-12-11", "repeated_exposure",
     "third run, reported in REPORT 8.3"),
    ("post_audit_v1", "evaluation/results/post_audit_v1/answers_per_query.csv", "bd32d3c", "2026-12-12", "development",
     "after fixes motivated partly by test-set observations (REPORT 12)"),
    ("post_audit_final", "evaluation/results/answers_per_query.csv", "4849d4c", "2026-12-12", "development",
     "REPORT 12.2; 'before' column of REPORT 13"),
] + [(f"repair_{t}", f"reports/system_repairs/{t}_answers_70.csv", "", "2026-12-13", "development",
      "repair stage; the set is a regression set (REPORT 13)")
     for t in ["aliasfix", "stage3a", "stage3b", "stage3b_v1", "stage3b_v2", "stage3c", "stage4", "stage6", "stage6b"]] \
  + [(f"local_{t}", f"{LOCAL}{t}/{t}_answers_70.csv", local_commit(t), "2026-12-14/15", "development",
      "reliability fixes (REPORT 14); local run output") for t in
     ["base", "b2", "b3", "b4", "b5", "uq09", "h44", "phase2", "phase34", "final"]]
H = "reports/holdout_evaluation/"
HOLDOUT_RUNS = [
    ("blind_before_repairs", H + "holdout_scored_baseline.csv", "4f7dd32", "2026-12-13", "first_contact",
     "blind run, code before the stage 3-8 repairs; references as frozen"),
    ("blind_before_repairs_corrected", H + "holdout_scored_baseline_corrected.csv", "4f7dd32", "2026-12-13",
     "first_contact", "same responses; 4 Target references corrected after the run (reference_corrections.json)"),
    ("blind_after_repairs", H + "holdout_scored.csv", "a370205", "2026-12-13", "first_contact",
     "blind run on the frozen repaired code; references as frozen"),
    ("blind_after_repairs_corrected", H + "holdout_scored_corrected.csv", "a370205", "2026-12-13", "first_contact",
     "same responses; 4 Target references corrected after the run"),
    ("local_base", f"{LOCAL}base/holdout_scored_corrected.csv", local_commit("base") or "6df2bd8", "2026-12-14",
     "repeat_after_exposure", "re-run after commits made once the holdout answers had been seen (REPORT 14 baseline)"),
] + [(f"local_{t}", f"{LOCAL}{t}/holdout_scored_corrected.csv", local_commit(t), "2026-12-14/15", "development",
      "holdout-guided reliability fixes (REPORT 14); local run output")
     for t in ["b3", "b4", "b5", "uq09", "h44", "phase2", "phase34", "final"]]
UQ_RUNS = [("first_run", "reports/unseen_question_evaluation/question_evaluation_results.csv", "de8ee1f", "2026-12-13",
            "first_contact", "questions frozen 01:52 UTC before execution; manual rubric scores")]


def test_metrics(frame):
    from evaluation.run_evaluation import summarise      # the report's own metric definitions
    s = next(iter(summarise(frame.assign(system="x")).values()))
    return {"n": len(frame), "n_answerable": int((frame.category != "unanswerable").sum()),
            "accuracy_answerable": s["answer_accuracy_answerable"], "answered_rate": s["answered_rate_answerable"],
            "wrong_shown_rate": s["wrong_answer_rate_answerable"],
            "abstention_unanswerable": s["abstention_accuracy_unanswerable"]}


def holdout_metrics(frame):
    c = Counter(frame.outcome)
    return {"n": len(frame), "correct": c["correct"], "wrong_shown": c["wrong_shown"], "abstained": c["abstained"]}


def uq_metrics(frame):
    c = Counter(frame.result)
    return {"n": len(frame), "pass": c["Pass"], "partial": c["Partial Pass"], "fail": c["Fail"]}


def stored_check(kind, path, frame, metrics):
    """Does the 'all' subset reproduce the stored summary of the same run?"""
    if kind == "test":
        found = []
        for name in ("answer_summary.json", "answer_summary_rescored.json"):
            summary = os.path.join(os.path.dirname(path), name)
            if "answers_per_query" in path and os.path.exists(summary):
                stored = json.load(open(summary)).get("full_system", {}).get("answer_accuracy_answerable")
                found.append(f"{name}: {stored}")
                if stored == metrics["accuracy_answerable"]:
                    return f"yes ({name})"
        if found:
            return "no (" + "; ".join(found) + ")"
    if kind == "holdout":
        summary = path.replace("_scored", "_summary").replace(".csv", ".json")
        if os.path.exists(summary):
            s = json.load(open(summary))
            same = all(s[k] == metrics[k] for k in ("n", "correct", "wrong_shown", "abstained"))
            return "yes" if same else f"no (stored {s['correct']}/{s['wrong_shown']}/{s['abstained']})"
    if kind == "uq":
        summary = os.path.join(os.path.dirname(path), "summary_metrics.json")
        if os.path.exists(summary):
            s = json.load(open(summary))
            same = (s.get("pass"), s.get("partial"), s.get("fail")) == (metrics["pass"], metrics["partial"], metrics["fail"])
            return "yes" if same else f"no (stored {s.get('pass')}/{s.get('partial')}/{s.get('fail')})"
    return "no stored summary"


def resolve(path):
    """Local run outputs of 14-15 Dec live outside git; the two that back reported numbers (REPORT 14 baseline and the
    README's current figures) are copied to reports/evaluation_independence/source_runs/ and read from there."""
    if os.path.exists(path) or not path.startswith(LOCAL):
        return path
    folder, name = path[len(LOCAL):].split("/", 1)
    copy = OUT / "source_runs" / f"{folder}_{name}"
    return str(copy) if copy.exists() else path


def split_results(items, targeted):
    rows, skipped = [], []
    by_set = defaultdict(dict)
    for r in items:
        by_set[r["set"]][r["id"]] = r
    plans = [("test", "test70", TEST_RUNS, test_metrics), ("holdout", "holdout57", HOLDOUT_RUNS, holdout_metrics),
             ("uq", "uq30", UQ_RUNS, uq_metrics)]
    for kind, name, runs, fn in plans:
        info = by_set[name]
        subsets = {"all": set(info),
                   "text_leak": {i for i, r in info.items() if r["text_leak"]},
                   "fact_overlap": {i for i, r in info.items() if r["fact_overlap"]},
                   "clean_text_and_fact": {i for i, r in info.items() if not r["text_leak"] and not r["fact_overlap"]},
                   "targeted": {i for (s, i) in targeted if s == name and i in info},
                   "not_targeted": {i for i in info if (name, i) not in targeted}}
        for run, path, commit, date, status, note in runs:
            path = resolve(path)
            if not os.path.exists(path):
                skipped.append(path)
                continue
            frame = pd.read_csv(path)
            if kind == "test":
                systems = list(frame.system.unique())
                frame = frame[frame.system == ("full_system" if "full_system" in systems else systems[0])]
            for subset, ids in subsets.items():
                if status == "first_contact" and subset in ("targeted", "not_targeted"):
                    continue    # "targeted" is defined from first-contact outcomes, so splitting those runs is circular
                part = frame[frame.id.isin(ids)]
                if part.empty:
                    continue
                m = fn(part)
                rows.append({"set": name, "run": run, "file": path, "commit": commit, "date": date,
                             "process_status": status, "note": note, "subset": subset, **m,
                             "matches_stored_summary": stored_check(kind, path, frame, m) if subset == "all" else ""})
    return rows, skipped


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    banks = load_banks()
    pairs = text_overlaps(banks)
    by_item = defaultdict(list)
    for p in pairs:
        if not p["by_design"]:
            by_item[(p["set"], p["id"])].append(p)
    keys = {(b, i): fact_keys(t) for b in banks for i, t in banks[b]}
    index = defaultdict(set)
    for (b, i), ks in keys.items():
        if not b.startswith("intent"):
            for k in ks:
                index[k].add((b, i))
    targeted = targeted_items()
    for p in pairs:
        if p["other_bank"] == "unit_tests" and p["level"] != "template_similar" and p["set"] in LEAK_BANKS:
            targeted.setdefault((p["set"], p["id"]), []).append(f"question copied into the unit test {p['other_id']}")
    novelty = {}
    if os.path.exists("reports/unseen_question_evaluation/novelty_check.csv"):
        novelty = dict(pd.read_csv("reports/unseen_question_evaluation/novelty_check.csv")[["id", "auto_status"]].values)
    status = {"dev30": "development set by design (debugging and configuration)",
              "paraphrase1": "paraphrase of a test query; used for the REPORT 12.6 robustness work",
              "paraphrase2": "paraphrase of a test query; used for the REPORT 12.6 robustness work",
              "stress18": "development: exposed the defects fixed in REPORT 12",
              "test70": "first contact only in the v1 run (11 Dec); development/regression set from 12 Dec",
              "uq30": "first contact 13 Dec 01:52 UTC; regression set from the stage 3 repairs (13 Dec)",
              "holdout57": "first contact 13 Dec 14:22 UTC (two blind runs); development set from 14 Dec (REPORT 14)"}
    items = []
    for s in EVAL_SETS:
        leak = set(LEAK_BANKS.get(s, []))
        for i, t in banks[s]:
            mine = [p for p in by_item[(s, i)] if p["level"] != "template_similar"]
            fact_with = sorted({f"{b}:{j}" for k in keys[(s, i)] for (b, j) in index[k]
                                if b != s and (not leak or b in leak)
                                and not (j == i and {s, b} <= {"test70", "paraphrase1", "paraphrase2"})})
            items.append({"set": s, "id": i, "question": t,
                          "text_overlap": "; ".join(sorted({f"{p['other_bank']}:{p['other_id']} ({p['level']} "
                                                            f"{p['similarity']})" for p in mine})),
                          "text_leak": any(p["other_bank"] in leak for p in mine),
                          "fact_keys": "; ".join("/".join(map(str, k)) for k in sorted(keys[(s, i)])),
                          "fact_overlap_with": "; ".join(fact_with),
                          "fact_overlap": bool(fact_with) and bool(leak),
                          "targeted": " | ".join(targeted.get((s, i), [])),
                          "novelty_check": novelty.get(i, "") if s == "uq30" else "",
                          "status": status[s]})
    results, skipped = split_results(items, targeted)

    def write(name, rows):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    write("overlap_pairs.csv", pairs)
    write("item_status.csv", items)
    write("results_split.csv", results)
    used = defaultdict(set)
    for k, holders in index.items():
        for b, _ in holders:
            used[k].add(b)
    json.dump(sorted([list(k) + [sorted(v)] for k, v in used.items()]), open(OUT / "used_fact_keys.json", "w"), indent=0)

    leaks = [p for p in pairs if not p["by_design"] and p["level"] != "template_similar"
             and p["other_bank"] in LEAK_BANKS.get(p["set"], [])]
    intent_leaks = [{"id": p["id"], "question": p["question"], "training_item": p["other_id"], "level": p["level"],
                     "cause": generating_template(p["other_text"])}
                    for p in leaks if p["set"] == "test70" and p["other_bank"].startswith("intent")]
    summary = {
        "generated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"), "commit": git("rev-parse", "--short", "HEAD"),
        "inputs_sha256": {**{n: sha(p) for n, p in QUESTION_FILES.items()}},
        "bank_sizes": {b: len(v) for b, v in banks.items()},
        "text_overlap_pairs_by_level": {s: dict(Counter(p["level"] for p in pairs if p["set"] == s and not p["by_design"]))
                                        for s in EVAL_SETS},
        "text_leak_items": {s: sorted({p["id"] for p in leaks if p["set"] == s}) for s in LEAK_BANKS},
        "fact_overlap_items": {s: [r["id"] for r in items if r["set"] == s and r["fact_overlap"]] for s in LEAK_BANKS},
        "targeted_items": {s: sorted(i for (x, i) in targeted if x == s) for s in LEAK_BANKS},
        "test_queries_in_intent_data": intent_leaks,
        "first_contact_results": [r for r in results if r["process_status"] == "first_contact"
                                  and r["subset"] in ("all", "clean_text_and_fact", "text_leak")],
        "skipped_missing_files": skipped,
        "conclusion": "No stored result measures the current code on questions that did not guide its development. "
                      "Blind first-contact results exist only for older code versions (test v1 on 11 Dec, UQ30 and "
                      "holdout57 on 13 Dec). A fresh frozen set is needed for an independent estimate of the current code.",
    }
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ("text_overlap_pairs_by_level", "text_leak_items", "fact_overlap_items",
                                              "test_queries_in_intent_data", "skipped_missing_files")}, indent=1))


if __name__ == "__main__":
    main()
