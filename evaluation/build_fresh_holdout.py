"""
Build a candidate fresh evaluation set for requirement V4. No system run is made here.

Every answerable question asks about a (company, metric, fiscal year) fact that no earlier question bank uses (dev,
test, paraphrases, stress, UQ, holdout, app examples, unit tests: reports/evaluation_independence/used_fact_keys.json),
and every question's wording is checked against all banks, the intent classifier's data included: no exact,
normalised or near-duplicate match (same definitions as evaluation.audit_independence). Ground truth comes from the
raw SEC XBRL facts (data/raw/json) and an item is kept only if the same full-year figure also appears in the company's
own earnings release for that year (data/raw/html), an independent second source. Unanswerable items name companies
that appear in no question bank and have no file in the corpus, or years before the corpus.

The set is frozen (SHA-256 in FROZEN.txt) before any run. It stays a CANDIDATE until the student has checked every
reference in verification_sheet.csv; python -m evaluation.frozen_set refuses to run it before that.

    python -m evaluation.audit_independence      # first: used facts and texts
    python -m evaluation.build_fresh_holdout     # refuses to overwrite an existing frozen set
"""
import csv
import datetime
import difflib
import glob
import hashlib
import html
import json
import os
import random
import re
import subprocess
import sys
from datetime import date

from evaluation.audit_independence import NEAR, fact_keys, load_banks, norm, signature

OUT = "reports/fresh_holdout/"
SEED = 20261215
SHORT = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel", "QCOM": "Qualcomm",
         "WMT": "Walmart", "TGT": "Target"}
WORD = {"revenue": "total revenue", "net_income": "net income", "operating_income": "operating income",
        "research_and_development": "research and development expense", "diluted_eps": "diluted earnings per share"}
SINGLE = ["Per its annual SEC filing, how much {m} did {c} report for {p}?",
          "What {m} figure did {c} disclose for {p}?",
          "In {p}, what was the {m} reported by {c}?"]
CHANGE = ["Between {p1} and {p2}, by what percentage did {c}'s {m} change?",
          "Express the change in {c}'s {m} from {p1} to {p2} as a percentage."]
COMPARE = "Looking at each company's own fiscal {y}, which reported more {m}: {c1} or {c2}?"
SPLIT = {"NVDA", "WMT"}       # NVIDIA 4:1 (2021) and 10:1 (2024), Walmart 3:1 (2024): per-share values differ by filing
OUTSIDE = ["Texas Instruments", "Micron Technology", "Home Depot", "Salesforce", "PepsiCo", "Caterpillar",
           "Honeywell", "Starbucks", "Applied Materials", "Analog Devices"]


def label_year(ticker, period_end):
    """Fiscal-year name the company itself uses: Target names a year by the year in which it starts."""
    return int(period_end[:4]) - (1 if ticker == "TGT" else 0)


def period(ticker, y, period_end):
    if ticker == "TGT":
        d = date.fromisoformat(period_end)
        return "fiscal %d (the year ended %s %d, %d)" % (y, d.strftime("%B"), d.day, d.year)
    return "fiscal %d" % y


def fmt(value, unit):
    sign = "-" if value < 0 else ""
    v = abs(value)
    if unit.startswith("USD/"):
        return "%s$%.2f per diluted share" % (sign, v)
    return ("%s$%.2f billion" % (sign, v / 1e9)) if v >= 1e9 else ("%s$%.0f million" % (sign, v / 1e6))


def releases(ticker, period_end):
    end = date.fromisoformat(period_end)
    docs = []
    for path in sorted(glob.glob(f"data/raw/html/{ticker}_*_earnings_release.htm")):
        published = date.fromisoformat(os.path.basename(path).split("_")[1])
        if 0 <= (published - end).days <= 100:
            text = html.unescape(re.sub(r"<[^>]+>", " ", open(path, errors="ignore").read()))
            docs.append((os.path.basename(path), re.sub(r"\s+", " ", text)))
    return docs


def second_source(ticker, fact):
    """The XBRL value as printed in the company's own earnings release (millions, or the per-share value)."""
    v = abs(fact["value"])
    if fact["unit"].startswith("USD/"):
        forms = ["%.2f" % v]
    else:
        forms = sorted({"{:,}".format(int(v / 1e6)), "{:,}".format(round(v / 1e6))})
    for name, text in releases(ticker, fact["period_end"]):
        for form in forms:
            m = re.search(r"(?<![\d,.])" + re.escape(form) + r"(?![\d,]|\.\d)", text)
            if m:
                return name, form, text[max(0, m.start() - 90): m.end() + 40]
    return None, None, None


def main():
    if os.path.exists(OUT + "questions_frozen.json"):
        sys.exit("reports/fresh_holdout/questions_frozen.json exists - a frozen set is never rebuilt")
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    used = {(t, m, y) for t, m, y, _ in json.load(open("reports/evaluation_independence/used_fact_keys.json"))}
    banks = load_banks()
    flat = [(b, i, t, norm(t)) for b in banks for i, t in banks[b]]
    corpus_text = " ".join(t for _, _, t, _ in flat).lower()
    exclusions = []

    def wording_clash(question):
        n = norm(question)
        for b, i, t, m in flat:
            if n == m:
                return f"{b}:{i} (same normalised text)"
            sm = difflib.SequenceMatcher(None, n, m, autojunk=False)
            if sm.real_quick_ratio() >= NEAR and sm.quick_ratio() >= NEAR and sm.ratio() >= NEAR \
                    and signature(question) == signature(t):
                return f"{b}:{i} (near-duplicate {sm.ratio():.3f})"
        return None

    facts = {}
    for path in sorted(glob.glob("data/raw/json/*_FY*_facts.json")):
        d = json.load(open(path))
        file_fy = int(re.search(r"FY(\d{4})", path).group(1))
        for metric, f in d["metrics"].items():
            y = label_year(d["ticker"], f["period_end"])
            key = (d["ticker"], metric, y)
            if metric == "diluted_eps" and d["ticker"] in SPLIT:
                exclusions.append({"candidate": "/".join(map(str, key)), "reason": "per-share value ambiguous: stock "
                                   "split during or after the year (as reported vs split-adjusted)"})
                continue
            if key in used or (d["ticker"], metric, file_fy) in used:
                exclusions.append({"candidate": "/".join(map(str, key)), "reason": "fact used by an earlier question"})
                continue
            src, form, context = second_source(d["ticker"], f)
            if not src:
                exclusions.append({"candidate": "/".join(map(str, key)), "reason": "figure not found in an earnings "
                                   "release published within 100 days after the year end"})
                continue
            facts[key] = {**f, "xbrl_file": os.path.basename(path), "release": src, "release_form": form,
                          "release_context": context}

    questions = []

    def add(kind, question, reference, rule, evidence, **extra):
        clash = wording_clash(question)
        if clash:
            exclusions.append({"candidate": question, "reason": "wording matches " + clash})
            return False
        overlap = fact_keys(question) & used
        if overlap:
            exclusions.append({"candidate": question, "reason": "question text names a used fact %s" % sorted(overlap)})
            return False
        questions.append({"id": "F%02d" % (len(questions) + 1), "kind": kind, "question": question,
                          "reference": reference, "scoring": rule, **extra, "evidence": evidence})
        return True

    def evidence(key):
        f = facts[key]
        return [{"source": "XBRL", "file": f["xbrl_file"], "tag": f["xbrl_tag"], "period_end": f["period_end"],
                 "value": f["value"], "unit": f["unit"]},
                {"source": "earnings release", "file": f["release"], "printed_as": f["release_form"],
                 "context": f["release_context"]}]

    keys = sorted(facts)
    # A. single facts (up to 24)
    for key in rng.sample(keys, min(24, len(keys))):
        t, metric, y = key
        f = facts[key]
        add("single_fact", rng.choice(SINGLE).format(m=WORD[metric], c=SHORT[t], p=period(t, y, f["period_end"])),
            "%s %s %s: %s (XBRL %s, period end %s)" % (SHORT[t], metric, period(t, y, f["period_end"]),
                                                      fmt(f["value"], f["unit"]), f["xbrl_tag"], f["period_end"]),
            "number", evidence(key), value=f["value"], unit=f["unit"])
    # B. change between two unused years of the same company and metric (up to 6)
    pairs = [(a, b) for a in keys for b in keys if a[:2] == b[:2] and a[2] < b[2] and a[1] != "diluted_eps"]
    for a, b in rng.sample(pairs, len(pairs))[:12]:
        if sum(q["kind"] == "change" for q in questions) >= 6:
            break
        fa, fb = facts[a], facts[b]
        change = (fb["value"] - fa["value"]) / abs(fa["value"]) * 100
        add("change", rng.choice(CHANGE).format(c=SHORT[a[0]], m=WORD[a[1]], p1=period(a[0], a[2], fa["period_end"]),
                                                 p2=period(b[0], b[2], fb["period_end"])),
            "%s -> %s (%+.1f%%)" % (fmt(fa["value"], fa["unit"]), fmt(fb["value"], fb["unit"]), change),
            "both_numbers", evidence(a) + evidence(b), values=[fa["value"], fb["value"]], change=round(change, 1))
    # C. two companies, same metric and fiscal-year name (Target excluded: its year naming differs) (up to 6)
    pairs = [(a, b) for a in keys for b in keys if a[1] == b[1] and a[2] == b[2] and a[0] < b[0]
             and "TGT" not in (a[0], b[0]) and a[1] != "diluted_eps"]
    for a, b in rng.sample(pairs, len(pairs))[:12]:
        if sum(q["kind"] == "comparison" for q in questions) >= 6:
            break
        fa, fb = facts[a], facts[b]
        winner = a[0] if fa["value"] > fb["value"] else b[0]
        add("comparison", COMPARE.format(y=a[2], m=WORD[a[1]], c1=SHORT[a[0]], c2=SHORT[b[0]]),
            "%s (%s %s, %s %s)" % (SHORT[winner], SHORT[a[0]], fmt(fa["value"], fa["unit"]), SHORT[b[0]],
                                   fmt(fb["value"], fb["unit"])),
            "winner", evidence(a) + evidence(b), winner=SHORT[winner], values=[fa["value"], fb["value"]])
    # D. unanswerable: companies in no bank and no corpus file (5), years before the corpus (2)
    outside = [c for c in OUTSIDE if c.lower() not in corpus_text and c.split()[0].lower() not in corpus_text]
    for company in rng.sample(outside, min(5, len(outside))):
        metric = rng.choice(["revenue", "net_income", "operating_income"])
        add("unanswerable", rng.choice(SINGLE).format(m=WORD[metric], c=company, p="fiscal %d" % rng.choice([2022, 2023])),
            "Not in the corpus (no filing of %s) - the system should decline." % company, "abstain",
            [{"source": "corpus check", "files_for_company": 0, "mentioned_in_question_banks": False}])
    for t in rng.sample(sorted(SHORT), 2):
        metric = rng.choice(["revenue", "net_income"])
        y = 2015
        add("unanswerable", rng.choice(SINGLE).format(m=WORD[metric], c=SHORT[t], p="fiscal %d" % y),
            "Fiscal %d is before the corpus (fiscal 2021-2024) - the system should decline." % y, "abstain",
            [{"source": "corpus check", "company_files_mentioning_the_year": sum(
                str(y) in open(p, errors="ignore").read() for p in glob.glob(f"data/raw/*/{t}_*"))}])

    json.dump(questions, open(OUT + "questions_frozen.json", "w"), indent=1)
    digest = hashlib.sha256(open(OUT + "questions_frozen.json", "rb").read()).hexdigest()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(OUT + "FROZEN.txt", "w") as f:
        f.write(f"questions_frozen.json SHA-256: {digest}\n"
                f"Frozen: {datetime.datetime.utcnow().isoformat(timespec='seconds')}Z, at commit {commit}, "
                "before any system run on these questions.\n"
                "Status: CANDIDATE - every reference must be checked by the student in verification_sheet.csv "
                "before the single blind run (python -m evaluation.frozen_set run --dir reports/fresh_holdout).\n"
                "Reference corrections found before the run go to reference_corrections.json; the questions and "
                "scoring rules are never changed.\n")
    with open(OUT + "reference_evidence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "question", "reference", "evidence"])
        for q in questions:
            w.writerow([q["id"], q["kind"], q["question"], q["reference"], json.dumps(q["evidence"])])
    with open(OUT + "verification_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference", "where_to_check", "verdict", "corrected_reference", "checked_by", "date"])
        for q in questions:
            where = "; ".join(e.get("file", e.get("source", "")) for e in q["evidence"])
            w.writerow([q["id"], q["question"], q["reference"], where, "", "", "", ""])
    with open(OUT + "exclusions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["candidate", "reason"])
        w.writeheader()
        w.writerows(exclusions)
    counts = {k: sum(q["kind"] == k for q in questions) for k in ("single_fact", "change", "comparison", "unanswerable")}
    print(len(questions), counts, digest, "unused verified facts:", len(facts), "exclusions:", len(exclusions))


if __name__ == "__main__":
    main()
