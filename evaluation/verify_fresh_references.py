"""
Evidence-first verification of the fresh-holdout references (reports/fresh_holdout/), 16 Dec 2026.

For every question it opens the cited SEC XBRL facts file and the company's earnings release (8-K Exhibit 99.1) and
checks, against BOTH sources: company, metric, fiscal year and reporting period, value, units and accounting basis.
A reference counts as "supported" only when the release prints the same figure as the XBRL value in a GAAP statement
row of the right metric, under an annual column whose heading names the same period end. It then looks for the same
figure in the following year's annual release (prior-year column) to detect restatements. Unanswerable items are
checked against the corpus file list, the manifest and the system's database.

Writes:
  reports/fresh_holdout/verification_sheet.csv      - adds evidence columns; the author's columns are kept unchanged
  reports/fresh_holdout/automated_verification.json - every check, excerpt and URL per question
It never changes questions_frozen.json, the scoring rules or any result file.
    python -m evaluation.verify_fresh_references
"""
import csv
import datetime
import glob
import html
import json
import os
import re
import sqlite3

D = "reports/fresh_holdout/"
NAMES = {"AAPL": ("Apple", "Apple Inc"), "MSFT": ("Microsoft", "Microsoft Corp"), "NVDA": ("NVIDIA", "NVIDIA Corp"),
         "AMD": ("AMD", "Advanced Micro Devices"), "INTC": ("Intel", "Intel Corp"), "QCOM": ("Qualcomm", "QUALCOMM"),
         "WMT": ("Walmart", "Walmart"), "TGT": ("Target", "Target Corp")}
TAGS = {"revenue": {"Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"},
        "net_income": {"NetIncomeLoss"}, "operating_income": {"OperatingIncomeLoss"},
        "research_and_development": {"ResearchAndDevelopmentExpense",
                                     "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"},
        "diluted_eps": {"EarningsPerShareDiluted"}}
ROW = {"revenue": r"revenue|net sales|total net sales",
       "net_income": r"net income|net earnings|net loss",
       "operating_income": r"operating income|income from operations|operating loss",
       "research_and_development": r"research and development",
       "diluted_eps": r"diluted"}
ANNUAL = re.compile(r"twelve months ended|year ended|years ended|fiscal year ended|full year|fiscal years ended|"
                    r"fifty-[a-z]+ weeks ended|52 weeks ended|53 weeks ended", re.I)
STATEMENT = re.compile(r"statements? of (?:operations|income|earnings)|income statements?", re.I)
NONGAAP = re.compile(r"non-gaap|reconciliation", re.I)
MANIFEST = {os.path.basename(r["file"]): r for r in csv.DictReader(open("data/manifest.csv"))}


def label_year(ticker, period_end):
    return int(period_end[:4]) - (1 if ticker == "TGT" else 0)


def date_forms(iso):
    d = datetime.date.fromisoformat(iso)
    month, short = d.strftime("%B"), d.strftime("%b")
    return [f"{month} {d.day}, {d.year}", f"{month} {d.day}", f"{short}. {d.day}, {d.year}", f"{short} {d.day}, {d.year}",
            d.strftime("%m/%d/%Y"), f"{d.month}/{d.day}/{d.year}", f"{d.month}/{d.day}/{d.year % 100:02d}"]


def release_text(name):
    raw = open("data/raw/html/" + name, errors="ignore").read()
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def printed(value, unit):
    v = abs(value)
    if unit.startswith("USD/"):
        return ["%.2f" % v]
    return sorted({"{:,}".format(int(v / 1e6)), "{:,}".format(round(v / 1e6))})


def find_in_release(text, value, unit, metric, period_end):
    """All places the figure is printed, each assessed; returns the best one."""
    best = None
    for form in printed(value, unit):
        for m in re.finditer(r"(?<![\d,.])" + re.escape(form) + r"(?![\d,]|\.\d)", text):
            before = text[max(0, m.start() - 6000): m.start()]
            heads = list(ANNUAL.finditer(before))
            head = heads[-1] if heads else None
            header_text = before[head.start(): head.start() + 400] if head else ""
            date_ok = any(f in header_text for f in date_forms(period_end))
            label_zone = re.sub(r"[\d$(),.%—-]+", " ", text[max(0, m.start() - 160): m.start()])
            label_zone = re.sub(r"\s+", " ", label_zone).strip()
            label_ok = bool(re.search(ROW[metric], label_zone[-70:], re.I))
            near = text[max(0, m.start() - 260): m.start()]
            continuing = metric == "diluted_eps" and bool(re.search(r"continuing operations", near, re.I))
            if metric == "diluted_eps" and not label_ok:
                # "Diluted earnings (loss) per share: Continuing operations ... Net income $x": total diluted EPS
                label_ok = bool(re.search(r"diluted earnings", near, re.I) and re.search(r"net income\s*$", label_zone, re.I))
            stmts, nongaap = list(STATEMENT.finditer(before)), list(NONGAAP.finditer(before[-2500:]))
            gaap_table = bool(stmts) and (not nongaap or stmts[-1].start() > len(before) - 2500 + nongaap[-1].start())
            millions = unit.startswith("USD/") or bool(re.search(r"in millions|\(millions|millions of", before[-6000:], re.I))
            score = 4 * date_ok + 3 * label_ok + 2 * bool(head) + gaap_table + millions
            cand = {"printed_as": form, "annual_heading": bool(head), "period_end_in_heading": date_ok,
                    "row_label_matches": label_ok, "row_label": label_zone[-70:], "gaap_statement": gaap_table,
                    "statement_title": stmts[-1].group(0) if stmts else "", "units_stated": millions,
                    "heading_excerpt": header_text[:160].strip(), "continuing_ops_split": continuing,
                    "excerpt": text[max(0, m.start() - 140): m.end() + 30].strip(), "score": score}
            if best is None or score > best["score"]:
                best = cand
    return best


def next_year_release(ticker, period_end, current):
    """The following year's annual release (prior-year column) - to detect restatements."""
    end = datetime.date.fromisoformat(period_end)
    for path in sorted(glob.glob(f"data/raw/html/{ticker}_*_earnings_release.htm")):
        name = os.path.basename(path)
        published = datetime.date.fromisoformat(name.split("_")[1])
        if name != current and 330 <= (published - end).days <= 470:
            return name
    return None


def check_fact(ticker, metric, year_in_question, x, rel):
    facts = json.load(open("data/raw/json/" + x["file"]))
    entry = facts["metrics"].get(metric, {})
    out = {"xbrl_document": x["file"], "release_document": rel["file"]}
    cik = re.search(r"CIK(\d+)", facts["source"]).group(1)
    out["xbrl_source_url"] = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{entry.get('xbrl_tag')}.json"
    out["release_source_url"] = MANIFEST.get(rel["file"], {}).get("source_url", "")
    if not out["release_source_url"]:      # file not listed in data/manifest.csv: point to the company's 8-K list on EDGAR
        filed = rel["file"].split("_")[1].replace("-", "")
        out["release_source_url"] = (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=8-K"
                                     f"&dateb={filed}&owner=include&count=10 (8-K list; this file is not in data/manifest.csv)")
    out["xbrl_excerpt"] = (f"{facts['company']} ({facts['ticker']}), {metric}: {json.dumps(entry)}; "
                           f"fiscal_year_end {facts['fiscal_year_end']}")
    checks = {}
    checks["company"] = (facts["ticker"] == ticker and NAMES[ticker][1].lower() in facts["company"].lower(),
                         f"XBRL entity '{facts['company']}', release file {rel['file']}")
    checks["metric"] = (entry.get("xbrl_tag") in TAGS[metric], f"XBRL tag {entry.get('xbrl_tag')} (us-gaap)")
    y = label_year(ticker, entry.get("period_end", "0000"))
    checks["fiscal_year_period"] = (y == year_in_question and entry.get("period_end") == facts["fiscal_year_end"],
                                    f"period end {entry.get('period_end')} = fiscal year end -> company's fiscal {y}")
    checks["value_xbrl"] = (entry.get("value") == x["value"], f"XBRL value {entry.get('value')} {entry.get('unit')}")
    text = release_text(rel["file"])
    hit = find_in_release(text, entry.get("value", 0), entry.get("unit", "USD"), metric, entry.get("period_end"))
    out["release_hit"] = hit
    if hit:
        out["release_excerpt"] = hit["excerpt"]
        checks["value_release"] = (True, f"printed as {hit['printed_as']}")
        checks["period_release"] = (hit["annual_heading"] and hit["period_end_in_heading"],
                                    f"heading: '{hit['heading_excerpt'][:110]}'")
        checks["metric_release"] = (hit["row_label_matches"], f"row label: '{hit['row_label'][-50:]}'")
        checks["units"] = (hit["units_stated"] and entry.get("unit") in ("USD", "USD/shares"),
                           "release in millions / per share; XBRL " + str(entry.get("unit")))
        checks["accounting_basis"] = (hit["gaap_statement"], f"GAAP statement '{hit['statement_title']}'; XBRL us-gaap")
    else:
        out["release_excerpt"] = ""
        for k in ("value_release", "period_release", "metric_release", "units", "accounting_basis"):
            checks[k] = (False, "figure not printed in the release")
    discrepancies = []
    if ticker == "TGT":
        discrepancies.append(f"file {x['file']} is labelled by the calendar year in which the period ends, Target names "
                             f"the year by the year in which it starts; resolved: the question gives the period end "
                             f"({entry.get('period_end')}), which matches the XBRL period and the release heading")
    if hit and hit.get("continuing_ops_split"):
        discrepancies.append("release splits diluted EPS into continuing and discontinued operations; resolved: the "
                             "reference is total diluted EPS (row 'Net income'), which is what us-gaap:EarningsPerShareDiluted "
                             "reports - the continuing-operations figure is a different measure")
    nxt = next_year_release(ticker, entry.get("period_end", "2000-01-01"), rel["file"])
    if nxt:
        later = find_in_release(release_text(nxt), entry["value"], entry["unit"], metric, entry["period_end"])
        if later and later["row_label_matches"]:
            out["following_year"] = f"{nxt}: same figure printed as prior-year value ({later['printed_as']})"
        else:
            discrepancies.append(f"{nxt} (following year) does not print {printed(entry['value'], entry['unit'])} "
                                 f"in a matching row - possible restatement or reclassification")
    else:
        out["following_year"] = "no following-year annual release in the corpus"
    out["checks"] = {k: {"ok": ok, "note": note} for k, (ok, note) in checks.items()}
    out["discrepancies"] = discrepancies
    return out


def main():
    questions = json.load(open(D + "questions_frozen.json"))
    db = sqlite3.connect("data/index/finvest.sqlite")
    report = {}
    for q in questions:
        r = {"id": q["id"], "kind": q["kind"], "question": q["question"], "reference": q["reference"], "facts": []}
        if q["scoring"] == "abstain":
            m = re.search(r"(?:did|by) ([A-Z][\w.&' ]+?)(?: report| disclose|\?)", q["question"])
            company = m.group(1)
            year = int(re.search(r"fiscal (\d{4})", q["question"]).group(1))
            ticker = next((t for t, (short, _) in NAMES.items() if short == company), None)
            if ticker is None:
                files = [f for f in os.listdir("data/raw/json") + os.listdir("data/raw/html") if company.split()[0].lower() in f.lower()]
                docs = db.execute("select count(*) from documents where lower(file_name) like ?", (f"%{company.split()[0].lower()}%",)).fetchone()[0]
                chunks = db.execute("select count(*) from chunks where text like ?", (f"%{company}%",)).fetchone()[0]
                ok = not files and docs == 0
                r["evidence"] = (f"no file in data/raw and no document in the index for {company} ({len(files)} files, {docs} documents); "
                                 f"{chunks} chunks mention the name; corpus companies: {', '.join(NAMES)}")
            else:
                fys = sorted(int(re.search(r"FY(\d{4})", p).group(1)) for p in glob.glob(f"data/raw/json/{ticker}_FY*_facts.json"))
                dated = db.execute("select count(*) from chunks c join documents d using(doc_id) where d.ticker=? and c.fiscal_year=?",
                                   (ticker, year)).fetchone()[0]
                named = db.execute("select count(*) from chunks c join documents d using(doc_id) where d.ticker=? and "
                                   "(c.text like ? or c.text like ?)", (ticker, f"%fiscal {year}%", f"%fiscal year {year}%")).fetchone()[0]
                ok = year < min(fys) and dated == 0 and named == 0
                r["evidence"] = (f"{ticker} XBRL facts files cover fiscal {fys[0]}-{fys[-1]}; index chunks dated {year}: {dated}; "
                                 f"chunks naming fiscal {year}: {named}")
            r["verdict"] = "supported" if ok else "needs review"
            r["discrepancies"] = []
        else:
            xb = [e for e in q["evidence"] if e["source"] == "XBRL"]
            rel = [e for e in q["evidence"] if e["source"] == "earnings release"]
            for x, e in zip(xb, rel):
                ticker = x["file"].split("_")[0]
                metric = next(k for k, tags in TAGS.items() if x["tag"] in tags)
                year = label_year(ticker, x["period_end"])
                if not re.search(rf"fiscal {year}\b", q["question"]):
                    year = -1      # the question names another year: fails fiscal_year_period
                r["facts"].append(check_fact(ticker, metric, year, x, e))
            values = [x["value"] for x in xb]
            arith = True
            if q["scoring"] == "number":
                arith = q["value"] == values[0]
            elif q["scoring"] == "both_numbers":
                pct = (values[1] - values[0]) / abs(values[0]) * 100
                arith = q["values"] == values and round(pct, 1) == q["change"]
                r["arithmetic"] = f"({values[1]} - {values[0]}) / {abs(values[0])} x 100 = {pct:+.2f} % -> reference {q['change']:+.1f} %"
            elif q["scoring"] == "winner":
                names = re.search(r"more [\w ]+: (\w+) or (\w+)\?", q["question"]).groups()
                arith = (names[0] if values[0] > values[1] else names[1]) == q["winner"]
                r["arithmetic"] = f"{names[0]} {values[0]:,} vs {names[1]} {values[1]:,} -> {q['winner']}"
            all_ok = arith and all(c["ok"] for f in r["facts"] for c in f["checks"].values())
            r["discrepancies"] = [d for f in r["facts"] for d in f["discrepancies"]]
            r["verdict"] = "supported" if all_ok else "needs review"
        report[q["id"]] = r
    json.dump(report, open(D + "automated_verification.json", "w"), indent=1)

    rows = list(csv.DictReader(open(D + "verification_sheet.csv", encoding="utf-8")))
    author_cols = ["id", "question", "reference", "where_to_check", "verdict", "corrected_reference", "checked_by", "date"]
    extra = ["auto_verdict", "company", "metric", "fiscal_year_and_period", "value", "units", "accounting_basis",
             "xbrl_document", "xbrl_source_url", "xbrl_excerpt", "release_document", "release_source_url",
             "release_excerpt", "following_year_check", "discrepancies_and_resolution", "auto_checked_by", "auto_checked_at"]
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    for row in rows:
        r = report[row["id"]]
        row.update({k: "" for k in extra})
        row["auto_verdict"] = r["verdict"]
        row["auto_checked_by"] = "evaluation/verify_fresh_references.py (automated, not a person)"
        row["auto_checked_at"] = now
        if not r["facts"]:
            row["company"] = row["metric"] = row["fiscal_year_and_period"] = "n/a (unanswerable item)"
            row["value"] = "expected answer: decline"
            row["release_excerpt"] = r["evidence"]
            row["discrepancies_and_resolution"] = "none"
            continue
        join = lambda key: " || ".join(f["checks"][key]["note"] + ("" if f["checks"][key]["ok"] else " [FAIL]") for f in r["facts"])
        row["company"] = join("company")
        row["metric"] = join("metric") + " | release: " + join("metric_release")
        row["fiscal_year_and_period"] = join("fiscal_year_period") + " | release " + join("period_release")
        row["value"] = join("value_xbrl") + " | release " + join("value_release") + (" | " + r["arithmetic"] if r.get("arithmetic") else "")
        row["units"] = join("units")
        row["accounting_basis"] = join("accounting_basis")
        for key in ("xbrl_document", "xbrl_source_url", "xbrl_excerpt", "release_document", "release_source_url", "release_excerpt"):
            row[key] = " || ".join(f.get(key, "") for f in r["facts"])
        row["following_year_check"] = " || ".join(f.get("following_year", "") for f in r["facts"])
        row["discrepancies_and_resolution"] = "; ".join(r["discrepancies"]) or "none: XBRL and release agree"
    with open(D + "verification_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=author_cols + extra)
        w.writeheader()
        w.writerows(rows)
    verdicts = [r["verdict"] for r in report.values()]
    print(verdicts.count("supported"), "supported,", verdicts.count("needs review"), "need review")
    for r in report.values():
        bad = [(f["xbrl_document"], k, c["note"]) for f in r["facts"] for k, c in f["checks"].items() if not c["ok"]]
        if r["verdict"] != "supported" or r["discrepancies"]:
            print(r["id"], r["verdict"], bad[:4], r["discrepancies"][:2], r.get("evidence", ""))


if __name__ == "__main__":
    main()
