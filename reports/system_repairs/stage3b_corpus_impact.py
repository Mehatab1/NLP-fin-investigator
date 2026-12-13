"""
Stage 3(a) impact analysis (no LLM): compares the facts extracted from EVERY corpus chunk with the
original code (facts.py on branch main) and the repaired code, and re-runs the corpus-wide contradiction scan.
Output: reports/system_repairs/stage3b_corpus_fact_period_changes.csv and stage3b_corpus_impact.json
"""
import json, subprocess, types
from collections import Counter
from pathlib import Path
import pandas as pd

OUT = Path("reports/system_repairs"); OUT.mkdir(parents=True, exist_ok=True)
from finvest.storage.database import Database
from finvest import config
from finvest.investigation import facts as new_facts, contradictions

original_source = subprocess.run(["git", "show", "main:finvest/investigation/facts.py"], capture_output=True, text=True, check=True).stdout
old_facts = types.ModuleType("facts_original"); exec(compile(original_source, "facts_original", "exec"), old_facts.__dict__)

print("fiscal calendar read from XBRL files:", {t: [str(d) for d in v] for t, v in new_facts.fiscal_year_ends().items()})
chunks = Database(config.DATABASE_PATH).all_chunks()
rows, totals = [], Counter()
for chunk in chunks:
    old = old_facts.extract_facts(chunk); new = new_facts.extract_facts(chunk)
    totals["facts"] += len(new)
    for a, b in zip(old, new):
        key_a = (a["fiscal_year"], a["quarter"], a["period_type"]); key_b = (b["fiscal_year"], b["quarter"], b["period_type"])
        if key_a != key_b:
            totals["changed"] += 1
            rows.append({"file": chunk["file_name"], "ticker": b["ticker"], "metric": b["metric"], "value": b["value"],
                         "before": key_a, "after": key_b, "sentence": b["sentence"][:220]})
    if len(old) != len(new):
        totals["count_differs"] += 1
pd.DataFrame(rows).to_csv(OUT / "stage3b_corpus_fact_period_changes.csv", index=False)

def scan(module):
    all_facts = [f for c in chunks for f in module.extract_facts(c)]
    groups = {}
    for f in all_facts:
        groups.setdefault((f["ticker"], f["metric"]), []).append(f)
    genuine = []
    for facts in groups.values():
        genuine += contradictions.analyse_facts(facts)["genuine_contradictions"]
    return sorted({(p["fact_a"]["ticker"], p["fact_a"]["metric"], p["fact_a"]["file_name"], p["fact_b"]["file_name"]) for p in genuine})

before, after = scan(old_facts), scan(new_facts)
result = {"chunks": len(chunks), "facts": totals["facts"], "facts_with_changed_period": totals["changed"],
          "chunks_with_different_fact_count": totals["count_differs"],
          "changes_by_ticker": Counter(r["ticker"] for r in rows), "genuine_before": len(before), "genuine_after": len(after),
          "genuine_after_list": [list(x) for x in after],
          "only_before": [list(x) for x in before if x not in after], "only_after": [list(x) for x in after if x not in before]}
(OUT / "stage3b_corpus_impact.json").write_text(json.dumps(result, indent=2, default=str))
print(json.dumps(result, indent=1, default=str))
for r in rows[:8]: print(r["file"], r["before"], "->", r["after"], "|", r["sentence"][:140])
