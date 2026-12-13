"""
Corpus impact of a repair (no LLM): facts from every chunk with the base branch's facts.py vs the current one,
and the corpus-wide contradiction scan.  Usage: python reports/system_repairs/corpus_impact.py <base-ref> <tag>
"""
import json, subprocess, sys, types
from collections import Counter
from pathlib import Path
import pandas as pd
from finvest.storage.database import Database
from finvest import config
from finvest.investigation import facts as new_facts, contradictions

BASE, TAG = sys.argv[1], sys.argv[2]
OUT = Path("reports/system_repairs")
src = subprocess.run(["git", "show", f"{BASE}:finvest/investigation/facts.py"], capture_output=True, text=True, check=True).stdout
old_facts = types.ModuleType("facts_base"); exec(compile(src, "facts_base", "exec"), old_facts.__dict__)
chunks = Database(config.DATABASE_PATH).all_chunks()
old_all = [f for c in chunks for f in old_facts.extract_facts(c)]
new_all = [f for c in chunks for f in new_facts.extract_facts(c)]
key = lambda f: (f["file_name"], f["sentence"], f["metric"], f["value"], f["fiscal_year"], f["quarter"], f["period_type"])
old_keys, new_keys = Counter(map(key, old_all)), Counter(map(key, new_all))
added = [k for k in new_keys if k not in old_keys]; removed = [k for k in old_keys if k not in new_keys]
pd.DataFrame([dict(zip(["file", "sentence", "metric", "value", "fiscal_year", "quarter", "period_type"], k)) | {"change": "added"} for k in added] +
             [dict(zip(["file", "sentence", "metric", "value", "fiscal_year", "quarter", "period_type"], k)) | {"change": "removed"} for k in removed]
             ).to_csv(OUT / f"{TAG}_fact_changes.csv", index=False)

def scan(all_facts):
    groups = {}
    for f in all_facts:
        groups.setdefault((f["ticker"], f["metric"]), []).append(f)
    out = []
    for facts in groups.values():
        out += contradictions.analyse_facts(facts)["genuine_contradictions"]
    return sorted({(p["fact_a"]["ticker"], p["fact_a"]["metric"], p["fact_a"]["file_name"], p["fact_b"]["file_name"]) for p in out})

before, after = scan(old_all), scan(new_all)
result = {"base": BASE, "facts_before": len(old_all), "facts_after": len(new_all), "added": len(added), "removed": len(removed),
          "added_by_metric": Counter(k[2] for k in added), "genuine_before": len(before), "genuine_after": len(after),
          "new_genuine": [list(x) for x in after if x not in before], "gone_genuine": [list(x) for x in before if x not in after]}
(OUT / f"{TAG}_corpus_impact.json").write_text(json.dumps(result, indent=2, default=str))
print(json.dumps(result, indent=1, default=str))
