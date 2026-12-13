"""
Verifier evaluation on a FROZEN claim set (repair-phase fix of an evaluation flaw: evaluation/verifier_eval.py
generates its 160 claims from the facts the CURRENT extractor finds, so any extractor change silently changes
the test set). The set is built once with the extractor of branch main - identical to the claims in
evaluation/results/verifier_claims.csv - saved with its evidence, and every repair stage is scored on it.
Usage: python reports/system_repairs/verifier_eval_frozen.py <tag>
"""
import json, subprocess, sys, types
from pathlib import Path
import pandas as pd

OUT = Path("reports/system_repairs"); FROZEN = OUT / "verifier_claims_frozen.json"
import evaluation.verifier_eval as ve
from finvest.generation.verifier import verify_claim

if not FROZEN.exists():
    src = subprocess.run(["git", "show", "main:finvest/investigation/facts.py"], capture_output=True, text=True, check=True).stdout
    original = types.ModuleType("facts_main"); exec(compile(src, "facts_main", "exec"), original.__dict__)
    ve.extract_facts = original.extract_facts
    claims = ve.build_claims()
    reference = pd.read_csv("evaluation/results/verifier_claims.csv")
    assert [c["claim"] for c in claims] == reference.claim.tolist(), "frozen set differs from the historical claim set"
    FROZEN.write_text(json.dumps(claims, indent=1))
claims = json.loads(FROZEN.read_text())
rows = []
for item in claims:
    result = verify_claim(item["claim"], item["evidence"])
    rows.append({"type": item["type"], "label": item["label"], "claim": item["claim"], "ours": result["label"] == "supported",
                 "fact_check": result.get("fact_check"), "entailment": result.get("entailment")})
frame = pd.DataFrame(rows)
tag = sys.argv[1]
frame.to_csv(OUT / f"{tag}_verifier_frozen_claims.csv", index=False)
summary = ve.scores(frame, "ours")
(OUT / f"{tag}_verifier_frozen.json").write_text(json.dumps(summary, indent=2))
print(tag, json.dumps(summary))
