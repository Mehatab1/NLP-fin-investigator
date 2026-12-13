#!/usr/bin/env bash
# GPU checks for one repair stage, all outputs versioned under reports/system_repairs/<tag>_*; historical files restored.
# Usage: bash reports/system_repairs/run_stage_checks.sh <tag>
set -u
TAG=$1; OUT=reports/system_repairs
python -m evaluation.verifier_eval > $OUT/${TAG}_verifier_eval_log.txt 2>&1
cp evaluation/results/verifier_evaluation.json $OUT/${TAG}_verifier_evaluation.json
cp evaluation/results/verifier_claims.csv $OUT/${TAG}_verifier_claims.csv
git checkout -- evaluation/results/verifier_evaluation.json evaluation/results/verifier_claims.csv
python -u -m reports.system_repairs.run_regression --tag $TAG > $OUT/${TAG}_run_log.txt 2>&1
PYTHONPATH=. python -m reports.system_repairs.compare_regression --tag $TAG > $OUT/${TAG}_compare_log.txt 2>&1
echo STAGE_CHECKS_DONE >> $OUT/${TAG}_run_log.txt
