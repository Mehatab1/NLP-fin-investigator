#!/usr/bin/env bash
# GPU checks for one repair stage; all outputs versioned under reports/system_repairs/<tag>_*.
# The verifier is scored on the FROZEN 160-claim set (verifier_eval_frozen.py), not on a regenerated one.
# Usage: bash reports/system_repairs/run_stage_checks.sh <tag>
set -u
TAG=$1; OUT=reports/system_repairs
PYTHONPATH=. python $OUT/verifier_eval_frozen.py $TAG > $OUT/${TAG}_verifier_eval_log.txt 2>&1
python -u -m reports.system_repairs.run_regression --tag $TAG > $OUT/${TAG}_run_log.txt 2>&1
PYTHONPATH=. python -m reports.system_repairs.compare_regression --tag $TAG > $OUT/${TAG}_compare_log.txt 2>&1
echo STAGE_CHECKS_DONE >> $OUT/${TAG}_run_log.txt
