# Reproducing the repair results

All commands run from the project root on the DataLab JupyterHub (tested on the ROME node, NVIDIA RTX A6000 48 GB),
with the project's virtual environment and the local model cache:

    cd ~/vault/fin-investigator
    source venv/bin/activate
    export HF_HOME=$PWD/.hf_cache PYTHONDONTWRITEBYTECODE=1

No API is called; all models are local (Qwen2.5-7B-Instruct generator, e5-small-v2 embeddings, DeBERTa NLI and
intent models). Model weights were not changed during the repairs; the database and indexes were not rebuilt.

## 1. Unit tests (CPU, seconds)

    python -m pytest -q          # expected: 120 passed, 1 deselected

## 2. Effect of a stage on the extracted facts (CPU, about a minute)

    PYTHONPATH=. python reports/system_repairs/corpus_impact.py <base-branch> <tag>
    # writes reports/system_repairs/<tag>_corpus_impact.json and <tag>_fact_changes.csv

## 3. Verifier on the frozen claim set + regression sets (GPU, about 5 minutes)

    bash reports/system_repairs/run_stage_checks.sh <tag>

This runs, in order:
1. verifier_eval_frozen.py - the 160 historical verifier claims (frozen in verifier_claims_frozen.json and asserted
   identical to evaluation/results/verifier_claims.csv) -> <tag>_verifier_frozen.json
2. run_regression.py - the 70-query test set and the 30 former "unseen" questions (now regression questions)
   through the application pipeline -> <tag>_answers_70.csv, <tag>_responses_30.jsonl
3. compare_regression.py - comparison with the original results (evaluation/results/paraphrase_original_answers_after.csv,
   reports/unseen_question_evaluation/raw_responses.jsonl) -> <tag>_comparison.json, <tag>_compare_log.txt

The generator decodes greedily, so repeated runs give the same answers on the same hardware and library versions;
small differences can appear on other GPUs.

## 4. Independent holdout (Stage 10-11)

    python reports/holdout_evaluation/build_holdout.py      # only to inspect: the frozen file must not be rebuilt
    sha256sum reports/holdout_evaluation/questions_frozen.json   # must equal FROZEN.txt
    python -u -m reports.holdout_evaluation.run_holdout      # asserts the hash, then runs blind
    python reports/holdout_evaluation/score_holdout.py       # -> holdout_scored.csv, holdout_summary.json

## 5. Which code produced which result

| Result | Branch / commit |
|---|---|
| original baseline | main (d21c61f on GitHub) |
| Stage 3(a) | repair/stage3a 4137b02 |
| Stage 3(b) | repair/stage3b 8fb3d64 |
| Stage 3(c)/(d) | repair/stage3c 8e58ec8, 3efe948 |
| Stage 4-5 | repair/stage4 afc8368 (records e3a1928) |
| Stage 6-8 | repair/stage6 2cf8ebc, 0bb9e34 |

Rollback of any stage: check out the previous branch; main is unchanged until the final merge.
