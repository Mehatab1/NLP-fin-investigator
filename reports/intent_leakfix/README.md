# Removing test queries from the intent training data (16 Dec 2026)

**Problem (V4):** the random template filling of scripts/make_intent_data.py had produced three test queries word for
word in data/intent/train.json: R01 "Who is the CEO of NVIDIA?", R11 "Who is Intel's chief financial officer?",
U02 "Who is the CEO of Oracle?".

**Change:** make_intent_data.py now drops every generated query that matches a question of any evaluation set
(test, dev, both paraphrase sets, stress, UQ, 57-question holdout, fresh holdout; case, spacing and final
punctuation ignored; the 37 draft questions checked at the time were later dropped) and lists what it dropped. Regenerated data: train 892 -> 889 (exactly the three items removed,
nothing else changed); validation 281 unchanged. The intent model was retrained with the unchanged recipe (seed 42,
4 epochs). Old data, model and the stored intent results are backed up in .git/cleanup_backups/intent_leakfix_*/;
evaluation/results/intent_classifier.json was not overwritten (new run: results/intent_classifier.json here).

| Measure | Old model | New model |
|---|---|---|
| Validation (unseen templates), DeBERTa accuracy | 1.000 | 1.000 |
| 70 test queries, DeBERTa intent accuracy | 0.600 | 0.586 |
| 67 test queries without R01, R11, U02 | 0.582 | 0.567 |
| R01, R11, U02 predicted correctly | 3 / 3 (seen in training) | 3 / 3 (not seen) |

Routing changed for 3 of the 70 test queries (E01 now correct; C02 and C08 multi_hop -> temporal), 5 + 5 paraphrases,
2 UQ, 1 holdout, 5 fresh-holdout and 0 draft questions (intent_comparison.json).

**Answers (regression run, reports/system_repairs/leakfix_*):** 70 test queries unchanged in every metric (accuracy
0.750 on answerable, 84.4 % answered, 9.4 % wrong shown, 6/6 declined); two answers worded differently (C02, C08), both
still correct. Among the 30 UQ questions only UQ25 changed: the answer still reports the note's figures but no longer
cites the SEC figure that confirms them, a slightly weaker answer. The 57-question holdout and the fresh holdout were
not re-run here (the fresh holdout is re-run once after the code freeze, as planned).

All 182 default unit tests pass. The test queries themselves are unchanged.
