# Intent classifier on the 70 test queries: why DeBERTa (0.600) is below the rules (0.700)

Analysis only: no model was retrained, no labels or queries were changed. Script:
`reports/classifier_analysis/analyse_intent.py` (reads `evaluation/results/intent_on_eval_queries.json`,
`evaluation/queries.json`, `data/intent/train.json`, `data/intent/validation.json`); output:
`intent_analysis.json` in this folder.

## Per-class results (correct / test questions)

| Intent | Test questions | Rules | TF-IDF + LogReg | DeBERTa-v3-small |
|---|---|---|---|---|
| temporal | 18 | 18/18 | 17/18 | 18/18 |
| multi_hop | 16 | 12/16 | 11/16 | 13/16 |
| relationship | 15 | 14/15 | 11/15 | 9/15 |
| semantic | 11 | 1/11 | 4/11 | 0/11 |
| exact | 10 | 4/10 | 0/10 | 2/10 |
| **accuracy / macro-F1** | 70 | **0.700 / 0.614** | 0.614 / 0.511 | 0.600 / 0.479 |

Both learned models and the rules fail on the same 18 questions (all ten semantic S01-S10, five
exact E01-E04/E10, C04, C06, M07). The difference of 7 questions comes from 10 questions only
DeBERTa gets wrong and 3 only the rules get wrong:

* **Relationship questions phrased with a time or an event** (R04 "Who was Intel's CEO when it reported
  its results in January 2021?", R05, R14 "... during 2021-2024?", R07 "Which company did Microsoft acquire in
  October 2023?", R08, R09): DeBERTa predicts temporal / multi_hop / semantic. The training templates put a
  year almost only into temporal and multi-hop questions, so a year is a strong cue for "temporal". The rules
  look for role and acquisition words first and get these right.
* **Exact questions with a quoted name** (E06 'Which company owns "Arriver US, Inc."?', E08, E09): the
  quoted name is the "exact" cue, but the sentence frame is a relationship question; DeBERTa follows the frame.
* U04 "How many employees does NVIDIA have?" (semantic) -> relationship.

## Distribution shift between training and test data

* The 892 training / 281 validation questions were generated from templates (scripts/make_intent_data.py)
  about companies that are mostly **not** in the corpus (Cisco, Netflix, Tesla, Costco, Oracle ...). Their
  wording is regular ("Show the trend of NVIDIA's operating cash flow over the last three years"); the test
  questions were written by hand and mix cues (a year in a relationship question, a quoted name in a
  relationship frame).
* Class balance differs: relationship is the smallest training class (115 of 892, 13 %) but 21 % of the test
  set; DeBERTa's largest losses are in this class (9/15).
* Mean nearest-neighbour TF-IDF cosine between a test question and its closest training/validation question
  is 0.34: most test questions are far from every template.
* Validation accuracy of DeBERTa was measured on the same template distribution
  (evaluation/results/intent_classifier.json), so it over-estimated the accuracy on hand-written questions.

## Test-set leakage check

* **3 test questions occur verbatim in the training data**: R01 "Who is the CEO of NVIDIA?",
  R11 "Who is Intel's chief financial officer?", U02 "Who is the CEO of Oracle?" (all with the same label).
  One more test question has a training question with TF-IDF cosine above 0.9.
* These overlaps can only raise the learned models' test scores, so they do
  not explain why DeBERTa is lower: all three systems answer them correctly, and without them DeBERTa scores
  39/67 = 0.582 and the rules 46/67 = 0.687. The data files were not changed (the task rules forbid changing datasets and labels); the
  overlap is reported here and in the limitations.
* No test question was used for training decisions in this analysis; no threshold was tuned on the test set.

## Consequence for the system

The rule-based classifier stays the fallback and the router keeps using the intent only as a soft weight;
the figure-table, risk and decomposition branches use their own patterns, so a wrong intent rarely changes
the answer (the 70-query answer accuracy does not depend on the intent accuracy alone). A fair comparison
would need hand-written training questions about other companies and a test set without template overlap;
retraining was out of scope (model weights must not change).
