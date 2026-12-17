# Evaluation independence audit (V4), 15 Dec 2026

**Question:** are the reported results measured on questions that did not shape the system?
**Answer:** for the current code (f721bdd), no. Every stored result for this code comes from question sets that guided
its development. Blind, first-contact results exist only for older code versions. This folder documents what overlaps,
splits the stored results into clean and affected subsets (without re-running anything), and states what each number
can and cannot support. A fresh frozen question set is in reports/fresh_holdout/. It was run once on the current code on 16 Dec (39 / 42
correct, XBRL fact questions only); its references were verified by hand by the author, so it is an independent
first-contact result for that question type (reports/fresh_holdout/RESULTS.md).

Everything here is produced by python -m evaluation.audit_independence (CPU, under a minute, no models). It reads
the question banks and stored results and writes only to this folder. No question, reference, label, data file, index,
model or earlier result was changed.

## Files
| File | Content |
|---|---|
| overlap_pairs.csv | every text overlap between an evaluation item and any other bank: exact, normalised, near_duplicate (same wording, same names, years and metric) or template_similar (same wording pattern, different company/year/metric: not counted as a leak) |
| item_status.csv | one row per evaluation item: text overlap, fact overlap, whether it guided a code change ("targeted", with the evidence), status |
| results_split.csv | every stored per-query run, split into subsets: all, text_leak, fact_overlap, clean_text_and_fact, targeted, not_targeted; the "all" row is checked against the run's stored summary |
| used_fact_keys.json | every (company, metric, fiscal year) any earlier question asks about (input for the fresh set) |
| summary.json | counts, the leaked test queries with the template that produced them, input file hashes, first-contact results |
| source_runs/ | copies of the 14 Dec (REPORT 14 baseline) and 15 Dec (current code, f721bdd) run outputs, which were only in the untracked .git/cleanup_backups/; the originals are unchanged |

## Banks compared
Intent classifier training (892) and validation (281) data, development set (30), test queries (70), two paraphrase
sets (2 x 70), stress questions (18), the 30 former "unseen" questions (UQ, now a regression set), the 57-question
holdout, the app's 5 example questions and every question string in tests/. The 7 planted analyst-note sentences are
document text, not questions, and are not compared.

Three kinds of overlap:
1. **Text** - exact, normalised (case, punctuation, possessives, FY/fiscal spellings) or near-duplicate (difflib ratio
   >= 0.85 and the same names, years and metric).
2. **Fact** - the same (company, metric, fiscal year) as a question of a bank the system was developed on before the
   set's first run. Rule-based extraction; conservative for Target (both readings of its fiscal-year name count).
3. **Process** - the item's result was used to choose or check a code change: listed as fixed in a repair-stage
   comparison, traced as a failure in REPORT 13/14, named in code, or copied into a unit test.

## Findings
### Text overlap with data the system was trained or tuned on
| Item | Question | Overlaps with | Cause |
|---|---|---|---|
| R01 | Who is the CEO of NVIDIA? | intent training item 687 (exact); app example question | intent template "Who is the CEO of {company}?" |
| R11 | Who is Intel's chief financial officer? | intent training item 857 (exact) | template "Who is {company}'s chief financial officer?" |
| U02 | Who is the CEO of Oracle? | intent training item 173 (exact) | template "Who is the CEO of {company}?" |
| M01 | Compare Intel and AMD revenue in fiscal 2023. | app example question (same text without the full stop) | - |
| H04 (holdout) | What were Target's total revenues in fiscal 2023? | dev set D06 "What was Target's revenue in fiscal 2023?" (near-duplicate) | template generation |

The docstring of scripts/make_intent_data.py states that the test queries cannot leak into the intent data. That is
not true for R01, R11 and U02: the random template filling produced them verbatim. Effect on the reported intent
result (REPORT 5.2): the fine-tuned DeBERTa classifier labels all three correctly, so its test accuracy is 0.600 with
them and 39 / 67 = 0.582 without them; the rule-based (0.700 -> 0.687) and TF-IDF (0.614 -> 0.597) baselines are
affected the same way. The pipeline routes these three questions with a classifier that has seen them. Their answers
(and M01's) are correct in every stored run after v1 (in v1, R11 and M01 were wrong). Without the four text-overlap
items the current test accuracy is 45 / 61 = 0.738 instead of 48 / 64 = 0.750.

No UQ item is a text duplicate of an earlier bank. Unit tests copy 11 evaluation questions verbatim or nearly
(T01, C01, E01; UQ01, UQ09, UQ11, UQ13, UQ17; H32, H40, H44). These tests were written after the sets' first runs, so
they are not a leak into those runs, but they show the items guided code changes; they are counted as "targeted".

### Fact overlap (same company, metric and year as an earlier bank)
test 70: 12 items (7 with the dev set, 5 with an app example); UQ 30: 10; holdout 57: 24 (mostly with the test and
UQ sets, which were development sets by 13 Dec). DATASET.md said the test set shares no (company, metric, year) with
the dev set; the audit finds M03, M04, M07, M08, T09 (and T07, C05 under the conservative Target rule) do.

### Process contamination (which runs were first contact)
| Set | First contact (blind) | Used to guide changes from |
|---|---|---|
| test 70 | v1 run, 11 Dec 17:44 UTC (old system: 1.5B generator, MiniLM) | 12 Dec: REPORT 12 says the post-audit fixes were motivated partly by test observations (T08); 13 Dec: every wrong answer traced (REPORT 13) |
| UQ 30 | first run, 13 Dec (frozen 01:52 UTC before execution) | 13 Dec stage 3-8 repairs; UQ09 fix (REPORT 14) |
| holdout 57 | two blind runs, 13 Dec 14:22 UTC (code before and after the stage 3-8 repairs) | 14 Dec reliability fixes (REPORT 14), H44 fix 15 Dec |
| dev 30, paraphrases, stress 18 | development sets by design | - |

The MiniLM and final runs of 11 Dec (REPORT 8.3, 0.656) are repeated exposures of the test set: REPORT 8.1 states
that the configuration was chosen on the dev set, which this audit cannot verify further.

## Results, split (from results_split.csv)
**First-contact results** (the only measurements that no fix was tuned to; they describe older code):

| Run | All | Clean (no text or fact overlap) | Affected |
|---|---|---|---|
| Holdout, blind, before repairs (4f7dd32), corrected refs | 37 correct / 12 wrong shown / 8 abstained (57) | 18 / 9 / 6 (33) | text: 1 / 0 / 0 (1); fact: 19 / 3 / 2 (24) |
| Holdout, blind, after repairs (a370205), corrected refs | **42 / 11 / 4** (57) | **24 / 7 / 2 (33)** | text: 1 / 0 / 0 (1); fact: 18 / 4 / 2 (24) |
| UQ 30, first run (pass / partial / fail) | 6 / 7 / 17 | 2 / 5 / 13 (20) | fact: 4 / 2 / 4 (10) |
| Test 70, v1 (old system), accuracy on answerable | 0.250 (64) | 0.280 (50 of 55) | text leak: 0.333 (3 of 4) |

The holdout references of four Target items were corrected after the blind run (reference_corrections.json, a
fiscal-year naming error); both the frozen and the corrected scores are in results_split.csv.

**Current code (f721bdd, 15 Dec) - development results, not independent:**

| Set | All | Targeted items | Not targeted |
|---|---|---|---|
| Test 70, accuracy (answerable) / answered / wrong shown | 0.750 / 0.844 / 9.4 % | 0.304 (23 items) | 1.000 (41 answerable of 47) |
| Holdout 57, correct / wrong shown / abstained | 51 / 3 / 3 | 10 / 3 / 3 (16) | 41 / 0 / 0 (41) |

The holdout gain from 42 (first blind run after the repairs) to 51 comes entirely from the 16 targeted items; the 41
items that no fix targeted were already all correct in the blind run. The test-set gain from 0.688 (12 Dec) to 0.750
likewise comes from targeted items. These gains show that the fixes work on the questions they were made for; they
say nothing about new questions.

## Impact on validity
* The current headline figures (README, REPORT 14) are development-set results and must not be read as an estimate
  of performance on new questions. They are reported separately and labelled as such.
* The best available estimate of generalisation is the blind holdout run of 13 Dec on the repaired code: 42 / 57
  correct, 11 wrong answers shown (24 / 33 correct, 7 wrong shown on the items with no overlap at all). It measures
  code a370205, not the current code; the 14-15 Dec fixes were not tested on unseen questions.
* The three leaked intent-training items change the intent accuracy by under 0.02 and do not change any answer result.
* Fact overlap does not reveal answers (references come from the raw files), but a fix written for a fact can make the
  same fact easier in another set; results on the fact-overlap subsets are therefore less informative.
* Sample sizes are small (33 clean holdout items): differences of a few questions are within noise.

## Reproduce
    source venv/bin/activate
    python -m evaluation.audit_independence     # writes this folder's csv/json files
    python -m evaluation.frozen_set selftest    # the shared scorer reproduces the four stored holdout summaries
