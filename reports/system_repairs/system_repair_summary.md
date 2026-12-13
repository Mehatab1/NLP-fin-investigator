# System repair summary (13 Dec 2026)

**Scope.** A full audit (Stage 1), root-cause analysis and staged repairs (Stages 3-8) of the existing architecture -
no new architecture, no model weights changed, no database or index rebuilt, no hardcoded answers. Every stage was
developed on its own branch, tested (unit tests, fact-extraction impact, frozen verifier set, both regression sets)
and logged in repair_log.md before the next one started. The repairs were then frozen (tag repairs-frozen) and the
system was tested on a new 57-question holdout built and hashed after the freeze.

## What was repaired
| Area | Root causes | Stage |
|---|---|---|
| Fiscal periods: question periods ("quarter that ended in December 2022", "2021 to 2024"), claim periods, quarterly vs annual facts | RC3-RC6, RC21 | 3a-3b |
| Per-share figures: XBRL EPS never extracted; changes across stock splits | RC19, RC7 | 3c-3d |
| Verifier: claim splitting, wrong citation numbers, unchecked "evidence does not contain" sentences, conflict claims, magnitude claims ("more than doubled"), earnings verbs, full-year vs quarter wording | RC20, RC9, RC8, RC10, RC11, RC17 | 4-6 |
| Evidence: annual fact passages for every company and year a question names | (UQ09/UQ10) | 4 |
| Routing: dataset shortcut answering other questions; "which retailer ..."; ambiguous company and relative dates | RC1, RC14 | 6 |
| Risk questions: topic-specific answers (titles or texts), "warn that ..." | RC2 | 6 |
| Executives: business-unit roles (CEO of Walmart U.S. vs CEO of Walmart) | RC13 | 6 |
| Answers: explained abstentions; coverage detector no longer treats EPS or Mellanox as unknown companies | RC15, RC12 | 4 |

## Measured effect (before_after_comparison.csv)
| Evaluation | Before | After |
|---|---|---|
| 70-query test - accuracy on answerable / answered / wrong shown | 0.688 / 0.734 / 10.9 % | **0.719 / 0.812 / 9.4 %** (0 regressions) |
| 30 regression questions - correct / partial / wrong shown / abstained | 10 / 1 / 11 / 8 | **20 / 2 / 1 / 7** |
| Frozen verifier set (160 claims) - accuracy / F1 | 0.906 / 0.938 | **0.994 / 0.996** |
| **New holdout (57, blind)** - correct / wrong shown / abstained | 37 / 12 / 8 | **42 / 11 / 4** |
| Retrieval (adaptive nDCG@10 / Hit@5) | 0.607 / 0.969 | 0.607 / 0.969 (unchanged) |
| Unit tests | 51 | 120 |

**Reading these numbers honestly.** The regression sets guided the repairs, so their gains are the upper end. The
holdout is the fair measure: +5 correct answers out of 57 and one wrong answer fewer. **About one shown answer in five
is still wrong on new questions**, concentrated in dataset questions with unusual wording, subsidiary -> parent
questions and risk-topic lists (known_issues_remaining.csv KI01-KI05). The verifier numbers are on synthetic claims
and do not by themselves show real-world gains.

## Remaining issues
See known_issues_remaining.csv: 12 items, the most important being KI01 (dataset questions worded "among the eight
companies"), KI02 (superlatives such as "highest margin" are not checked), KI03 (subsidiary -> parent), KI04 (risk-topic
stem matching). RC16 (quarterly table rows) and RC18 (XBRL start date and accession; changes stored data, needs approval)
were not repaired. The relation benchmark planned for Stage 8 was not built.

## Reconciled numbers in earlier documents
- Adaptive retrieval nDCG@10: 0.598 (original report), 0.601 (after the corpus change of 12 Dec), **0.607** (after the query
  normaliser of 13 Dec; unchanged by the repairs). Each number is correct for its code version.
- Verifier F1 on the 160 claims: 0.942 (original), 0.938 (after date normalisation, 12 Dec), **0.996** (after the repairs,
  frozen claim set). The evaluation script regenerates its claims from extracted facts, so after RC19 the set itself
  changed; verifier_eval_frozen.py freezes the historical 160 claims and reproduces 0.906 / 0.938 on main exactly.
- Unit tests: 39 (12 Dec), 51 (13 Dec, main), **120** (after the repairs).
- The status report said the GitHub repository was up to date; GitHub is at d21c61f and the local main (4f7dd32) and
  all repair branches are **not pushed**.

## Reproducibility
REPRODUCE.md lists the commands, commits and expected outputs for every number above.
