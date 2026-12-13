# Repair log

## Stage 3(a) - reporting-period alignment of extracted facts (13 Dec 2026)
- **Branch:** repair/stage3a (from main 4f7dd32). Not merged, not pushed.
- **Defects:** RC4 (release facts with a period end date got the calendar year), RC3 part 1 (fact matching ignored annual vs quarterly).
- **Files (updated):**
  - /home/jovyan/vault/fin-investigator/finvest/investigation/facts.py: new fiscal_year_ends() (fiscal-year end dates read from the XBRL fact files, no company-specific code), fiscal_period_of_date(), ENDED_PATTERN; detect_period maps "quarter/three months/year ended <date>" onto the fiscal calendar; extract_facts passes the mentioned company to detect_period.
  - /home/jovyan/vault/fin-investigator/finvest/generation/verifier.py: fact_status requires equal period_type (annual vs quarterly) in addition to year and quarter.
- **Files (created):** tests/test_period_alignment.py (17 tests), reports/system_repairs/stage3a_impact.py, run_regression.py, compare_regression.py, reports/__init__.py and reports/system_repairs/__init__.py (needed to run the scripts with python -m).
- **Tests (Terminal, ~/vault/fin-investigator, venv active):**
  1. python -m pytest -q -> expected all pass; **actual 68 passed, 1 deselected (slow)**.
  2. PYTHONPATH=. python reports/system_repairs/stage3a_impact.py -> **actual:** fiscal calendar read for all 8 companies; 12 of 834 corpus facts changed period (AMD and Target "three months ended" footnotes now quarters; Target "twelve months ended 3 Feb 2024" now fiscal 2023); contradiction scan unchanged, 5 genuine (same 5 pairs). Details: stage3a_fact_period_changes.csv, stage3a_impact.json.
  3. python -m reports.system_repairs.run_regression --tag stage3a; python -m reports.system_repairs.compare_regression --tag stage3a -> **actual:** 70-query test set identical (accuracy 0.688, 6/6 declined, answered 0.734, wrong shown 10.9 %; 0 fixed, 0 regressions). 30 regression questions: only UQ11 changed, accept -> abstain (the annual $44.2B is no longer accepted as a quarterly figure). Details: stage3a_regression_detail.csv, stage3a_comparison.json.
- **Outcome:** passed regression. Wrong-period acceptance reduced; no question gained a correct answer yet.
- **Limitations:** quarterly figures in release tables are still not extracted (RC16), so UQ11 cannot yet be answered correctly; questions are not yet resolved to periods (RC5, RC6); the verifier does not yet compare the claim period with the requested period (RC3 part 2).
- **Rollback:** git checkout main (the branch leaves main untouched).


## Stage 3(b) - resolving the periods a question asks about; claim side; verifier mismatch rule (13 Dec 2026)
- **Branch:** repair/stage3b (stacked on repair/stage3a). Not merged, not pushed.
- **Defects:** RC6 (year ranges not expanded), RC5 (periods defined by an end date not mapped to the fiscal calendar; question side AND claim side), RC21 (new, found during this stage: any same-company/metric fact of ANOTHER period made fact_status "mismatch", so correct claims were rejected).
- **Files (updated):**
  - finvest/retrieval/query_analysis.py: RANGE_PATTERN + find_year_ranges (max span 6 years), find_years expands ranges; PERIOD_END_PATTERN (day optional, "that ended in"); resolve_periods(); analyse() replaces the calendar year of a date phrase by the resolved fiscal year/quarter and returns "periods".
  - finvest/investigation/facts.py: fiscal_year_end_dates() (shared), resolve_period_end() (shared by questions and claims), detect_period uses the same pattern/helper (claims such as "the quarter that ended in December 2022" now resolve like questions).
  - finvest/retrieval/normalise.py: period_terms() appends the resolved period ("fiscal 2023 first quarter") to the normalised question; idempotent; user_wording unchanged.
  - finvest/generation/verifier.py (fact_status): mismatch only for the same period with another value, or the same value from another period; figures of other periods with other values are "no information".
- **Files (created):** tests/test_period_resolution.py (20 tests), 3 tests added to tests/test_period_alignment.py, reports/system_repairs/stage3b_impact.py, stage3b_corpus_impact.py.
- **Tests and actual results:**
  1. python -m pytest -q -> **91 passed, 1 deselected**.
  2. stage3b_impact.py: 7 of 100 regression questions analysed differently (R14, M07, UQ09, UQ10: ranges expanded; UQ11 -> fiscal 2023 Q1; UQ01, UQ03 -> same year, explicit period). UQ02 ("closed on 31 January 2023") is NOT covered (known gap, not widened to fit a regression question).
  3. stage3b_corpus_impact.py: same as 3(a) - 12 of 834 facts with changed period; contradiction scan unchanged (5).
  4. Verifier evaluation (160 synthetic claims; original result file restored, new results in stage3b_verifier_evaluation.json): ours accuracy 0.906 -> 0.994, F1 0.938 -> 0.996, supported kept 0.80 -> 1.00, wrong period caught 0.825 -> 0.975; NLI-only control unchanged (0.806). In-distribution synthetic claims - not evidence of real-world gains.
  5. Regression (tag stage3b; earlier intermediate runs kept as stage3b_v1_*, stage3b_v2_*): 70-query test identical (0.688, 6/6, answered 0.734, wrong shown 10.9 %; 0 fixed, 0 regressions). 30 regression questions: **UQ11 now answered correctly** ("$9.5 billion for the quarter that ended in December 2022", reference $9,463M) and accepted; UQ01 wrong-period answer no longer shown (abstains); UQ03 unchanged in content; UQ09 still wrong.
- **Root causes still blocking (new findings):** RC19 - XBRL per-share values are stored as "11.37 USD per share" and VALUE_PATTERN only accepts "$..." or >= 1,000,000 "... USD", so no XBRL diluted-EPS fact is ever extracted (UQ01, UQ10, every EPS check). RC20 - split_claims does not split before a sentence that starts with a citation "[4] ...", merging two claims (UQ01). UQ09 needs structured per-year fact retrieval (Stage 4): the temporal route makes one top-5 retrieval, so most years' facts never reach the generator.
- **Rollback:** git checkout repair/stage3a (or main).



## Stage 3(c)/(d) - per-share values (13 Dec 2026)
- **Branch:** repair/stage3c (stacked on 3b).
- **Defects:** RC19 (XBRL per-share values "11.37 USD per share" never extracted), RC7 (per-share change across a stock split reported as a real change).
- **Files (updated):** finvest/investigation/facts.py (VALUE_PATTERN alternative "<n> USD per share", parse_value, precision); finvest/investigation/investigator.py (compute_inferences: no percentage across a split, reuses contradictions.split_between); finvest/investigation/fact_table.py (growth answers: same rule). **Created:** tests/test_per_share.py (6 tests), reports/system_repairs/corpus_impact.py, run_stage_checks.sh, verifier_eval_frozen.py.
- **Results:** pytest 97 passed. Corpus: exactly 32 diluted-EPS facts added (8 companies x 4 years), none removed; contradiction scan unchanged (5). Regression: 70-query test identical (0.688, 6/6, 10.9 %; 0 fixed, 0 regressions). 30 regression questions: **UQ01 now answered correctly and accepted** ("$11.37 for its fiscal year ended September 2022"); UQ02 keeps the correct $4.27 but its (true) "stated before the 2024 split" sentence is now removed as unverified (loss of a correct detail, no wrong statement); UQ03, UQ09, UQ10, UQ11, UQ14 wording changes only.
- **Evaluation flaw found and fixed:** evaluation/verifier_eval.py regenerates its 160 claims from whatever facts the current extractor finds; after RC19, 138 of 160 claims were different, so the run's 0.988 was on a different test set. verifier_eval_frozen.py freezes the historical claim set (with evidence, asserted identical to evaluation/results/verifier_claims.csv) and reproduces the historical score exactly (main: accuracy 0.906, F1 0.938). On the frozen set: 3b 0.994 / F1 0.996; 3c 0.994 / F1 0.996.


## Stage 4-5 - claim splitting, citation fallback, structured fact evidence, verifier checks, explained abstention (13 Dec 2026)
- **Branch:** repair/stage4 (stacked on 3c). Code commit afc8368.
- **Defects:** RC20 (claims merged when a sentence starts with "[n]"), RC9 (correct claim rejected because of a wrong citation number), structured per-year evidence (UQ09/UQ10: top-k retrieval returned only some years), RC8 (insufficiency sentences never checked), RC10 (conflict check skipped for claims labelled supported), RC11 (magnitude/threshold claims), RC15 (abstentions gave no reason), RC12 (metric acronyms and corpus subsidiaries reported as companies outside the corpus).
- **Files (updated):**
  - finvest/generation/verifier.py: split_claims attaches leading/lone citations to the previous sentence; check_claim() (the unchanged per-claim logic, now a function); verify_answer re-checks a claim its cited passages do not support against all retrieved passages and marks it citation_corrected (never accepted without supporting evidence); every claim gets a reason; apply_conflict_check also checks supported claims.
  - finvest/investigation/investigator.py: structured_evidence() adds the annual XBRL fact passage for every (company, metric, fiscal year) named in the question (full-year facts only; skipped for quarter questions and for more than 6 pairs) and puts them first in the context; check_insufficiency_claims() (an "evidence does not contain X" sentence is contradicted when an annual fact for that company, metric and fiscal year is in the evidence); magnitude_verdict() (doubled/tripled/halved, more than / at least / nearly, exceeded $X) feeds system_verdict; final_answer explains an abstention (why, evidence consulted, what is missing).
  - finvest/retrieval/query_analysis.py: NOT_COMPANIES (EPS, R&D, CEO, ...), is_corpus_entity() (names in the ACQUIRED / SUBSIDIARY_OF relations, word-start match) excluded from "unknown companies".
- **Created:** tests/test_stage4.py (14 tests).
- **Results (actual runs):**
  1. pytest: **111 passed**, 1 deselected.
  2. corpus_impact (repair/stage3c -> stage4): 0 facts added/removed; contradiction scan 5 -> 5.
  3. Frozen verifier set: accuracy 0.994, F1 0.996 (unchanged).
  4. 70-query regression: accuracy (answerable) **0.688 -> 0.719**, unanswerable declined 6/6, answered **0.734 -> 0.812**, wrong shown **10.9 % -> 9.4 %**; fixed S06, M07; **0 regressions**.
  5. 30 regression questions (checked by hand against independent_reference_answers_30.csv):
     - newly correct: UQ09 (Target lowest net income fiscal 2022, $2.78B), UQ10 (AMD diluted EPS 2.57 -> 0.84 -> 0.53 -> 1.00), UQ20 (Mellanox, NVIDIA subsidiary in Israel; no longer declined as "not covered"), UQ29 (now states the claim is incorrect), UQ27 (now "consistent"; before it claimed a conflict), UQ14 (adds the comparability caveat).
     - new wrong answers shown: **UQ04** (Q1 fiscal 2025 guidance stated as full-year guidance; before: abstained) and **UQ13** (Microsoft "highest margin in fiscal 2024" from one net-income figure; the superlative is not checked; before: abstained).
     - now abstaining: UQ23 (the generated "evidence does not contain" sentence was false and is now rejected; the earlier answer was wrong anyway), UQ26 (the generated answer claimed a contradiction between $9.75B and $9.8B; the conflict check rejected it - correct rejection, but no answer).
- **Follow-up (Stage 6):** a full-year claim supported only by quarter evidence (UQ04) -> period-word check; superlative/ratio claims (UQ13) -> known issue.
- **Rollback:** git checkout repair/stage3c.

## Stage 6-8 - shortcut gating, ambiguity, topic-specific risk answers, executive role scope (13 Dec 2026)
- **Branch:** repair/stage6 (stacked on stage4). Commits 2cf8ebc, 0bb9e34. Developed in a separate git worktree so that the Stage 4 GPU run used unchanged code.
- **Defects:** RC1 (dataset shortcut answered other questions: "profit" matched "profitability"; "which company ... changed its chief executive" answered from the revenue table), RC14 (no ambiguity handling), RC2 (risk answers ignored the topic; "warn that ..." never routed), RC13 (segment CEO reported as company CEO), RC17 (claims with "earned $X" not checked as net income), UQ04 follow-up (full-year claim supported by quarter-only evidence).
- **Files (updated):**
  - finvest/investigation/fact_table.py: TEXT_CONDITIONS (said, warn, CEO/executive, acquired, theft, ...) keep text questions away from the figure table; metric words matched as whole words.
  - finvest/config.py: SECTORS (industry of each corpus company).
  - finvest/retrieval/query_analysis.py: "which retailer ..." restricts the companies to that industry; find_ambiguity() flags a described but unnamed company ("the chip company") and relative dates ("last year") without a year.
  - finvest/investigation/investigator.py: a described-company question is declined with a clarification request listing the candidate companies; relative dates get an explanatory note.
  - finvest/investigation/risk_answers.py: topic_groups()/topic_match()/topic_answer(): the topic words of the question (company names, years, category and generic words removed) are matched in risk-factor titles ("dedicated", "stand-alone") or texts; per company and filing year; "warn ... companies" counts as a risk question.
  - finvest/nlp/relations.py + finvest/retrieval/retrievers.py: role_scope() reads the business unit of an executive role from the stored evidence sentence ("... Chief Executive Officer, Walmart U.S."); graph facts carry it and facts about a unit named in the question come first (no database rebuild).
  - finvest/generation/verifier.py: "earned / profit of $X" is checked as net income; period_words_conflict() (full-year claim vs quarter-only evidence and the reverse).
  - reports/system_repairs/run_regression.py: also stores each claim's reason and citation_corrected flag.
- **Created:** tests/test_stage6.py (9 tests).
- **Results (actual runs, tag stage6b = final code of this stage):**
  1. pytest: **120 passed**, 1 deselected.
  2. corpus_impact (stage4 -> stage6): facts unchanged; contradiction scan 5 -> 5.
  3. Frozen verifier set: accuracy 0.994, F1 0.996 (unchanged).
  4. 70-query regression: identical to Stage 4 (0.719, 6/6, answered 0.812, wrong shown 9.4 %), **0 regressions**.
  5. 30 regression questions (against the independent references):
     - UQ04 now correct (Q1 fiscal 2025 guidance, not full-year).
     - UQ05 and UQ24 no longer show the wrong ranking answers from the figure table; both now abstain (UQ05 should name Target - still not answered).
     - UQ08 now declined with a clarification request (candidates NVIDIA, AMD, Intel, Qualcomm) and a note on "last year" - matches the reference.
     - UQ15 correct (NVIDIA 2022/2024, AMD 2024, plus Target and Walmart 2024 combined headings).
     - UQ16 correct (2022: stand-alone COVID-19 risk factor; 2024: none).
     - UQ17 mostly correct (AMD, NVIDIA, Microsoft found; Intel included as an extra; Microsoft's examples are not the AI title).
     - UQ18 correct (John Furner, Walmart U.S.).
     - UQ13 still wrong (superlative "highest margin" not verified) - known issue.
- **Not done in this stage (time):** relation benchmark with AI-labelled gold relations; multi-document tracking beyond the existing contradiction module. Listed in known_issues_remaining.csv.
- **Repairs frozen after this stage** (tag repairs-frozen). Nothing below this line changes system code before the holdout run.
