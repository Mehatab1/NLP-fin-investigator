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
