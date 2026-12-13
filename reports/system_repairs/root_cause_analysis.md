# Root-cause analysis (Stage 1, read-only audit, 13 Dec 2026)

Baseline: code on branch main (4f7dd32, includes the query normaliser 072f828); GitHub main = d21c61f.
Diagnostic sets: 70-query test set and the 30 questions UQ01-UQ30. **Both have now been used for diagnosis and
are regression sets, not unseen holdouts.** Probes marked [R] were reproduced with unit-level calls
(no data or GPU needed); the others are confirmed by reading the code and the recorded run outputs.

| ID | Problem (examples) | Root cause | File / function | Evidence | Sev. | Status |
|---|---|---|---|---|---|---|
| RC3 | Wrong-period answers accepted (UQ01, UQ11) | fact matching ignored annual vs quarterly; no claim-period vs question-period check | verifier.fact_status, verify_answer | [R] quarterly claim vs annual XBRL fact -> "match" | P0 | **fixed** (3a fact matching; question periods 3b) |
| RC4 | Release facts get the calendar instead of the fiscal year | detect_period used the calendar year of "quarter ended <date>" | facts.detect_period | [R] QCOM "fiscal first quarter ended Dec 25, 2022" -> FY2022 | P0 | **fixed in Stage 3(a)** |
| RC5 | No period resolution in queries | no parsing of "quarter/year ended <Month Year>", no fiscal calendar | retrieval/query_analysis | [R] quarters = [] | P0 | **fixed in Stage 3(b)** |
| RC6 | Year ranges not expanded (UQ09, UQ10) | find_years returns only the years written | query_analysis.find_years, decomposer | [R] "2021 to 2024" -> [2021, 2024] | P0 | **fixed in Stage 3(b)** |
| RC7 | Per-share changes ignore stock splits | compute_inferences / fact-table growth do not use split dates | investigator.compute_inferences, FactTable.answer | [R] "NVDA diluted eps changed by -44.2%" (split artefact) | P0 latent | **fixed in Stage 3(d)** |
| RC8 | False "evidence missing" sentences shown (UQ01) | sentences matching ABSTENTION_PATTERN are never checked; prompt encourages them | verifier.ABSTENTION_PATTERN, generator.SYSTEM_PROMPT | [R] | P0 | **fixed in Stage 4** (annual facts; quarterly statements not checked) |
| RC10 | False contradiction shown (UQ27) | apply_conflict_check skips claims already labelled supported | verifier.apply_conflict_check | [R] | P0 | **fixed in Stage 4** |
| RC17 | Wrong metric accepted (UQ08: revenue called "earned") | fact_status returns "none" when the claim has no metric word | verifier.fact_status | code + run record | P0 | **fixed in Stage 6** (earned/profit -> net income) |
| RC1 | Shortcut modes answer another question (UQ05, UQ24) | substring "profit" in "profitability"; "which company" triggers the fact table before routing | fact_table.answer, investigator.answer_from_fact_table | [R] | P0 | **fixed in Stage 6**; KI01 remains (other dataset wordings) |
| RC2 | Risk answers ignore the topic (UQ15, UQ16); UQ17 never routed | is_risk_question = word "risk"; no topic matching; category dump | risk_answers | [R] | P1 | **fixed in Stage 6**; KI04 remains (stem matching) |
| RC9 | Correct claims rejected for citation mismatch (UQ19) | only cited passages are checked | verifier.verify_answer | code | P1 | **fixed in Stage 4** |
| RC11 | No verdict for magnitude/threshold claims (UQ29) | direction-only regex | investigator.system_verdict | [R] -> None | P1 | **fixed in Stage 4** |
| RC12 | False coverage notes / refusal (UQ02, UQ14, UQ20, UQ22) | every non-corpus spaCy ORG ("EPS", "Mellanox") is "unknown" | query_analysis.find_unknown_companies, coverage_note, out_of_scope_reason | run records | P1 | **fixed in Stage 4** |
| RC13 | Segment CEO taken as company CEO (UQ18) | role normalised to "CEO" without the business unit | relations.executive_relations | code | P1 | **fixed in Stage 6** (role scope at query time) |
| RC14 | No ambiguity handling (UQ08, UQ24) | stage does not exist | investigator.investigate | code | P1 | **fixed in Stage 6** (described company, relative dates) |
| RC15 | Abstentions not explained (UQ30, UQ07) | fixed message | investigator.final_answer | code | P1 | **fixed in Stage 4** |
| RC16 | Quarterly figures unavailable (UQ11, UQ23) | sentences with "|" (table rows) skipped | facts.extract_facts | code + Stage 3(a) impact run | P1 | open (KI08) |
| RC18 | XBRL facts not fully traceable | start date and accession (accn) not stored | scripts/download_edgar.pick_annual_values | code | P2 | open - needs approval: changes stored data (KI09) |
| - | UQ07, UQ10, UQ17 abstentions | probably RC9 / RC6 | - | not yet reproduced | - | to verify |

## Evaluation-record and report inconsistencies found
1. Unseen-test scoring note for UQ10 said all four AMD facts were retrieved; FY2022 was not (RC6).
2. Reference answers UQ02/UQ22 call Walmart's FY2024 EPS ($1.91, filed 15 Mar 2024) pre-split; it is split-adjusted (split 23 Feb 2024). Originals unchanged; a versioned correction is needed.
3. Adaptive nDCG@10: 0.598 (original index, REPORT 8.2), 0.601 (after risk sections, 12.2), 0.607 (paraphrase-test run) - three different runs.
4. Verifier F1 0.942 (before audit changes) vs 0.938 (after).
5. generator.py docstring says the default is the 1.5B model; config uses 7B.
6. Status report said "8 commits ahead of 4849d4c"; GitHub main is d21c61f (stale tracking ref).
7. Test counts: 39 (compliance matrix), 51 (13 Dec), 68 after Stage 3(a).


## Status after the repairs (13 Dec 2026, tag repairs-frozen)
Every root cause in the table above was repaired, except RC16 and RC18. Measured effects and the problems that remain
are in repair_log.md, before_after_comparison.csv, known_issues_remaining.csv and independent_evaluation_report.md.
Additional root causes found during the repairs: RC19 (XBRL per-share values never extracted; fixed 3c), RC20 (claims
merged after "[n]"; fixed 4), RC21 (facts of other periods caused false mismatches; fixed 3b).
