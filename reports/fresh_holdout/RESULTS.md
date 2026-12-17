# Fresh holdout - results of the single run (16 Dec 2026) - FINAL

**What this result is:** a first-contact evaluation of the current code on 42 questions that no earlier set, test or
example used, run once, scored with rules fixed before the run, against references verified by hand by the author.
The run was made before the manual check (the author's decision); the stored answers were then re-scored against the
verified references without running the system again (scored_verified.csv, summary_verified.json). The check made no
correction, so the verified score equals the first score, question by question. An automated recheck by the AI
assistant was used at first and withdrawn at the author's request; its files are kept outside the project in
.git/cleanup_backups/.

## Conditions
| Condition | Status |
|---|---|
| References | **verified by hand by the author (mehatab), 16 Dec**: 42 / 42 confirmed, no correction. The author marked F36-F42 "Decline" (= the reference: the system must decline); recorded as "yes" with the author's agreement, original sheet kept in .git/cleanup_backups/. The sheet's date column says 12/15/2026 as entered |
| Evidence (automated, second layer) | evaluation/verify_fresh_references.py (16 Dec, after the manual check) re-opened both sources for every question and checked company, metric, fiscal year and period, value, units and accounting basis: 42 / 42 supported. Evidence columns (document, SEC URL, excerpt, following-year check, discrepancies) were added to verification_sheet.csv; the author's columns are unchanged; details in automated_verification.json. Discrepancies found and resolved: Target's fiscal-year naming (F12) and Qualcomm's continuing-operations EPS split (F14, F17: the reference is total diluted EPS, as tagged in XBRL). No restatement: every figure with a following-year release in the corpus is printed again unchanged |
| Questions frozen | questions_frozen.json SHA-256 856a00f7..., frozen 15 Dec 19:08 UTC; unchanged (checked before the run by frozen_set) |
| Code | commit f721bdd, no changes in finvest/ or app/; models, prompts, thresholds and index unchanged |
| Runs | exactly one: 16 Dec 00:12:36-00:13:29 UTC (run_metadata.json, run_log.txt). The runner was extended beforehand to log claims, citations and the full result; it does not touch the system's output |
| Hardware | NVIDIA RTX A6000 (DataLab, ROME); Qwen2.5-7B-Instruct, greedy decoding |

## Result (frozen scoring rules; summary_verified.json, identical to the provisional summary.json)
| Kind | n | Correct | Wrong answer shown | Abstained |
|---|---|---|---|---|
| Single fact | 24 | 24 | 0 | 0 |
| Change between two years | 5 | 2 | 3 | 0 |
| Two-company comparison | 6 | 6 | 0 | 0 |
| Unanswerable (must decline) | 7 | 7 | 0 | 0 |
| **All** | **42** | **39 (92.9 %)** | **3** | **0** |

All 35 answerable questions were answered (no false abstention); all 7 unanswerable ones were declined.

## Error analysis (error_analysis.csv)
F25, F26 and F28 are scored wrong because their rule (both_numbers, as in the old holdout) requires both yearly values
in the answer, while the question only asks for the percentage. All three answers state the correct percentage
(+17.3 %, +2.9 %, -36.5 %) and nothing else. This is a mismatch between question and rule in the set's design, made
before the run; the score is not changed after the fact. Read with the percentage as the criterion, 42 / 42 would be
correct - this reading is post hoc and is given only as context.

## Other observations
* **Verification status shown to the user:** 22 answers VERIFIED, 13 CONFLICTING EVIDENCE, 7 INSUFFICIENT EVIDENCE
  (the declined ones). All 13 "conflicting" answers are correct; none has a numeric contradiction, the label comes
  from the qualitative contradiction check (e.g. press-release boilerplate compared with an XBRL sentence). This is
  the known false-conflict-badge issue; it does not affect correctness but would mislead a user on 13 of 35 answers.
* **Runtime:** 53 s for 42 questions plus about 10 s model loading; median 1.06 s, 90th percentile 2.33 s, maximum
  7.49 s (the first question). Comparisons are answered from the fact table in 0.07 s.
* **Evidence:** every answer cites the company's XBRL facts file plus earnings releases (predictions.csv,
  cited_evidence_files; claims and citations in raw_responses.jsonl).

## Limits
* The references were verified after the run (the answers could not be affected; the check changed no value).
* The set covers XBRL facts only (single figures, changes, comparisons) plus declines. It does not test
  relationships, contradictions, commentary or risk topics, where the earlier sets show most failures (holdout blind
  run: relation 1 / 6, risk topics 1 / 4). The 92.9 % applies to this question type only and must not be read as
  overall accuracy.
* 42 questions: one question is 2.4 points; the 95 % interval for 39 / 42 is roughly 81-98 % (Wilson).
* Qualcomm and Microsoft are over-represented (more of their facts were unused).
* The set is now used. Any change made because of these answers turns it into a development set.

## Files
questions_frozen.json, FROZEN.txt, verification_sheet.csv, reference_evidence.csv (inputs);
raw_responses.jsonl (full system output per question), run_metadata.json, run_log.txt,
scored.csv and summary.json (provisional score), scored_verified.csv and summary_verified.json (final score),
predictions.csv (per question: decision, abstention, intent, strategy, status, claims, cited files, latency),
error_analysis.csv.
