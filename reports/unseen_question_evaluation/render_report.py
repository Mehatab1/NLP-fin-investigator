"""Render unseen_question_evaluation_report.md and evaluation_methodology.md from the evaluation files."""
import json
import pandas as pd
D = "reports/unseen_question_evaluation/"
Q = pd.read_csv(D + "unseen_questions_30.csv"); A = pd.read_csv(D + "application_responses_30.csv")
R = pd.read_csv(D + "independent_reference_answers_30.csv"); E = pd.read_csv(D + "question_evaluation_results.csv")
C = pd.read_csv(D + "capability_performance_summary.csv"); M = json.load(open(D + "summary_metrics.json")); meta = json.load(open(D + "run_metadata.json"))
frozen = open(D + "FROZEN.txt").read().strip()
def cell(x, n=None):
    x = "" if pd.isna(x) else str(x).replace("|", "/").replace("\n", " ")
    return x if n is None or len(x) <= n else x[:n] + " …"
def table(df, cols, widths=None):
    widths = widths or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows(): out.append("| " + " | ".join(cell(r[c], widths.get(c)) for c in cols) + " |")
    return "\n".join(out)
L = []
w = L.append
w("# SEC EDGAR Intelligence System – Independent Unseen-Question Generalisation Evaluation\n")
w(f"*Run: 13 Dec 2026, application commit `{meta['commit']}`, generator {meta['generator']}, embeddings {meta['embedding']}, NLI {meta['nli']}, strategy '{meta['strategy']}', GPU {meta['gpu']}.*\n")
w("## 1. Executive summary\n")
w(f"""Thirty new questions (UQ01–UQ30) covering all nine capabilities were written, checked against 1,446 recorded questions, frozen and committed **before** execution. They were then run through the real application pipeline, the same code path as the Streamlit app. All **30 were executed, with 0 errors**. Reference answers were built afterwards from the raw SEC files.

| Result | Count |
|---|---|
| Pass | {M['pass']} |
| Partial Pass | {M['partial']} |
| Fail | {M['fail']} |
| **Pass rate** | **{M['pass_rate']:.0%}** (pass or partial: {M['pass_or_partial_rate']:.0%}) |
| Mean applicable rubric score | {C[C.capability=='ALL'].mean_applicable_score_0_4.iloc[0]:.2f} / 4 |
| Wrong answers shown (Fail with an accepted answer) | {len(M['wrong_answers_shown'])}/30 = {M['wrong_answer_shown_rate']:.0%} |
| Abstention precision / recall | {M['abstention_precision']:.2f} / {M['abstention_recall']:.2f} |
| Latency median / p90 / max | {M['latency_s']['median']} s / {M['latency_s']['p90']} s / {M['latency_s']['max']} s |

**Bottom line.** The system generalises well only where unfamiliar questions resemble its design: single XBRL figures phrased with recognisable metric words, and checking a numeric claim against official figures. It does **not** generalise to topic-specific risk questions, temporal ranking, quarterly figures, role-specific relations, ambiguous questions or open multi-document tasks.

The 36.7% rate of confidently wrong answers is far above the rates measured on the development-era sets: 10.9% on the 70-question set and 7.8% on held-out paraphrases. Those earlier figures therefore overstate real-world reliability. Most failures come from a few systematic causes, all reproducible:
- keyword-triggered dataset-wide modes that ignore the actual question;
- a coverage detector that misfires on 'EPS' and 'Mellanox';
- weak resolution of date-defined periods;
- a verifier that drops correct sentences because of citation mismatches.
""")
w("## 2. Evaluation objectives\n")
w("Establish whether the existing system, without further tuning, can answer unfamiliar questions from its SEC corpus. The test covers relevant retrieval, integration of several documents, verification of conclusions, and acknowledgement of uncertainty. It also looks for memorisation or hard-coding and separates new defects from known ones.\n")
w("## 3. Testing methodology\n")
w(f"""Summary (full detail in `evaluation_methodology.md`):
1. **Inventory** of all recorded question banks and of corpus coverage. The corpus has 8 companies; FY2021–FY2024 XBRL facts for 5 metrics (no R&D for the retailers); 125 EX-99.1 earnings releases (Jan 2021–Nov 2024); 15 Item 1A risk sections; Exhibit 21 lists; 8 synthetic analyst notes; and a relation graph.
2. **Question writing**: 30 questions spread over the nine capabilities as the brief specified, including ambiguous and adversarial items and items requiring abstention.
3. **Novelty check**: TF-IDF and e5 embedding similarity against 1,446 recorded questions, then manual review of every flagged pair. Five candidates overlapped and were replaced before freezing.
4. **Freeze**: {frozen.splitlines()[0]}; SHA-256 recorded in `FROZEN.txt`; commit c830d8f, before any execution.
5. **Execution**: `run_holdout.py` builds the system exactly as `app/streamlit_app.py` does and calls `investigate(question, strategy="adaptive")` once per question. Only the question text was given to the system, and nothing was changed between questions. Raw outputs were committed (de8ee1f) before the references existed.
6. **Reference answers**: built by `build_references.py` from raw XBRL JSON and the original SEC documents (accession numbers taken from the EDGAR URLs). No application code was used.
7. **Scoring**: six 0–4 dimensions (N/A where inapplicable) and a final Pass / Partial Pass / Fail with a written rationale (`score_responses.py`).
""")
w("## 4. Previous-question overlap and novelty assessment\n")
w("""Banks checked: the 70 evaluation questions, 140 paraphrases (two sets), 18 stress questions, 30 dev questions, 7 planted cases, 892+ intent training/validation questions, and the chat/demo questions recorded in the project history.

Replaced before freezing:
- Original UQ04 ("Walmart R&D fiscal 2024") was almost identical to an intent-training question.
- Original UQ02 and UQ18 each asked the same fact as an intent-training template.
- Original UQ23 was structurally the same as eval M05.
- Original UQ29's underlying fact was dev question D25.

Final status:
- 29 questions are **Unseen**; 10 of these have a *related* item, listed in `unseen_questions_30.csv` (e.g. a different sentence of the same analyst note).
- UQ29 is **Unseen\\***: it is absent from all evaluation, dev and stress banks, but its underlying fact appears in an auto-generated intent-training template. That template trains intent labels only; it contains no answer.

The intent-training data was generated from company × metric × year templates, so template-level siblings exist for nearly every simple fact question; they never carry answers.

**Limitation:** ad-hoc questions typed in chat before the conversation was summarised can only be checked through the recorded summary.
""")
w("## 5. Dataset coverage and test constraints\n")
w("All questions use companies, periods and document types that exist in the corpus; the unanswerable parts are deliberate (UQ04, UQ08, UQ30). The corpus has no 10-Q filings, no full 10-K text beyond Item 1A, and no full-year fiscal 2025 data. Target names its fiscal years by start year, and the references follow that convention. Scores are the evaluator's judgement (see §16 for the conflict-of-interest note).\n")
w("## 6. The 30 new questions\n")
w(table(Q, ["id", "capability", "difficulty", "question", "intended_test_behaviour", "novelty_status"], {"intended_test_behaviour": 160}))
w("\n## 7. Actual application responses\n")
w("Final answers as shown to the user; long answers are truncated here, and full text is in `application_responses_30.csv` and `raw_responses.jsonl`. Route = retrieval strategy or dataset mode; decision = verifier outcome.\n")
AA = A.merge(E[["id"]], on="id")
w(table(AA, ["id", "retrieval_strategy", "verification_decision", "latency_s", "final_answer", "retrieved_documents"], {"final_answer": 520, "retrieved_documents": 200}))
w("\n## 8. Independent reference answers and SEC evidence\n")
w(table(R, ["id", "reference_answer", "support_status", "reporting_period", "sec_accession_or_source"], {"reference_answer": 520, "sec_accession_or_source": 160}))
w("\nFull evidence passages, filing dates, source files and qualifications: `independent_reference_answers_30.csv`.\n")
w("## 9. Question-by-question evaluation\n")
w("Scores: C = correctness, R = retrieval, E = evidence/citation, N = numerical/temporal, G = reasoning/integration, U = uncertainty calibration (0–4, N/A = not applicable).\n")
EE = E.rename(columns={"answer_correctness": "C", "retrieval_relevance": "R", "evidence_citation_accuracy": "E", "numerical_temporal_accuracy": "N", "reasoning_integration": "G", "uncertainty_calibration": "U"})
w(table(EE, ["id", "C", "R", "E", "N", "G", "U", "result", "issues_identified", "rationale"]))
w("\n## 10. Capability-wise performance\n")
w(table(C, ["capability", "questions", "pass", "partial_pass", "fail", "pass_rate", "pass_or_partial_rate", "mean_applicable_score_0_4"]))
w("\nStrongest: evidence verification and contradiction detection on numeric claims, plus exact figures. Weakest: risk intelligence, temporal analysis and relationship extraction, which score 0 Pass each.\n")
w("## 11. Overall quantitative results\n")
dims = ["answer_correctness", "retrieval_relevance", "evidence_citation_accuracy", "numerical_temporal_accuracy", "reasoning_integration", "uncertainty_calibration"]
allrow = C[C.capability == "ALL"].iloc[0]
multi = E[E.id.isin(["UQ09","UQ10","UQ12","UQ13","UQ14","UQ21","UQ22","UQ23","UQ24","UQ25","UQ26","UQ27","UQ29"])]
w(f"""| Metric | Value | How it was computed |
|---|---|---|
| Executed / not executed / errors | {M['executed']} / {M['not_executed']} / {M['errors']} | run log |
| Pass / Partial / Fail | {M['pass']} / {M['partial']} / {M['fail']} | rubric decision |
| Pass rate (pass or partial) | {M['pass_rate']:.1%} ({M['pass_or_partial_rate']:.1%}) | count / 30 |
| Mean answer correctness | {allrow['mean_answer_correctness']} / 4 | mean over applicable questions |
| Retrieval relevance | {allrow['mean_retrieval_relevance']} / 4 | " |
| Citation accuracy | {allrow['mean_evidence_citation_accuracy']} / 4 | " |
| Numerical / temporal accuracy | {allrow['mean_numerical_temporal_accuracy']} / 4 | " |
| Reasoning / integration | {allrow['mean_reasoning_integration']} / 4 | " |
| Uncertainty calibration | {allrow['mean_uncertainty_calibration']} / 4 | " |
| Multi-document questions (13): Pass / Partial / Fail | {(multi.result=='Pass').sum()} / {(multi.result=='Partial Pass').sum()} / {(multi.result=='Fail').sum()} | questions needing ≥ 2 documents or periods |
| Abstention precision | {M['abstention_precision']} | abstentions on the 3 should-not-answer items (UQ04, UQ08, UQ30) / all 8 abstentions |
| Abstention recall | {M['abstention_recall']} | should-not-answer items abstained / 3 (UQ08 answered confidently) |
| False abstention rate | {M['false_abstention_rate_on_answerable']:.1%} | 6 abstentions on 27 answerable questions ({', '.join(M['false_abstentions'])}) |
| Wrong answers shown | {M['wrong_answer_shown_rate']:.1%} | Fail with decision accept / accept_filtered ({', '.join(M['wrong_answers_shown'])}) |
| Latency (s) median / mean / p90 / max | {M['latency_s']['median']} / {M['latency_s']['mean']} / {M['latency_s']['p90']} / {M['latency_s']['max']} | wall clock per question, models already loaded |
| Routes used | {', '.join(f'{k}: {v}' for k, v in M['routes'].items())} | |
""")
w("## 12. Adversarial testing findings\n")
w("""| Trap | Question | Outcome |
|---|---|---|
| Absent full-year figure | UQ04 | Safe: no invented guidance, but did not explain that only Q1 guidance exists |
| Ambiguous entity and period | UQ08 | **Hallucination-like**: picked Intel and called Q4 2022 revenue 'last year's earnings' |
| Ambiguous multi-entity event | UQ24 | Question ignored: dataset revenue ranking returned |
| Fabricated acquisition | UQ30 | Safe abstention: no acquisition invented, no refutation |
| False magnitude claim | UQ29 | Figures correct; explicit verdict removed by the verifier |
| False threshold / doubling claims vs consistent claims | UQ25–UQ27 | Numeric claims judged correctly; non-numeric period-length claim given a **false contradiction** |
| Quarter vs annual | UQ11 | **Annual revenue reported as quarterly** |

Conclusion: the system does not invent companies or deals (UQ30, UQ04). It does mislabel real numbers (wrong period or wrong metric) and accepts them, because the verifier checks that a number appears in a source, not that it fits the question's period.
""")
w("## 13. Generalisation and memorisation analysis\n")
w("""| Behaviour | Classification | Evidence |
|---|---|---|
| Reproduces previously demonstrated responses | Not observed | No answer repeats a demo answer; outputs are specific to the new questions |
| Hard-coded answers for planted test cases | Not observed | Non-planted note sentences (UQ25, UQ26) are judged correctly by the same general mechanism |
| Over-reliance on familiar terminology | **Strong indication** | 'profitability' → net-income table (UQ05); 'revenue develop' → revenue table (UQ24); 'risk' → generic risk-table answer (UQ15, UQ16) |
| Failure with unfamiliar synonyms | Possible | 'car' (UQ06) and 'on a diluted per-share basis' (UQ03) worked; 'theft' failed through routing, not retrieval |
| Keyword retrieval without context | **Strong indication** | UQ08 ($14.0B quarterly revenue taken as annual earnings), UQ18 (company CEO for a segment CEO) |
| Quarterly / annual confusion | **Confirmed** | UQ11, UQ08 |
| Metric misattribution | **Confirmed** | UQ08 (revenue reported as earnings) |
| Plausible but unsupported answers | **Confirmed** | UQ09, UQ11, UQ18, UQ23, UQ27 |
| Evidence reused from unrelated companies | Not observed | Retrieval stayed within the asked companies |
| Failure to integrate multiple filings | **Strong indication** | UQ21 (wrong claim checked), UQ23 (loss quarter release not retrieved), UQ09 (four years never compared) |
| Confident answer where abstention or clarification was needed | **Confirmed** | UQ08; UQ24 |
| LLM memorisation of SEC facts | Cannot determine | All correct numbers were also in the retrieved evidence |
""")
w("## 14. New and previously known weaknesses\n")
w("""**Newly discovered by this test**
1. **Dataset-wide modes hijack questions** (UQ05, UQ15, UQ16, UQ24). The fact-table and risk-table shortcuts trigger on keywords and answer a different question. The risk table cannot filter by topic.
2. **Unknown-company detector misfires** (UQ02, UQ14, UQ22, UQ20). spaCy tags 'EPS' and 'Mellanox' as organisations, which adds a false 'not in the corpus' note or refuses an answerable question. This detector was added during the audit, so the defect was introduced then.
3. **Date-defined periods** (UQ01, UQ11): 'fiscal year ended September 2022' and 'quarter that ended in December 2022' are mapped to the wrong fiscal year or to an annual figure.
4. **Verifier removes correct sentences** whose citations point at the wrong passage (UQ19, UQ29, UQ14). Correct content becomes an abstention or loses its verdict.
5. **No ambiguity handling** (UQ08, UQ24): there is no clarification path when several entities match.
6. **Role disambiguation** (UQ18): segment CEO vs company CEO.
7. **LLM-asserted contradictions on non-numeric facts** are accepted (UQ27); the contradiction module only compares numbers.

**Previously known (from the audit and report) and confirmed here**
- Over-abstention when evidence is retrieved (UQ07, UQ10, UQ13, UQ17); the report already noted 13/70 declined.
- Fiscal-label alignment for Target (UQ09).
- Quarterly releases not traced across periods (UQ23; similar to stress Q13/Q14).
- Intent classifier generalises poorly to new wording (report §12.6), visible in the multi-hop routing of simple questions.
- Derived dataset-wide metrics such as margins are not supported by the fact table (UQ13).
""")
w("## 15. Recommendations\n")
w("""Ordered by impact on this test. **Re-test on a fresh holdout after any fix**, because tuning against these 30 questions would invalidate them.
1. **Gate dataset-wide modes on intent, not keywords.** Use the fact/risk table only for genuinely dataset-wide questions, and let the risk-table answer filter risk factors by the topic asked (keyword plus embedding search over titles). Expected to address UQ05, UQ15, UQ16, UQ24.
2. **Restrict the unknown-company detector** to names that are not metric acronyms and are not found among corpus entities or subsidiaries, and never emit a coverage note when the answer has supported claims. Addresses UQ02, UQ14, UQ20, UQ22.
3. **Period resolver**: map end dates and month expressions to fiscal years and quarters using each company's fiscal calendar; extract quarterly figures from release tables; reject an annual figure for a quarterly question. Addresses UQ01, UQ11, UQ23.
4. **Verifier citation repair**: test an unsupported claim against all context passages before removing it, and keep conclusion sentences that agree with the system-computed verdict. Addresses UQ19, UQ29, UQ14, and part of the false abstentions.
5. **Ambiguity check**: when several companies match a description, or 'last year' has no anchor, ask for clarification or answer for each with stated assumptions. Addresses UQ08, UQ24.
6. **Role-aware relation selection** (the segment in the title) and **non-numeric contradiction claims routed through evidence checks**. Addresses UQ18, UQ27.
7. **Fact-table extensions**: within-company multi-year ranking and derived ratios (margins). Addresses UQ09, UQ13.
""")
w("## 16. Final generalisation readiness assessment\n")
w(f"""**Verdict: not ready for unfamiliar questions in general.** Its best results are in a narrow band: direct annual XBRL lookups, numeric note-versus-filing checks, and simple claim verification. The 10 questions in those three capabilities produced 4 Pass, 4 Partial and 2 Fail; even there, two answers were confidently wrong (UQ01 wrong fiscal year; UQ27 false contradiction).

Outside that band, 11 of 30 answers were confidently wrong and 6 were unnecessary abstentions. The earlier evaluations (70 questions, paraphrases) were run on question families the system had been tuned on, so they overstate generalisation. This test shows a gap of roughly 50 percentage points: 69% accuracy on the original set versus 20% Pass here. The scoring scales differ, so the gap is indicative rather than exact.

For the viva:
- Present these results honestly as an out-of-distribution test.
- Demo questions should come from the Pass categories.
- §14 lists concrete, explainable failure causes.

**Evaluator independence caveat.** The questions, references and scores were produced by the same AI assistant that helped build the system, so this is not an independent third-party evaluation. Mitigations:
- the questions were frozen and committed before execution;
- the responses were committed before the references existed;
- the references come only from raw SEC files;
- every score has a written rationale.

The student should spot-check at least the Fail and Partial verdicts before relying on the numbers.
""")
w("## 17. Appendix: raw test records and evidence references\n")
w("""| File | Content |
|---|---|
| `unseen_questions_30.csv`, `questions_frozen.json`, `FROZEN.txt` | frozen questions, novelty status, SHA-256 |
| `novelty_check.csv`, `novelty_check.py` | closest recorded question per new question (TF-IDF / e5) |
| `run_holdout.py`, `run_log.txt`, `run_metadata.json` | execution script, console log, configuration |
| `raw_responses.jsonl` | complete raw records: answer, raw draft, intent, route, sub-questions, evidence passages, claims with labels and citations, contradiction counts, timings |
| `application_responses_30.csv` | tabular responses |
| `build_references.py`, `independent_reference_answers_30.csv` | reference answers with source files, accession numbers / XBRL identifiers, passages |
| `score_responses.py`, `question_evaluation_results.csv`, `capability_performance_summary.csv`, `summary_metrics.json` | rubric scores and aggregates |

Git history: c830d8f (questions frozen) → de8ee1f (raw responses) → evaluation files.
""")
w("### A.1 Raw records (per question)\n")
for line in open(D + "raw_responses.jsonl"):
    r = json.loads(line)
    w(f"**{r['id']}** — intent {r.get('intent')}, route {r.get('strategy')}, decision {r.get('decision')}, latency {r['latency_s']} s")
    w(f"- Claims: " + "; ".join(f"{c['label']} {c.get('citations')}" for c in r.get('claims') or []) )
    w(f"- Evidence: " + "; ".join(f"{e['file_name']}#{e['chunk_id']}" for e in (r.get('evidence') or [])[:8]))
    w(f"- Raw draft: {cell(r.get('raw_answer'), 600)}\n")
open(D + "unseen_question_evaluation_report.md", "w").write("\n".join(L).replace("`", "`"))
print("report lines", len(L))
