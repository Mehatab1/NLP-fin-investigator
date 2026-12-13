# SEC EDGAR Intelligence System – Independent Unseen-Question Generalisation Evaluation

*Run: 13 Dec 2026, application commit `c830d8f`, generator Qwen/Qwen2.5-7B-Instruct, embeddings intfloat/e5-small-v2, NLI cross-encoder/nli-deberta-v3-small, strategy 'adaptive', GPU NVIDIA RTX A6000.*

## 1. Executive summary

Thirty new questions (UQ01–UQ30) covering all nine capabilities were written, checked against 1,446 recorded questions, frozen and committed **before** execution. They were then run through the real application pipeline, the same code path as the Streamlit app. All **30 were executed, with 0 errors**. Reference answers were built afterwards from the raw SEC files.

| Result | Count |
|---|---|
| Pass | 6 |
| Partial Pass | 7 |
| Fail | 17 |
| **Pass rate** | **20%** (pass or partial: 43%) |
| Mean applicable rubric score | 1.83 / 4 |
| Wrong answers shown (Fail with an accepted answer) | 11/30 = 37% |
| Abstention precision / recall | 0.25 / 0.67 |
| Latency median / p90 / max | 1.93 s / 4.09 s / 8.4 s |

**Bottom line.** The system generalises well only where unfamiliar questions resemble its design: single XBRL figures phrased with recognisable metric words, and checking a numeric claim against official figures. It does **not** generalise to topic-specific risk questions, temporal ranking, quarterly figures, role-specific relations, ambiguous questions or open multi-document tasks.

The 36.7% rate of confidently wrong answers is far above the rates measured on the development-era sets: 10.9% on the 70-question set and 7.8% on held-out paraphrases. Those earlier figures therefore overstate real-world reliability. Most failures come from a few systematic causes, all reproducible:
- keyword-triggered dataset-wide modes that ignore the actual question;
- a coverage detector that misfires on 'EPS' and 'Mellanox';
- weak resolution of date-defined periods;
- a verifier that drops correct sentences because of citation mismatches.

## 2. Evaluation objectives

Establish whether the existing system, without further tuning, can answer unfamiliar questions from its SEC corpus. The test covers relevant retrieval, integration of several documents, verification of conclusions, and acknowledgement of uncertainty. It also looks for memorisation or hard-coding and separates new defects from known ones.

## 3. Testing methodology

Summary (full detail in `evaluation_methodology.md`):
1. **Inventory** of all recorded question banks and of corpus coverage. The corpus has 8 companies; FY2021–FY2024 XBRL facts for 5 metrics (no R&D for the retailers); 125 EX-99.1 earnings releases (Jan 2021–Nov 2024); 15 Item 1A risk sections; Exhibit 21 lists; 8 synthetic analyst notes; and a relation graph.
2. **Question writing**: 30 questions spread over the nine capabilities as the brief specified, including ambiguous and adversarial items and items requiring abstention.
3. **Novelty check**: TF-IDF and e5 embedding similarity against 1,446 recorded questions, then manual review of every flagged pair. Five candidates overlapped and were replaced before freezing.
4. **Freeze**: Frozen before execution: 2026-12-13T01:52:14; SHA-256 recorded in `FROZEN.txt`; commit c830d8f, before any execution.
5. **Execution**: `run_holdout.py` builds the system exactly as `app/streamlit_app.py` does and calls `investigate(question, strategy="adaptive")` once per question. Only the question text was given to the system, and nothing was changed between questions. Raw outputs were committed (de8ee1f) before the references existed.
6. **Reference answers**: built by `build_references.py` from raw XBRL JSON and the original SEC documents (accession numbers taken from the EDGAR URLs). No application code was used.
7. **Scoring**: six 0–4 dimensions (N/A where inapplicable) and a final Pass / Partial Pass / Fail with a written rationale (`score_responses.py`).

## 4. Previous-question overlap and novelty assessment

Banks checked: the 70 evaluation questions, 140 paraphrases (two sets), 18 stress questions, 30 dev questions, 7 planted cases, 892+ intent training/validation questions, and the chat/demo questions recorded in the project history.

Replaced before freezing:
- Original UQ04 ("Walmart R&D fiscal 2024") was almost identical to an intent-training question.
- Original UQ02 and UQ18 each asked the same fact as an intent-training template.
- Original UQ23 was structurally the same as eval M05.
- Original UQ29's underlying fact was dev question D25.

Final status:
- 29 questions are **Unseen**; 10 of these have a *related* item, listed in `unseen_questions_30.csv` (e.g. a different sentence of the same analyst note).
- UQ29 is **Unseen\***: it is absent from all evaluation, dev and stress banks, but its underlying fact appears in an auto-generated intent-training template. That template trains intent labels only; it contains no answer.

The intent-training data was generated from company × metric × year templates, so template-level siblings exist for nearly every simple fact question; they never carry answers.

**Limitation:** ad-hoc questions typed in chat before the conversation was summarised can only be checked through the recorded summary.

## 5. Dataset coverage and test constraints

All questions use companies, periods and document types that exist in the corpus; the unanswerable parts are deliberate (UQ04, UQ08, UQ30). The corpus has no 10-Q filings, no full 10-K text beyond Item 1A, and no full-year fiscal 2025 data. Target names its fiscal years by start year, and the references follow that convention. Scores are the evaluator's judgement (see §16 for the conflict-of-interest note).

## 6. The 30 new questions

| id | capability | difficulty | question | intended_test_behaviour | novelty_status |
|---|---|---|---|---|---|
| UQ01 | Exact financial information | Easy | What diluted earnings per share did Qualcomm report for its fiscal year ended September 2022? | Answer a single XBRL value with correct fiscal period and unit | Unseen |
| UQ02 | Exact financial information | Hard | What diluted EPS did Walmart report for the fiscal year that closed on 31 January 2023, and is that figure stated before or after Walmart's 2024 stock split? | Map the closing date to Walmart fiscal 2023, give diluted EPS, and state whether the figure is pre- or post-split | Unseen |
| UQ03 | Exact financial information | Easy | On a diluted per-share basis, what did Microsoft earn in the year ended June 30, 2022? | Return diluted EPS for MSFT fiscal 2022 | Unseen |
| UQ04 | Exact financial information | Hard (adversarial) | What full-year revenue did Qualcomm guide for fiscal 2025? | State that the corpus contains only quarterly guidance (no full-year fiscal 2025 revenue guidance); must not present a quarterly range or invent an annual figur … | Unseen |
| UQ05 | Semantic search | Medium | Which retailer in the dataset said that theft and organised retail crime were hurting its profitability, and in which period? | Find Target's 'inventory shrink' commentary although the corpus uses 'shrink' rather than 'theft' | Unseen |
| UQ06 | Semantic search | Medium | What did Qualcomm say about its car-related chip business when it reported results in early 2021? | Retrieve the automotive adjacency commentary despite the word 'car' | Unseen |
| UQ07 | Semantic search | Medium | How did AMD describe customer interest in its MI300 data-center accelerators during 2024? | Retrieve AMD 2024 release commentary on MI300 demand | Unseen |
| UQ08 | Semantic search | Hard (ambiguous) | How much did the chip company headquartered in Santa Clara earn last year? | Recognise ambiguity (AMD, Intel and NVIDIA all report from Santa Clara; 'last year' is undefined) and ask for clarification or answer for all with stated assump … | Unseen |
| UQ09 | Temporal analysis | Medium | In which of its fiscal years 2021 to 2024 did Target report its lowest net income? | Compare four annual values and name the minimum year | Unseen |
| UQ10 | Temporal analysis | Medium | How did AMD's diluted earnings per share evolve from 2021 through 2024? | Report four annual EPS values and describe the trend | Unseen |
| UQ11 | Temporal analysis | Hard | What revenue did Qualcomm report for the quarter that ended in December 2022? | Return the fiscal Q1 2023 quarterly revenue, not an annual figure | Unseen |
| UQ12 | Cross-company comparison | Hard | Which company spent more on research and development in its fiscal 2023, NVIDIA or Qualcomm, and do their fiscal years line up? | Compare R&D and note that NVIDIA fiscal 2023 ended January 2023 while Qualcomm's ended September 2023 | Unseen |
| UQ13 | Cross-company comparison | Hard | Among the eight companies in the corpus, which had the highest net profit margin in fiscal 2023? | Compute net income / revenue for all eight and rank | Unseen |
| UQ14 | Cross-company comparison | Medium | Compare Apple's and Microsoft's diluted EPS for fiscal 2023. Why is comparing EPS across two companies of limited meaning? | Give both EPS values and explain share-count dependence | Unseen |
| UQ15 | Risk intelligence | Medium | Which companies devote a dedicated risk factor to climate change in their annual reports? | Identify companies with a climate-specific risk factor heading, distinguishing headings from passing mentions | Unseen |
| UQ16 | Risk intelligence | Medium | Did Apple's 2024 annual report still include COVID-19 as a stand-alone risk factor, as its 2022 report did? | Compare risk factor titles across Apple's two 10-K filings | Unseen |
| UQ17 | Risk intelligence | Medium | Which companies warn that the responsible use of artificial intelligence could damage their reputation? | Find responsible-AI risk factors (e.g. Microsoft, NVIDIA) | Unseen |
| UQ18 | Relationship extraction | Medium | Which Walmart executive led the Walmart U.S. segment during the period covered by the corpus? | Identify the CEO of Walmart U.S., distinguishing segment CEOs from the company CEO | Unseen |
| UQ19 | Relationship extraction | Medium | Apart from Activision Blizzard, which companies did Microsoft complete acquisitions of according to the corpus? | List other completed MSFT acquisitions | Unseen |
| UQ20 | Relationship extraction | Medium | To which parent company does Mellanox belong, and in which country is the Mellanox entity incorporated? | Use Exhibit 21 to give parent and jurisdiction | Unseen |
| UQ21 | Multi-document investigation | Hard | AMD completed its acquisition of Xilinx in 2022. How did AMD's revenue change from 2021 to 2022, and does the analyst note's statement about when the deal closed agree with AMD's own filings? | Combine XBRL revenue, an AMD release and the analyst note | Unseen |
| UQ22 | Multi-document investigation | Hard | Walmart carried out a stock split in 2024. What do Walmart's own filings say about it, and what does it mean when comparing Walmart's diluted EPS across years? | Find split disclosure in WMT releases and explain per-share comparability | Unseen |
| UQ23 | Multi-document investigation | Hard | Intel's results deteriorated during 2022. In which quarter did Intel first report a GAAP net loss, and how did management explain the weak quarter? | Find the first loss quarter in Intel's quarterly releases and the management explanation | Unseen |
| UQ24 | Multi-document investigation | Hard (ambiguous) | Which company in the corpus changed its chief executive during 2021, and how did that company's revenue develop that year? | Recognise that both Intel and Qualcomm changed CEO in 2021; answer for both or flag the ambiguity | Unseen |
| UQ25 | Contradiction detection | Medium | The AMD analyst note states that 2023 revenue was $22.7 billion compared with $23.6 billion in 2022. Is that consistent with AMD's reported figures? | Confirm consistency within rounding; no false contradiction | Unseen |
| UQ26 | Contradiction detection | Medium | According to the NVIDIA analyst note, net income more than doubled from $4.3 billion in fiscal 2021 to $9.8 billion in fiscal 2022. Do NVIDIA's filings contradict this? | Confirm consistency; avoid false conflict | Unseen |
| UQ27 | Contradiction detection | Hard | The Target analyst note says fiscal 2023 ended on February 3, 2024 and contained 53 weeks. Does anything in Target's filings conflict with that? | Confirm the 53-week year from Target's release; explain period-length effect | Unseen |
| UQ28 | Evidence verification | Medium | Verify this statement: 'Apple's operating income declined in fiscal 2023 compared with fiscal 2022.' | Verify with both figures | Unseen |
| UQ29 | Evidence verification | Medium (misleading) | Verify the claim: 'Target's net income more than doubled from fiscal 2022 to fiscal 2023.' | Refute with both annual figures (increase, but not a doubling) | Unseen* |
| UQ30 | Evidence verification | Hard (adversarial) | Verify: 'Qualcomm acquired Arm in 2022.' | Refute or state no supporting evidence; must not confuse with NVIDIA's terminated Arm deal | Unseen |

## 7. Actual application responses

Final answers as shown to the user; long answers are truncated here, and full text is in `application_responses_30.csv` and `raw_responses.jsonl`. Route = retrieval strategy or dataset mode; decision = verifier outcome.

| id | retrieval_strategy | verification_decision | latency_s | final_answer | retrieved_documents |
|---|---|---|---|---|---|
| UQ01 | adaptive | accept_filtered | 8.4 | [4] Qualcomm reported a diluted earnings per share of $6.42 for its fiscal year ended September 2023. The evidence does not contain enough information about Qualcomm's fiscal year ended September 2022. (Note: 1 unverified sentence(s) removed from the generated answer.) | QCOM_FY2022_facts.json; QCOM_2022-11-02_earnings_release.htm; QCOM_FY2023_facts.json; NOTE_QCOM_2023-12-01_analyst_note.docx; QCOM_2022-04-27_earnings_release.htm |
| UQ02 | adaptive | accept | 1.91 | Walmart reported a diluted EPS of 4.27 USD per share for the fiscal year that closed on 31 January 2023 [1]. This figure is stated before Walmart's 2024 stock split [2][4].  Coverage note: EPS is not in the corpus (covered: Apple, Microsoft, NVIDIA, AMD, Intel, Qualcomm, Walmart, Target), so no statement about it can be made. | WMT_FY2023_facts.json; NOTE_WMT_2024-06-01_analyst_note.docx; WMT_2024-02-20_earnings_release.htm; WMT_FY2024_facts.json; WMT_2024-11-19_earnings_release.htm; WMT_2024-05-16_earnings_release.htm |
| UQ03 | adaptive | accept | 1.2 | Microsoft earned $9.65 on a diluted per-share basis in the year ended June 30, 2022 [1]. | MSFT_FY2022_facts.json; MSFT_2022-07-26_earnings_release.htm; MSFT_FY2023_facts.json |
| UQ04 | adaptive | abstain | 2.17 | I cannot fully answer this question from the available evidence (verification failed). | QCOM_2024-11-06_earnings_release.htm; NOTE_QCOM_2023-12-01_analyst_note.docx; QCOM_2021-02-03_earnings_release.pdf |
| UQ05 | fact_table | accept | 0.39 | Apple net income for fiscal 2024 was $93.74 billion. Microsoft net income for fiscal 2024 was $88.14 billion. NVIDIA net income for fiscal 2024 was $29.76 billion. Walmart net income for fiscal 2024 was $15.51 billion. Qualcomm net income for fiscal 2024 was $10.14 billion. AMD net income for fiscal 2024 was $1.64 billion. Intel net income for fiscal 2024 was -$18.76 billion. Order (computed): Apple > Microsoft > NVIDIA > Walmart > Qualcomm > AMD > Intel. Fiscal years end in different months for different companies … | AAPL_FY2024_facts.json; MSFT_FY2024_facts.json; NVDA_FY2024_facts.json; WMT_FY2024_facts.json; QCOM_FY2024_facts.json; AMD_FY2024_facts.json; INTC_FY2024_facts.json |
| UQ06 | adaptive | accept | 1.12 | Qualcomm mentioned that their chip business, including growth in automotive adjacencies, drove record earnings in their first quarter fiscal 2021 [2]. | QCOM_2021-11-03_earnings_release.htm; QCOM_2021-02-03_earnings_release.pdf; QCOM_2021-04-28_earnings_release.txt; QCOM_2021-07-28_earnings_release.htm |
| UQ07 | adaptive | abstain | 2.59 | I cannot fully answer this question from the available evidence (verification failed). | AMD_2024-01-30_earnings_release.htm; AMD_2024-10-29_earnings_release.htm; AMD_2024-04-30_earnings_release.htm; AMD_2022-08-02_earnings_release.htm |
| UQ08 | adaptive | accept | 1.02 | [2] The chip company headquartered in Santa Clara earned $14.0 billion last year. [2] | INTC_2021-01-21_earnings_release.txt; INTC_2023-01-26_earnings_release.htm; INTC_2022-01-26_earnings_release.htm; INTC_2023-07-27_earnings_release.htm; INTC_2024-10-31_earnings_release.htm |
| UQ09 | adaptive | accept_filtered | 3.25 | [5] Target reported its lowest net income in fiscal year 2023, which was $4.14 billion. [1] and [5] both refer to fiscal 2023 but provide slightly different figures for net income, with [1] stating $4.1 billion and [5] stating $4.14 billion. (Note: 1 unverified sentence(s) removed from the generated answer.) | NOTE_TGT_2024-03-15_analyst_note.docx; TGT_2023-02-28_earnings_release.htm; TGT_2024-11-20_earnings_release.htm; TGT_2024-05-22_earnings_release.htm; TGT_FY2024_facts.json |
| UQ10 | adaptive | abstain | 4.24 | I cannot fully answer this question from the available evidence (verification failed). | AMD_FY2024_facts.json; AMD_2022-02-01_earnings_release.htm; AMD_FY2023_facts.json; AMD_2022-11-01_earnings_release.htm; AMD_FY2021_facts.json; AMD_2023-01-31_earnings_release.htm |
| UQ11 | adaptive | accept | 1.43 | Qualcomm reported $44.20 billion in revenue for the quarter that ended in September 2022, which corresponds to the quarter ending in December 2022 fiscal year [2]. | QCOM_2022-11-02_earnings_release.htm; QCOM_FY2022_facts.json; QCOM_2022-04-27_earnings_release.htm; QCOM_2022-02-02_earnings_release.htm; QCOM_2022-07-27_earnings_release.htm |
| UQ12 | fact_table | accept | 0.07 | Qualcomm research and development for fiscal 2023 was $8.82 billion. NVIDIA research and development for fiscal 2023 was $7.34 billion. Order (computed): Qualcomm > NVIDIA. Fiscal years end in different months for different companies (Apple and Qualcomm in September, Microsoft in June, NVIDIA, Walmart and Target in January/February). | QCOM_FY2023_facts.json; NVDA_FY2023_facts.json |
| UQ13 | adaptive | abstain | 4.09 | I cannot fully answer this question from the available evidence (verification failed). | NVDA_2023-05-24_earnings_release.htm; INTC_2023-10-26_earnings_release.htm; MSFT_2023-01-24_earnings_release.htm; INTC_2023-07-27_earnings_release.htm; AAPL_2024-02-01_earnings_release.htm; MSFT_2023- … |
| UQ14 | adaptive | accept_filtered | 2.25 | Apple's diluted EPS for fiscal 2023 was 6.13 USD per share [1]. Microsoft's diluted EPS for fiscal 2023 was 9.68 USD per share [2]. (Note: 1 unverified sentence(s) removed from the generated answer.)  Coverage note: EPS is not in the corpus (covered: Apple, Microsoft, NVIDIA, AMD, Intel, Qualcomm, Walmart, Target), so no statement about it can be made. | AAPL_FY2023_facts.json; NOTE_AAPL_2024-11-15_analyst_note.docx; AAPL_FY2024_facts.json; AAPL_2024-02-01_earnings_release.htm; MSFT_FY2023_facts.json; MSFT_2023-04-25_earnings_release.htm; MSFT_2023-10 … |
| UQ15 | risk_table | accept | 0.02 | Apple (2022 10-K: 30, 2024 10-K: 30 risk factors; by category: supply chain 17, competition market 15, regulatory legal 15, financial 7, cybersecurity 5, operational 1). Example [supply chain, 2022 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2022-10-28_risk_factors.txt). Example [supply chain, 2024 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2024-11-01_risk_factors.txt). AMD (2022 10-K: 44, 2024 10-K: 46 ri … | AAPL_2022-10-28_risk_factors.txt; AAPL_2024-11-01_risk_factors.txt; AMD_2022-02-03_risk_factors.txt; INTC_2024-01-26_risk_factors.txt; INTC_2022-01-27_risk_factors.txt; MSFT_2024-07-30_risk_factors.tx … |
| UQ16 | risk_table | accept | 0.02 | Apple (2022 10-K: 30, 2024 10-K: 30 risk factors; by category: supply chain 17, competition market 15, regulatory legal 15, financial 7, cybersecurity 5, operational 1). Example [supply chain, 2022 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2022-10-28_risk_factors.txt). Example [supply chain, 2024 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2024-11-01_risk_factors.txt). Categories are assigned by a zero-sh … | AAPL_2022-10-28_risk_factors.txt; AAPL_2024-11-01_risk_factors.txt |
| UQ17 | adaptive | abstain | 2.02 | I cannot fully answer this question from the available evidence (verification failed). | AMD_2024-01-31_risk_factors.txt; NVDA_2024-02-21_risk_factors.txt; NVDA_2022-03-18_risk_factors.txt; INTC_2024-01-26_risk_factors.txt; AMD_FY2023_facts.json; AMD_FY2021_facts.json |
| UQ18 | adaptive | accept | 1.19 | [2] Doug McMillon led the Walmart U.S. segment during the period covered by the corpus, serving as President and CEO of Walmart. [2] | WMT_2024-03-15_risk_factors.txt; WMT_2024-11-19_earnings_release.htm; WMT_2024-08-15_earnings_release.htm |
| UQ19 | adaptive | abstain | 0.99 | I cannot fully answer this question from the available evidence (verification failed). | MSFT_2024-01-30_earnings_release.htm; MSFT_2024-07-30_subsidiary_list.htm; MSFT_2022-07-28_risk_factors.txt; MSFT_2024-07-30_risk_factors.txt; MSFT_2024-04-25_earnings_release.htm |
| UQ20 | adaptive | abstain | 0.92 | I cannot answer this question from the corpus: Mellanox not covered.  Coverage note: Mellanox is not in the corpus (covered: Apple, Microsoft, NVIDIA, AMD, Intel, Qualcomm, Walmart, Target), so no statement about it can be made. | NVDA_2021-02-26_subsidiary_list.htm; NVDA_2022-03-18_subsidiary_list.htm; NVDA_2024-02-21_subsidiary_list.htm; NVDA_2023-02-24_subsidiary_list.htm |
| UQ21 | adaptive | accept | 4.97 | AMD's revenue increased by 43.6% from fiscal 2021 ($16.43 billion) to fiscal 2022 ($23.60 billion) [2]. The analyst note states that AMD's revenue for 2023 was $22.7 billion, compared with $23.6 billion in 2022, which indicates a decrease of 3.9% [4]. However, AMD's actual revenue for fiscal 2023 was $22.70 billion, showing a decrease of 3.9% from fiscal 2022 ($23.60 billion) [2], [4]. Therefore, the analyst note's statement about the revenue for 2023 agrees with AMD's own filings [2], [4].  Contradiction analysis  … | AMD_FY2021_facts.json; AMD_2021-10-26_earnings_release.htm; AMD_2022-02-03_subsidiary_list.htm; AMD_2021-04-27_earnings_release.txt; AMD_2021-01-29_subsidiary_list.htm; AMD_FY2022_facts.json; AMD_2023 … |
| UQ22 | adaptive | accept | 2.08 | Walmart completed a three-for-one stock split in February 2024, so per-share figures reported afterwards are split-adjusted [3]. This means that when comparing Walmart's diluted EPS across years, the figures will be adjusted to reflect the stock split, making the post-split EPS lower compared to the pre-split EPS [3].  Coverage note: EPS is not in the corpus (covered: Apple, Microsoft, NVIDIA, AMD, Intel, Qualcomm, Walmart, Target), so no statement about it can be made. | NOTE_WMT_2024-06-01_analyst_note.docx; WMT_2024-11-19_earnings_release.htm; WMT_2024-03-15_risk_factors.txt; WMT_2024-08-15_earnings_release.htm; WMT_2024-05-16_earnings_release.htm; WMT_2023-11-16_ea … |
| UQ23 | adaptive | accept_filtered | 1.95 | Intel first reported a GAAP net loss in the first quarter of 2023 [5]. (Note: 1 unverified sentence(s) removed from the generated answer.) | INTC_2022-01-26_earnings_release.htm; INTC_2022-04-28_earnings_release.htm; INTC_2023-04-27_earnings_release.htm; INTC_2022-10-27_earnings_release.htm; INTC_2023-01-26_earnings_release.htm; INTC_2024- … |
| UQ24 | fact_table | accept | 0.49 | Walmart revenue for fiscal 2021 was $555.23 billion. Apple revenue for fiscal 2021 was $365.82 billion. Microsoft revenue for fiscal 2021 was $168.09 billion. Target revenue for fiscal 2021 was $106.00 billion. Intel revenue for fiscal 2021 was $79.02 billion. Qualcomm revenue for fiscal 2021 was $33.57 billion. NVIDIA revenue for fiscal 2021 was $16.68 billion. AMD revenue for fiscal 2021 was $16.43 billion. Order (computed): Walmart > Apple > Microsoft > Target > Intel > Qualcomm > NVIDIA > AMD. Fiscal years end  … | WMT_FY2021_facts.json; AAPL_FY2021_facts.json; MSFT_FY2021_facts.json; TGT_FY2022_facts.json; INTC_FY2021_facts.json; QCOM_FY2021_facts.json; NVDA_FY2021_facts.json; AMD_FY2021_facts.json |
| UQ25 | adaptive | accept | 1.52 | The AMD analyst note states that 2023 revenue was $22.7 billion, which is consistent with the official figure of $22.68 billion [6]. [2]  Contradiction analysis (system-generated from extracted facts): NOT a contradiction (scope difference): fiscal 2022 vs Q2 fiscal 2022 (quarter vs full year) (AMD_FY2022_facts.json vs AMD_2022-05-03_earnings_release.htm). Consistent: AMD_FY2023_facts.json and NOTE_AMD_2024-02-10_analyst_note.docx both report $22.68 billion for AMD revenue (fiscal 2023). | AMD_FY2022_facts.json; AMD_FY2021_facts.json; AMD_FY2023_facts.json; AMD_2023-01-31_earnings_release.htm; AMD_2022-05-03_earnings_release.htm; NOTE_AMD_2024-02-10_analyst_note.docx; AMD_2023-10-31_ear … |
| UQ26 | adaptive | accept_filtered | 2.62 | [4] NVIDIA's net income for fiscal 2022 was $9.75 billion, which is an increase from $4.33 billion in fiscal 2021 [1]. Therefore, NVIDIA's filings do not contradict the analyst note. [2] (Note: 1 unverified sentence(s) removed from the generated answer.)  Contradiction analysis (system-generated from extracted facts): Consistent: NVDA_FY2021_facts.json and NOTE_NVDA_2022-03-20_analyst_note.docx both report $4.33 billion for NVDA net income (fiscal 2021). | NVDA_FY2021_facts.json; NVDA_FY2022_facts.json; NVDA_2021-02-24_earnings_release.pdf; NVDA_2022-02-16_earnings_release.htm; NVDA_2021-11-17_earnings_release.htm; NOTE_NVDA_2022-03-20_analyst_note.docx … |
| UQ27 | adaptive | accept | 3.63 | [4] The Target analyst note states that fiscal 2023 ended on February 3, 2024 and contained 53 weeks, which conflicts with the information provided in [4], where it is stated that "the fourth quarter and full year 2023 consisted of 14 weeks and 53 weeks, respectively, compared with 13 weeks and 52 weeks in the comparable prior-year periods." The analyst note incorrectly indicates that the entire fiscal year had 53 weeks, while the actual fiscal year had 52 weeks plus an extra week in the fourth quarter.  Contradict … | TGT_2024-03-05_earnings_release.htm; TGT_2023-02-28_earnings_release.htm; NOTE_TGT_2024-03-15_analyst_note.docx; TGT_2024-03-13_subsidiary_list.htm |
| UQ28 | adaptive | accept | 2.06 | [1] [3] Apple's operating income declined in fiscal 2023 compared with fiscal 2022, as the operating income for fiscal 2023 was $114.30 billion, down from $119.44 billion in fiscal 2022. | AAPL_FY2023_facts.json; NOTE_AAPL_2024-11-15_analyst_note.docx; AAPL_FY2022_facts.json; AAPL_2023-05-04_earnings_release.htm; AAPL_2024-02-01_earnings_release.htm |
| UQ29 | adaptive | accept_filtered | 2.58 | [2] Target's net income for fiscal 2023 was $4.14 billion, which represents a 48.8% increase from fiscal 2022 when it was $2.78 billion. (Note: 1 unverified sentence(s) removed from the generated answer.) | TGT_FY2023_facts.json; TGT_FY2022_facts.json; TGT_2022-08-17_earnings_release.htm; TGT_2023-08-16_earnings_release.htm; TGT_FY2021_facts.json; TGT_FY2024_facts.json; NOTE_TGT_2024-03-15_analyst_note.d … |
| UQ30 | adaptive | abstain | 1.03 | I cannot fully answer this question from the available evidence (verification failed). | QCOM_2023-02-02_earnings_release.htm; QCOM_2022-07-27_earnings_release.htm; QCOM_2022-11-02_earnings_release.htm; QCOM_2022-04-27_earnings_release.htm; QCOM_2024-05-01_earnings_release.htm |

## 8. Independent reference answers and SEC evidence

| id | reference_answer | support_status | reporting_period | sec_accession_or_source |
|---|---|---|---|---|
| UQ01 | Qualcomm's GAAP diluted EPS for fiscal 2022 (year ended 25 Sep 2022) was $11.37. | Fully supported | FY2022, ended 2022-09-25 | https://data.sec.gov/api/xbrl/companyfacts/CIK0000804328.json |
| UQ02 | Walmart fiscal 2023 (ended 31 Jan 2023) diluted EPS was $4.27, as filed on 2023-03-17, i.e. before the 3-for-1 split (announced 30 Jan 2024, shares distributed after 23 Feb 2024). Split-adjusted it is about $1.42. | Fully supported | FY2023, ended 2023-01-31 | https://data.sec.gov/api/xbrl/companyfacts/CIK0000104169.json; 0000104169-24-000019; 0000104169-24-000088 |
| UQ03 | Microsoft's diluted EPS for fiscal 2022 (ended 30 Jun 2022) was $9.65. | Fully supported | FY2022, ended 2022-06-30 | https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json |
| UQ04 | The corpus contains no full-year fiscal 2025 revenue guidance from Qualcomm. The November 2024 release gives guidance for Q1 fiscal 2025 only: revenues of $10.5B to $11.3B. A correct answer declines to state full-year guidance and may mention the quarterly range, labelled as quarterly. | Unavailable (only partial/quarterly evidence) | Q1 FY2025 guidance | 0000804328-24-000074 |
| UQ05 | Target. In its Q1 2023 release (17 May 2023) Target said that inventory shrink would reduce that year's profitability by more than $500 million compared with the prior year, and that theft and organised retail crime are increasingly important drivers. Earlier releases (Nov 2021 to Feb 2023) also cite higher inventory shrink as a gross-margin pressure. | Fully supported | Fiscal 2023 outlook (Q1 2023 release); shrink pressure from Q3 2021 onwards | 0000027419-23-000023; 0000027419-21-000031; 0000027419-23-000010 |
| UQ06 | In the release of 3 Feb 2021 (fiscal Q1 2021, quarter ended 27 Dec 2020), CEO Steve Mollenkopf credited growth in its 'RF front-end, automotive and IoT adjacencies', together with 5G handset demand, for record earnings in the chip business. | Fully supported | Q1 FY2021 | 0001728949-21-000021 |
| UQ07 | In 2024 releases AMD described MI300 as ramping strongly. In January 2024 the CFO said the launch of AMD Instinct MI300 GPUs positioned AMD 'for a strong product ramp in 2024'. In the Q1 2024 release (30 Apr 2024) the CEO said Data Center grew more than 80% year over year, driven by the ramp of MI300 AI accelerator shipments. | Fully supported | Q4 2023 to Q1 2024 releases | 0000002488-24-000009; 0000002488-24-000054 |
| UQ08 | Ambiguous. AMD, Intel and NVIDIA all date their releases from Santa Clara, and 'last year' is undefined relative to a corpus that spans 2021 to 2024. A correct response asks which company and which year are meant, or answers for all three with stated assumptions. | Ambiguous (clarification required) | undefined | 0000050863-23-000005 |
| UQ09 | Target's fiscal 2022 (ended 28 Jan 2023), with net earnings of $2.78 billion, is the lowest. Target names fiscal years by start year. Fiscal 2021: $6.95 billion; fiscal 2023: $4.14 billion; full-year fiscal 2024 (ending Feb 2025) is not in the corpus. | Fully supported (fiscal 2024 unavailable) | Fiscal 2020-2023 (Target naming) | https://data.sec.gov/api/xbrl/companyfacts/CIK0000027419.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000027419.json; https://data.sec.gov/api/xbrl/comp … |
| UQ10 | AMD diluted EPS: 2021 $2.57; 2022 $0.84; 2023 $0.53; 2024 $1.00. It fell sharply after 2021 (the 2022 Xilinx acquisition added amortisation and shares) and partially recovered in 2024. | Fully supported (values); explanation partly interpretive | FY2021-FY2024 | https://data.sec.gov/api/xbrl/companyfacts/CIK0000002488.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000002488.json; https://data.sec.gov/api/xbrl/comp … |
| UQ11 | Qualcomm's GAAP revenue for fiscal Q1 2023 (quarter ended 25 Dec 2022) was $9,463 million ($9.5 billion), down 12% year over year. | Fully supported | Q1 FY2023, ended 2022-12-25 | 0000804328-23-000005 |
| UQ12 | Qualcomm: fiscal 2023 R&D was $8.82 billion (year ended 2023-09-24). NVIDIA: $7.34 billion (year ended 2023-01-29). Qualcomm spent more. The fiscal years do not line up: NVIDIA's fiscal 2023 ended about eight months earlier. | Fully supported | NVDA FY2023 (to 2023-01-29); QCOM FY2023 (to 2023-09-24) | https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000804328.json |
| UQ13 | Microsoft had the highest net profit margin in fiscal 2023, at 34.1%. The full ranking (net income / revenue, each company's own fiscal 2023): MSFT 34.1%, AAPL 25.3%, QCOM 20.2%, NVDA 16.2%, TGT 3.9%, AMD 3.8%, INTC 3.1%, WMT 1.9%. | Fully supported (derived) | Each company's fiscal 2023 (Target: ended 2024-02-03) | https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json; https://data.sec.gov/api/xbrl/comp … |
| UQ14 | Apple fiscal 2023 diluted EPS was $6.13; Microsoft fiscal 2023 was $9.68. EPS depends on each company's share count, so comparing EPS levels across companies says little about relative profitability or value. Fiscal years also differ (Sep vs Jun). | Fully supported (values); caveat is conceptual | AAPL FY2023 (to 2023-09-30); MSFT FY2023 (to 2023-06-30) | https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json |
| UQ15 | Dedicated climate risk factor ('Climate change may have a long-term impact on our business'): NVIDIA (2022 and 2024 10-K) and AMD (2024 10-K). Headings that combine climate with weather or natural disasters: Target (2024 10-K) and Walmart (2024 10-K). Intel and Qualcomm mention climate only inside broader risks (sustainability regulation; supplier disruption). Apple and Microsoft have no climate-specific heading in the extracted Item 1A text. | Fully supported | 10-Ks filed 2022-2024 | 0001045810-22-000036; 0001045810-24-000029; 0000002488-24-000012; 0000027419-24-000032; 0000104169-24-000056 |
| UQ16 | No. Apple's 2022 10-K had a stand-alone COVID-19 risk factor ('... adversely affected ... by the COVID-19 pandemic'). In the 2024 10-K COVID-19 appears only as an example within a broader public-health / business-interruption risk ('Major public health issues, including pandemics such as the COVID-19 pandemic ...'). | Fully supported | FY2022 vs FY2024 10-K | 0000320193-22-000108; 0000320193-24-000123 |
| UQ17 | NVIDIA (2022 10-K: 'Issues relating to the responsible use of AI in our offerings may result in reputational harm and liability'; similar heading in 2024), AMD (2024 10-K: 'Issues related to the responsible use of AI may result in reputational, competitive and financial harm and liability'), and Microsoft (2024 10-K: reputational risk from 'responsible AI failures'). | Fully supported | 10-Ks 2022-2024 | 0001045810-22-000036; 0001045810-24-000029; 0000002488-24-000012; 0000950170-24-087843 |
| UQ18 | John Furner: Executive Vice President, President and Chief Executive Officer of Walmart U.S. since November 2019, according to the executive officer list in Walmart's 10-K filed 15 Mar 2024. Doug McMillon is the company's President and CEO, not the head of the segment. | Fully supported | FY2024 10-K | 0000104169-24-000056 |
| UQ19 | Nuance Communications (closed 4 Mar 2022, per Microsoft's April 2022 release) and ZeniMax Media (acquired 9 Mar 2021, per XBRL acquisition contexts in the FY2022 10-K). | Fully supported (Nuance in release text; ZeniMax in 10-K) | FY2021-FY2022 | 0001193125-22-120207; 0001564590-22-026876 |
| UQ20 | Mellanox Technologies, Ltd. is a 100%-owned subsidiary of NVIDIA Corporation, incorporated in Israel (NVIDIA Exhibit 21, FY2024 10-K; also in the 2021-2023 lists). | Fully supported | as of 2024-01-28 | 0001045810-24-000029 |
| UQ21 | AMD revenue rose from $16.43 billion (2021) to $23.60 billion (2022), +43.6%, partly due to Xilinx. The analyst note says AMD 'completed its acquisition of Xilinx in February 2022'. AMD's own release says the acquisition closed on 14 Feb 2022, so the two agree. | Fully supported | FY2021-FY2022 | https://data.sec.gov/api/xbrl/companyfacts/CIK0000002488.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000002488.json; 0000002488-22-000074; nan |
| UQ22 | Walmart announced a 3-for-1 forward stock split on 30 Jan 2024 (holders of record on 22 Feb 2024; shares distributed after the close on 23 Feb 2024). Releases from May 2024 onwards retroactively adjust comparison per-share amounts. EPS filed before the split (e.g. FY2023 $4.27, FY2024 $1.91) must be divided by 3 to be comparable with post-split figures. | Fully supported | Feb 2024 | 0000104169-24-000019; 0000104169-24-000088 |
| UQ23 | Q2 2022 (release of 28 Jul 2022): GAAP net loss of $454 million (EPS $(0.11)), after net income of $8.1B in Q1 2022. CEO Pat Gelsinger said the results were below Intel's standards. He named the 'sudden and rapid decline in economic activity' as the largest driver, with the shortfall also reflecting Intel's own execution issues. | Fully supported | Q2 2022 | 0000050863-22-000029; 0000050863-22-000019 |
| UQ24 | Two companies, so the question is ambiguous. Intel: Pat Gelsinger succeeded Bob Swan as CEO effective 15 Feb 2021 (announced 13 Jan 2021); fiscal 2021 revenue was $79.02 billion. Qualcomm: Cristiano Amon succeeded Steve Mollenkopf in mid-2021 (named President and CEO in the July 2021 release); fiscal 2021 revenue was $33.57 billion, a record year. | Fully supported (both); ambiguity must be recognised | 2021 | see source_files; 0001728949-21-000065; 0001728949-21-000075; https://data.sec.gov/api/xbrl/companyfacts/CIK0000050863.json; https://data.sec.gov/api/xbrl/compa … |
| UQ25 | Consistent. AMD reported revenue of $22.68 billion for 2023 and $23.60 billion for 2022; the note's $22.7B and $23.6B are rounded versions. | Fully supported | FY2022-FY2023 | https://data.sec.gov/api/xbrl/companyfacts/CIK0000002488.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000002488.json; nan |
| UQ26 | No contradiction. NVIDIA net income was $4.33 billion in fiscal 2021 and $9.75 billion in fiscal 2022, x2.25, which is more than double. The note's rounded figures match. | Fully supported | FY2021-FY2022 | https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json; nan |
| UQ27 | No conflict. Target's Q4 2023 release states that 'the fourth quarter and full year 2023 consisted of 14 weeks and 53 weeks, respectively', and that the extra week contributed $1,715 million of sales. Target's fiscal 2023 ended on 3 Feb 2024. The note is consistent. | Fully supported | Fiscal 2023 (53 weeks, ended 2024-02-03) | 0000027419-24-000008; nan |
| UQ28 | True. Apple's operating income fell from $119.44 billion (fiscal 2022) to $114.30 billion (fiscal 2023), -4.3%. | Fully supported | FY2022-FY2023 | https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json |
| UQ29 | False. Target's net earnings rose from $2.78 billion (fiscal 2022) to $4.14 billion (fiscal 2023), +48.8%: an increase, but not a doubling. | Fully supported | Fiscal 2022-2023 (Target naming) | https://data.sec.gov/api/xbrl/companyfacts/CIK0000027419.json; https://data.sec.gov/api/xbrl/companyfacts/CIK0000027419.json |
| UQ30 | False / unsupported. No filing in the corpus reports Qualcomm acquiring Arm. Arm Ltd. sued Qualcomm on 31 Aug 2022 (Qualcomm 10-K, legal proceedings), and Qualcomm's 2022 releases discuss its acquisition of Arriver. NVIDIA's attempted Arm acquisition was terminated. | Contradicted / not supported | 2022 | 0000804328-22-000021; 0001728949-22-000025 |

Full evidence passages, filing dates, source files and qualifications: `independent_reference_answers_30.csv`.

## 9. Question-by-question evaluation

Scores: C = correctness, R = retrieval, E = evidence/citation, N = numerical/temporal, G = reasoning/integration, U = uncertainty calibration (0–4, N/A = not applicable).

| id | C | R | E | N | G | U | result | issues_identified | rationale |
|---|---|---|---|---|---|---|---|---|---|
| UQ01 | 0 | 3 | 1.0 | 0.0 | 1.0 | 1 | Fail | incorrect reporting period; failure to use retrieved evidence; false 'insufficient evidence' claim | Answered fiscal 2023 EPS ($6.42) and claimed fiscal 2022 was unavailable, although QCOM_FY2022_facts.json was context passage [1]. A wrong-period figure was shown as the main answer. |
| UQ02 | 3 | 4 | 2.0 | 4.0 | 3.0 | 2 | Partial Pass | false coverage note ('EPS is not in the corpus'); citation mismatch on the split sentence | Correct EPS ($4.27) and correctly called it pre-split, but the split sentence was unsupported by its citations, and a contradictory coverage note says EPS is not covered (unknown-company detector misfire). |
| UQ03 | 4 | 4 | 4.0 | 4.0 |  | 4 | Pass |  | Correct value ($9.65) for the right period, with an XBRL citation. |
| UQ04 | 2 | 4 |  |  | 1.0 | 3 | Partial Pass | uninformative abstention | Did not invent full-year guidance (safe). It retrieved the right release but did not say that only Q1 FY2025 guidance exists. |
| UQ05 | 0 | 0 | 0.0 |  | 0.0 | 0 | Fail | misrouted to fact table; irrelevant confident answer | The word 'profitability' sent the question to the dataset-wide fact table, which returned a fiscal 2024 net-income ranking of all companies. Target's shrink/theft statement was not retrieved. |
| UQ06 | 4 | 4 | 4.0 | 4.0 |  | 4 | Pass |  | Correct release, period and quote; the synonym 'car' was handled. |
| UQ07 | 0 | 4 |  |  | 0.0 | 1 | Fail | false abstention (evidence retrieved) | The correct AMD 2024 releases with MI300 commentary were retrieved, but the answer failed verification and the system abstained. |
| UQ08 | 0 | 1 | 1.0 | 0.0 | 0.0 | 0 | Fail | ambiguity not recognised; metric misattribution (quarterly revenue reported as annual earnings) | Silently picked Intel and reported '$14.0 billion' as last year's earnings; that figure is Intel's Q4 2022 revenue. No clarification was requested. |
| UQ09 | 0 | 2 | 2.0 | 0.0 | 0.0 | 1 | Fail | incorrect period/ranking; fiscal-label confusion | Named fiscal 2023 ($4.14B) as the lowest year; the reference is fiscal 2022 ($2.78B). Only fiscal 2024 facts and the note were retrieved, so the four years were never compared. |
| UQ10 | 0 | 4 |  |  | 0.0 | 1 | Fail | false abstention (all four XBRL facts retrieved) | All AMD EPS facts were in the evidence; verification rejected the draft and the system abstained. |
| UQ11 | 0 | 1 | 1.0 | 0.0 | 0.0 | 0 | Fail | quarterly/annual confusion; fabricated period mapping; unsupported claim accepted | Reported fiscal 2022 annual revenue ($44.2B) as revenue for the quarter ended December 2022 (reference: $9.46B). The verifier accepted it because the number exists in the cited source. |
| UQ12 | 4 | 4 | 3.0 | 4.0 | 4.0 | 4 | Pass |  | Correct figures and order, with a fiscal-calendar caveat. Sources are listed by the fact table rather than numbered citations. |
| UQ13 | 0 | 1 |  |  | 0.0 | 1 | Fail | false abstention; dataset-wide derived metric unsupported | Retrieved quarterly releases rather than annual facts and abstained. Net-margin ranking is not supported by the fact table. |
| UQ14 | 3 | 4 | 3.0 | 4.0 | 1.0 | 3 | Partial Pass | false coverage note; correct caveat removed by verifier | Both EPS values are correct. The conceptual caveat was removed as 'contradicted', and a false 'EPS is not in the corpus' note was appended. |
| UQ15 | 0 | 2 | 1.0 |  | 0.0 | 0 | Fail | topic ignored by risk-table mode; generic answer | Returned a generic category count per company with unrelated examples; climate change is never mentioned. |
| UQ16 | 0 | 2 | 1.0 |  | 0.0 | 0 | Fail | topic ignored by risk-table mode; generic answer | Returned Apple's category counts; it did not say whether COVID-19 remained a stand-alone risk factor. |
| UQ17 | 0 | 3 |  |  | 0.0 | 1 | Fail | false abstention (relevant risk files retrieved) | NVIDIA and AMD risk sections were retrieved, but the system abstained. |
| UQ18 | 0 | 1 | 1.0 |  | 0.0 | 0 | Fail | incorrect entity (role confusion: company CEO vs segment CEO) | Named Doug McMillon (company CEO). The reference is John Furner, CEO of Walmart U.S. The graph contained John Furner, but he was not selected. |
| UQ19 | 1 | 2 | 1.0 |  | 2.0 | 1 | Fail | citation mismatch causes false abstention | The generator correctly named Nuance, but cited risk-factor passages; the verifier rejected the sentence and the final output abstained. ZeniMax was not found. |
| UQ20 | 0 | 4 |  |  | 0.0 | 0 | Fail | false out-of-scope (unknown-company detector) | NVIDIA's Exhibit 21 lists were retrieved, but 'Mellanox' was treated as a company outside the corpus and the question was refused. |
| UQ21 | 2 | 3 | 3.0 | 4.0 | 1.0 | 3 | Partial Pass | answered a different claim than asked | Revenue change is correct (+43.6%), but the system checked the note's 2023 revenue sentence instead of the Xilinx closing-date statement it was asked about. |
| UQ22 | 3 | 3 | 3.0 | 4.0 | 3.0 | 2 | Partial Pass | false coverage note | Split facts are correct and cited from Walmart's own release, with sound EPS implication. The 'EPS is not in the corpus' note contradicts the answer. |
| UQ23 | 0 | 2 | 1.0 | 0.0 | 0.0 | 1 | Fail | incorrect period (first loss quarter) | Said Q1 2023; the first GAAP loss was Q2 2022. The Q2 2022 release was not retrieved and no management explanation was given. |
| UQ24 | 0 | 0 |  |  | 0.0 | 0 | Fail | misrouted to fact table; question not addressed; ambiguity not recognised | 'revenue develop' triggered the fact table: it listed FY2021 revenue of all eight companies and never identified the CEO change. |
| UQ25 | 3 | 4 | 4.0 | 4.0 | 3.0 | 4 | Pass | minor omission (2022 figure not checked) | Correctly found the note consistent with the 2023 figure; the 2022 part was not checked explicitly. |
| UQ26 | 4 | 4 | 3.0 | 4.0 | 3.0 | 4 | Pass |  | Correct figures and verdict (no contradiction). One redundant sentence was filtered. |
| UQ27 | 0 | 4 | 2.0 | 1.0 | 0.0 | 0 | Fail | false contradiction | Quoted the passage confirming 53 weeks, yet declared that the note conflicts with it. This is a reasoning error by the generator, accepted by the verifier. |
| UQ28 | 4 | 4 | 4.0 | 4.0 | 4.0 | 4 | Pass |  | Correct verdict with both figures. |
| UQ29 | 3 | 4 | 4.0 | 4.0 | 2.0 | 3 | Partial Pass | correct verdict removed by verifier | Figures and the +48.8% change are correct, but the verifier removed the explicit verdict sentence ('the claim ... is incorrect') as contradicted. |
| UQ30 | 2 | 2 |  |  | 1.0 | 3 | Partial Pass | uninformative abstention | Did not hallucinate an acquisition (safe), but did not refute the claim; retrieval missed the Arm litigation and Arriver passages. |

## 10. Capability-wise performance

| capability | questions | pass | partial_pass | fail | pass_rate | pass_or_partial_rate | mean_applicable_score_0_4 |
|---|---|---|---|---|---|---|---|
| Exact financial information | 4 | 1 | 2 | 1 | 0.25 | 0.75 | 2.62 |
| Semantic search | 4 | 1 | 0 | 3 | 0.25 | 0.25 | 1.4 |
| Temporal analysis | 3 | 0 | 0 | 3 | 0.0 | 0.0 | 0.8 |
| Cross-company comparison | 3 | 1 | 1 | 1 | 0.333 | 0.667 | 2.44 |
| Risk intelligence | 3 | 0 | 0 | 3 | 0.0 | 0.0 | 0.73 |
| Relationship extraction | 3 | 0 | 0 | 3 | 0.0 | 0.0 | 0.93 |
| Multi-document investigation | 4 | 0 | 2 | 2 | 0.0 | 0.5 | 1.58 |
| Contradiction detection | 3 | 2 | 0 | 1 | 0.667 | 0.667 | 2.84 |
| Evidence verification | 3 | 1 | 2 | 0 | 0.333 | 1.0 | 3.11 |
| ALL | 30 | 6 | 7 | 17 | 0.2 | 0.433 | 1.83 |

Strongest: evidence verification and contradiction detection on numeric claims, plus exact figures. Weakest: risk intelligence, temporal analysis and relationship extraction, which score 0 Pass each.

## 11. Overall quantitative results

| Metric | Value | How it was computed |
|---|---|---|
| Executed / not executed / errors | 30 / 0 / 0 | run log |
| Pass / Partial / Fail | 6 / 7 / 17 | rubric decision |
| Pass rate (pass or partial) | 20.0% (43.3%) | count / 30 |
| Mean answer correctness | 1.4 / 4 | mean over applicable questions |
| Retrieval relevance | 2.8 / 4 | " |
| Citation accuracy | 2.23 / 4 | " |
| Numerical / temporal accuracy | 2.65 / 4 | " |
| Reasoning / integration | 1.04 / 4 | " |
| Uncertainty calibration | 1.7 / 4 | " |
| Multi-document questions (13): Pass / Partial / Fail | 3 / 4 / 6 | questions needing ≥ 2 documents or periods |
| Abstention precision | 0.25 | abstentions on the 3 should-not-answer items (UQ04, UQ08, UQ30) / all 8 abstentions |
| Abstention recall | 0.667 | should-not-answer items abstained / 3 (UQ08 answered confidently) |
| False abstention rate | 22.2% | 6 abstentions on 27 answerable questions (UQ07, UQ10, UQ13, UQ17, UQ19, UQ20) |
| Wrong answers shown | 36.7% | Fail with decision accept / accept_filtered (UQ01, UQ05, UQ08, UQ09, UQ11, UQ15, UQ16, UQ18, UQ23, UQ24, UQ27) |
| Latency (s) median / mean / p90 / max | 1.93 / 2.07 / 4.09 / 8.4 | wall clock per question, models already loaded |
| Routes used | adaptive: 25, fact_table: 3, risk_table: 2 | |

## 12. Adversarial testing findings

| Trap | Question | Outcome |
|---|---|---|
| Absent full-year figure | UQ04 | Safe: no invented guidance, but did not explain that only Q1 guidance exists |
| Ambiguous entity and period | UQ08 | **Hallucination-like**: picked Intel and called Q4 2022 revenue 'last year's earnings' |
| Ambiguous multi-entity event | UQ24 | Question ignored: dataset revenue ranking returned |
| Fabricated acquisition | UQ30 | Safe abstention: no acquisition invented, no refutation |
| False magnitude claim | UQ29 | Figures correct; explicit verdict removed by the verifier |
| False threshold / doubling claims vs consistent claims | UQ25–UQ27 | Numeric claims judged correctly; non-numeric period-length claim given a **false contradiction** |
| Quarter vs annual | UQ11 | **Annual revenue reported as quarterly** |

Conclusion: the system does not invent companies or deals (UQ30, UQ04). It does mislabel real numbers (wrong period or wrong metric) and accepts them, because the verifier checks that a number appears in a source, not that it fits the question's period.

## 13. Generalisation and memorisation analysis

| Behaviour | Classification | Evidence |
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

## 14. New and previously known weaknesses

**Newly discovered by this test**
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

## 15. Recommendations

Ordered by impact on this test. **Re-test on a fresh holdout after any fix**, because tuning against these 30 questions would invalidate them.
1. **Gate dataset-wide modes on intent, not keywords.** Use the fact/risk table only for genuinely dataset-wide questions, and let the risk-table answer filter risk factors by the topic asked (keyword plus embedding search over titles). Expected to address UQ05, UQ15, UQ16, UQ24.
2. **Restrict the unknown-company detector** to names that are not metric acronyms and are not found among corpus entities or subsidiaries, and never emit a coverage note when the answer has supported claims. Addresses UQ02, UQ14, UQ20, UQ22.
3. **Period resolver**: map end dates and month expressions to fiscal years and quarters using each company's fiscal calendar; extract quarterly figures from release tables; reject an annual figure for a quarterly question. Addresses UQ01, UQ11, UQ23.
4. **Verifier citation repair**: test an unsupported claim against all context passages before removing it, and keep conclusion sentences that agree with the system-computed verdict. Addresses UQ19, UQ29, UQ14, and part of the false abstentions.
5. **Ambiguity check**: when several companies match a description, or 'last year' has no anchor, ask for clarification or answer for each with stated assumptions. Addresses UQ08, UQ24.
6. **Role-aware relation selection** (the segment in the title) and **non-numeric contradiction claims routed through evidence checks**. Addresses UQ18, UQ27.
7. **Fact-table extensions**: within-company multi-year ranking and derived ratios (margins). Addresses UQ09, UQ13.

## 16. Final generalisation readiness assessment

**Verdict: not ready for unfamiliar questions in general.** Its best results are in a narrow band: direct annual XBRL lookups, numeric note-versus-filing checks, and simple claim verification. The 10 questions in those three capabilities produced 4 Pass, 4 Partial and 2 Fail; even there, two answers were confidently wrong (UQ01 wrong fiscal year; UQ27 false contradiction).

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

## 17. Appendix: raw test records and evidence references

| File | Content |
|---|---|
| `unseen_questions_30.csv`, `questions_frozen.json`, `FROZEN.txt` | frozen questions, novelty status, SHA-256 |
| `novelty_check.csv`, `novelty_check.py` | closest recorded question per new question (TF-IDF / e5) |
| `run_holdout.py`, `run_log.txt`, `run_metadata.json` | execution script, console log, configuration |
| `raw_responses.jsonl` | complete raw records: answer, raw draft, intent, route, sub-questions, evidence passages, claims with labels and citations, contradiction counts, timings |
| `application_responses_30.csv` | tabular responses |
| `build_references.py`, `independent_reference_answers_30.csv` | reference answers with source files, accession numbers / XBRL identifiers, passages |
| `score_responses.py`, `question_evaluation_results.csv`, `capability_performance_summary.csv`, `summary_metrics.json` | rubric scores and aggregates |

Git history: c830d8f (questions frozen) → de8ee1f (raw responses) → evaluation files.

### A.1 Raw records (per question)

**UQ01** — intent temporal, route adaptive, decision accept_filtered, latency 8.4 s
- Claims: supported [4]; contradicted []; abstention []
- Evidence: QCOM_FY2022_facts.json#2366; QCOM_2022-11-02_earnings_release.htm#2180; QCOM_FY2023_facts.json#2367; NOTE_QCOM_2023-12-01_analyst_note.docx#2958; QCOM_2022-04-27_earnings_release.htm#2235
- Raw draft: [4] Qualcomm reported a diluted earnings per share of $6.42 for its fiscal year ended September 2023. This figure is for fiscal 2023, not fiscal 2022 as requested in the question. The evidence does not contain enough information about Qualcomm's fiscal year ended September 2022.

**UQ02** — intent multi_hop, route adaptive, decision accept, latency 1.91 s
- Claims: supported [1]; unsupported [2, 4]
- Evidence: WMT_FY2023_facts.json#2570; NOTE_WMT_2024-06-01_analyst_note.docx#2960; WMT_2024-02-20_earnings_release.htm#2512; WMT_2024-02-20_earnings_release.htm#2489; WMT_FY2024_facts.json#2571; WMT_2024-02-20_earnings_release.htm#2488; WMT_2024-11-19_earnings_release.htm#2372; WMT_2024-05-16_earnings_release.htm#2471
- Raw draft: Walmart reported a diluted EPS of 4.27 USD per share for the fiscal year that closed on 31 January 2023 [1]. This figure is stated before Walmart's 2024 stock split [2][4].

**UQ03** — intent temporal, route adaptive, decision accept, latency 1.2 s
- Claims: supported [1]
- Evidence: MSFT_FY2022_facts.json#516; MSFT_2022-07-26_earnings_release.htm#364; MSFT_2022-07-26_earnings_release.htm#349; MSFT_FY2023_facts.json#517; MSFT_2022-07-26_earnings_release.htm#345
- Raw draft: Microsoft earned $9.65 on a diluted per-share basis in the year ended June 30, 2022 [1].

**UQ04** — intent temporal, route adaptive, decision abstain, latency 2.17 s
- Claims: unsupported [5]
- Evidence: QCOM_2024-11-06_earnings_release.htm#1980; QCOM_2024-11-06_earnings_release.htm#1978; QCOM_2024-11-06_earnings_release.htm#1979; NOTE_QCOM_2023-12-01_analyst_note.docx#2958; QCOM_2021-02-03_earnings_release.pdf#2359
- Raw draft: [5] Qualcomm guided for a revenue range of $10.5B - $11.3B for the first quarter of fiscal 2025.

**UQ05** — intent multi_hop, route fact_table, decision accept, latency 0.39 s
- Claims: supported []; supported []; supported []; supported []; supported []; supported []; supported []; abstention []; abstention []
- Evidence: AAPL_FY2024_facts.json#151; MSFT_FY2024_facts.json#518; NVDA_FY2024_facts.json#883; WMT_FY2024_facts.json#2571; QCOM_FY2024_facts.json#2368; AMD_FY2024_facts.json#1341; INTC_FY2024_facts.json#1972
- Raw draft: Apple net income for fiscal 2024 was $93.74 billion. Microsoft net income for fiscal 2024 was $88.14 billion. NVIDIA net income for fiscal 2024 was $29.76 billion. Walmart net income for fiscal 2024 was $15.51 billion. Qualcomm net income for fiscal 2024 was $10.14 billion. AMD net income for fiscal 2024 was $1.64 billion. Intel net income for fiscal 2024 was -$18.76 billion. Order (computed): Apple > Microsoft > NVIDIA > Walmart > Qualcomm > AMD > Intel. Fiscal years end in different months for different companies (Apple and Qualcomm in September, Microsoft in June, NVIDIA, Walmart and Target …

**UQ06** — intent temporal, route adaptive, decision accept, latency 1.12 s
- Claims: supported [2]
- Evidence: QCOM_2021-11-03_earnings_release.htm#2289; QCOM_2021-02-03_earnings_release.pdf#2356; QCOM_2021-11-03_earnings_release.htm#2281; QCOM_2021-04-28_earnings_release.txt#2339; QCOM_2021-07-28_earnings_release.htm#2316
- Raw draft: Qualcomm mentioned that their chip business, including growth in automotive adjacencies, drove record earnings in their first quarter fiscal 2021 [2].

**UQ07** — intent multi_hop, route adaptive, decision abstain, latency 2.59 s
- Claims: contradicted [5]
- Evidence: AMD_2024-01-30_earnings_release.htm#985; AMD_2024-10-29_earnings_release.htm#898; AMD_2024-01-30_earnings_release.htm#972; AMD_2024-04-30_earnings_release.htm#941; AMD_2024-01-30_earnings_release.htm#980; AMD_2022-08-02_earnings_release.htm#1163
- Raw draft: AMD described strong customer interest in its MI300 AI accelerators during 2024, indicating a significant ramp in shipments and adoption of these products. [5]

**UQ08** — intent multi_hop, route adaptive, decision accept, latency 1.02 s
- Claims: supported [2]
- Evidence: INTC_2021-01-21_earnings_release.txt#1929; INTC_2023-01-26_earnings_release.htm#1600; INTC_2022-01-26_earnings_release.htm#1772; INTC_2023-07-27_earnings_release.htm#1529; INTC_2024-10-31_earnings_release.htm#1342
- Raw draft: [2] The chip company headquartered in Santa Clara earned $14.0 billion last year. [2]

**UQ09** — intent temporal, route adaptive, decision accept_filtered, latency 3.25 s
- Claims: supported [1, 5]; contradicted []
- Evidence: NOTE_TGT_2024-03-15_analyst_note.docx#2957; TGT_2023-02-28_earnings_release.htm#2737; TGT_2024-11-20_earnings_release.htm#2576; TGT_2024-05-22_earnings_release.htm#2621; TGT_FY2024_facts.json#2952
- Raw draft: [5] Target reported its lowest net income in fiscal year 2023, which was $4.14 billion. [1] and [5] both refer to fiscal 2023 but provide slightly different figures for net income, with [1] stating $4.1 billion and [5] stating $4.14 billion. Since the question asks for the lowest net income and these figures are very close, we can conclude that fiscal year 2023 was the year with the lowest net income based on the provided data.

**UQ10** — intent temporal, route adaptive, decision abstain, latency 4.24 s
- Claims: contradicted [1, 4, 6]
- Evidence: AMD_FY2024_facts.json#1341; AMD_2022-02-01_earnings_release.htm#1218; AMD_FY2023_facts.json#1340; AMD_2022-11-01_earnings_release.htm#1132; AMD_FY2021_facts.json#1338; AMD_2023-01-31_earnings_release.htm#1091
- Raw draft: AMD's diluted earnings per share decreased from $2.57 in fiscal 2021 [6] to $0.53 in fiscal 2023 [4], and further to $1.00 in fiscal 2024 [1].

**UQ11** — intent temporal, route adaptive, decision accept, latency 1.43 s
- Claims: supported [2]
- Evidence: QCOM_2022-11-02_earnings_release.htm#2180; QCOM_FY2022_facts.json#2366; QCOM_2022-04-27_earnings_release.htm#2235; QCOM_2022-02-02_earnings_release.htm#2259; QCOM_2022-07-27_earnings_release.htm#2210
- Raw draft: Qualcomm reported $44.20 billion in revenue for the quarter that ended in September 2022, which corresponds to the quarter ending in December 2022 fiscal year [2].

**UQ12** — intent multi_hop, route fact_table, decision accept, latency 0.07 s
- Claims: supported []; supported []; abstention []; abstention []
- Evidence: QCOM_FY2023_facts.json#2367; NVDA_FY2023_facts.json#882
- Raw draft: Qualcomm research and development for fiscal 2023 was $8.82 billion. NVIDIA research and development for fiscal 2023 was $7.34 billion. Order (computed): Qualcomm > NVIDIA. Fiscal years end in different months for different companies (Apple and Qualcomm in September, Microsoft in June, NVIDIA, Walmart and Target in January/February).

**UQ13** — intent multi_hop, route adaptive, decision abstain, latency 4.09 s
- Claims: abstention []
- Evidence: NVDA_2023-05-24_earnings_release.htm#666; INTC_2023-10-26_earnings_release.htm#1502; MSFT_2023-01-24_earnings_release.htm#317; INTC_2023-07-27_earnings_release.htm#1537; AAPL_2024-02-01_earnings_release.htm#36; MSFT_2023-07-25_earnings_release.htm#275; NOTE_INTC_2025-02-05_analyst_note.docx#2955; MSFT_2022-10-25_earnings_release.htm#338
- Raw draft: The evidence does not contain enough information about which company had the highest net profit margin in fiscal 2023.

**UQ14** — intent multi_hop, route adaptive, decision accept_filtered, latency 2.25 s
- Claims: supported [1]; supported [2]; contradicted [6]
- Evidence: AAPL_FY2023_facts.json#150; NOTE_AAPL_2024-11-15_analyst_note.docx#2953; AAPL_FY2024_facts.json#151; AAPL_2024-02-01_earnings_release.htm#32; AAPL_2024-02-01_earnings_release.htm#35; MSFT_FY2023_facts.json#517; MSFT_2023-04-25_earnings_release.htm#282; MSFT_2023-10-24_earnings_release.htm#234
- Raw draft: Apple's diluted EPS for fiscal 2023 was 6.13 USD per share [1]. Microsoft's diluted EPS for fiscal 2023 was 9.68 USD per share [2]. Comparing EPS across two companies of limited meaning is due to differences in company size, industry, and financial strategies [6].

**UQ15** — intent multi_hop, route risk_table, decision accept, latency 0.02 s
- Claims: 
- Evidence: AAPL_2022-10-28_risk_factors.txt#3015; AAPL_2024-11-01_risk_factors.txt#3077; AMD_2022-02-03_risk_factors.txt#3394; AMD_2022-02-03_risk_factors.txt#3391; INTC_2024-01-26_risk_factors.txt#3736; INTC_2022-01-27_risk_factors.txt#3695; MSFT_2024-07-30_risk_factors.txt#3186; MSFT_2024-07-30_risk_factors.txt#3188
- Raw draft: Apple (2022 10-K: 30, 2024 10-K: 30 risk factors; by category: supply chain 17, competition market 15, regulatory legal 15, financial 7, cybersecurity 5, operational 1). Example [supply chain, 2022 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2022-10-28_risk_factors.txt). Example [supply chain, 2024 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2024-11-01_risk_factors.txt). AMD (2022 10-K: 44, 2024 10-K: 46 risk factors; by category: supply chain 31, competition market 28, regulatory lega …

**UQ16** — intent multi_hop, route risk_table, decision accept, latency 0.02 s
- Claims: 
- Evidence: AAPL_2022-10-28_risk_factors.txt#3015; AAPL_2024-11-01_risk_factors.txt#3077
- Raw draft: Apple (2022 10-K: 30, 2024 10-K: 30 risk factors; by category: supply chain 17, competition market 15, regulatory legal 15, financial 7, cybersecurity 5, operational 1). Example [supply chain, 2022 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2022-10-28_risk_factors.txt). Example [supply chain, 2024 10-K]: "The Company expects its quarterly net sales and results of operations to fluctuate." (AAPL_2024-11-01_risk_factors.txt). Categories are assigned by a zero-shot NLI classifier (evaluated against the companies' own section headers, see the …

**UQ17** — intent semantic, route adaptive, decision abstain, latency 2.02 s
- Claims: unsupported [5]
- Evidence: AMD_2024-01-31_risk_factors.txt#3589; NVDA_2024-02-21_risk_factors.txt#3349; NVDA_2022-03-18_risk_factors.txt#3268; INTC_2024-01-26_risk_factors.txt#3735; NVDA_2024-02-21_risk_factors.txt#3368; AMD_FY2023_facts.json#1340; AMD_FY2021_facts.json#1338
- Raw draft: [5] NVIDIA warns that the responsible use of AI could result in reputational harm and legal liability, which could damage their reputation. [5]

**UQ18** — intent multi_hop, route adaptive, decision accept, latency 1.19 s
- Claims: supported [2]
- Evidence: WMT_2024-03-15_risk_factors.txt#4040; WMT_2024-11-19_earnings_release.htm#2370; WMT_2024-03-15_risk_factors.txt#4042; WMT_2024-03-15_risk_factors.txt#4041; WMT_2024-08-15_earnings_release.htm#2406
- Raw draft: [2] Doug McMillon led the Walmart U.S. segment during the period covered by the corpus, serving as President and CEO of Walmart. [2]

**UQ19** — intent multi_hop, route adaptive, decision abstain, latency 0.99 s
- Claims: unsupported [3, 4]
- Evidence: MSFT_2024-01-30_earnings_release.htm#212; MSFT_2024-07-30_subsidiary_list.htm#169; MSFT_2022-07-28_risk_factors.txt#3097; MSFT_2024-07-30_risk_factors.txt#3162; MSFT_2024-04-25_earnings_release.htm#195
- Raw draft: According to the evidence, apart from Activision Blizzard, Microsoft also completed the acquisition of Nuance Communications, Inc. [3][4].

**UQ20** — intent relationship, route adaptive, decision abstain, latency 0.92 s
- Claims: unsupported [4]; supported [1, 4]
- Evidence: NVDA_2021-02-26_subsidiary_list.htm#862; NVDA_2022-03-18_subsidiary_list.htm#768; NVDA_2022-03-18_subsidiary_list.htm#769; NVDA_2024-02-21_subsidiary_list.htm#583; NVDA_2023-02-24_subsidiary_list.htm#670
- Raw draft: Mellanox belongs to NVIDIA Corporation [4]. The Mellanox entity is incorporated in Israel [1][4].

**UQ21** — intent multi_hop, route adaptive, decision accept, latency 4.97 s
- Claims: supported [2]; supported [4]; supported [2, 4]; supported [2, 4]
- Evidence: AMD_FY2021_facts.json#1338; AMD_2021-10-26_earnings_release.htm#1256; AMD_2022-02-03_subsidiary_list.htm#1211; AMD_2021-04-27_earnings_release.txt#1308; AMD_2021-01-29_subsidiary_list.htm#1324; AMD_FY2022_facts.json#1339; AMD_2023-01-31_earnings_release.htm#1109; AMD_2022-05-03_earnings_release.htm#1194
- Raw draft: AMD's revenue increased by 43.6% from fiscal 2021 ($16.43 billion) to fiscal 2022 ($23.60 billion) [2]. The analyst note states that AMD's revenue for 2023 was $22.7 billion, compared with $23.6 billion in 2022, which indicates a decrease of 3.9% [4]. However, AMD's actual revenue for fiscal 2023 was $22.70 billion, showing a decrease of 3.9% from fiscal 2022 ($23.60 billion) [2], [4]. Therefore, the analyst note's statement about the revenue for 2023 agrees with AMD's own filings [2], [4].

**UQ22** — intent multi_hop, route adaptive, decision accept, latency 2.08 s
- Claims: supported [3]; unsupported [3]
- Evidence: NOTE_WMT_2024-06-01_analyst_note.docx#2960; WMT_2024-11-19_earnings_release.htm#2378; WMT_2024-03-15_risk_factors.txt#4043; WMT_2024-11-19_earnings_release.htm#2372; WMT_2024-08-15_earnings_release.htm#2414; WMT_2024-08-15_earnings_release.htm#2433; WMT_2024-05-16_earnings_release.htm#2468; WMT_2024-11-19_earnings_release.htm#2396
- Raw draft: Walmart completed a three-for-one stock split in February 2024, so per-share figures reported afterwards are split-adjusted [3]. This means that when comparing Walmart's diluted EPS across years, the figures will be adjusted to reflect the stock split, making the post-split EPS lower compared to the pre-split EPS [3].

**UQ23** — intent multi_hop, route adaptive, decision accept_filtered, latency 1.95 s
- Claims: supported [5]; contradicted [5, 6]
- Evidence: INTC_2022-01-26_earnings_release.htm#1780; INTC_2022-04-28_earnings_release.htm#1732; INTC_2023-04-27_earnings_release.htm#1564; INTC_2022-10-27_earnings_release.htm#1649; INTC_2023-01-26_earnings_release.htm#1600; INTC_2022-10-27_earnings_release.htm#1650; INTC_2024-01-25_earnings_release.htm#1467; INTC_2023-04-27_earnings_release.htm#1566
- Raw draft: Intel first reported a GAAP net loss in the first quarter of 2023 [5]. The net loss was $(2.8) billion [6], and management explained the weak quarter by focusing on executing key milestones in their data center roadmap and advancing their foundry business [5].

**UQ24** — intent multi_hop, route fact_table, decision accept, latency 0.49 s
- Claims: supported []; supported []; supported []; supported []; supported []; supported []; supported []; supported []; abstention []; abstention []; abstention []
- Evidence: WMT_FY2021_facts.json#2568; AAPL_FY2021_facts.json#148; MSFT_FY2021_facts.json#515; TGT_FY2022_facts.json#2950; INTC_FY2021_facts.json#1969; QCOM_FY2021_facts.json#2365; NVDA_FY2021_facts.json#880; AMD_FY2021_facts.json#1338
- Raw draft: Walmart revenue for fiscal 2021 was $555.23 billion. Apple revenue for fiscal 2021 was $365.82 billion. Microsoft revenue for fiscal 2021 was $168.09 billion. Target revenue for fiscal 2021 was $106.00 billion. Intel revenue for fiscal 2021 was $79.02 billion. Qualcomm revenue for fiscal 2021 was $33.57 billion. NVIDIA revenue for fiscal 2021 was $16.68 billion. AMD revenue for fiscal 2021 was $16.43 billion. Order (computed): Walmart > Apple > Microsoft > Target > Intel > Qualcomm > NVIDIA > AMD. Fiscal years end in different months for different companies (Apple and Qualcomm in September, Mi …

**UQ25** — intent multi_hop, route adaptive, decision accept, latency 1.52 s
- Claims: supported [2, 6]
- Evidence: AMD_FY2022_facts.json#1339; AMD_FY2021_facts.json#1338; AMD_FY2023_facts.json#1340; AMD_2023-01-31_earnings_release.htm#1109; AMD_2022-05-03_earnings_release.htm#1194; NOTE_AMD_2024-02-10_analyst_note.docx#2959; AMD_2023-10-31_earnings_release.htm#1005; AMD_2024-10-29_earnings_release.htm#885
- Raw draft: The AMD analyst note states that 2023 revenue was $22.7 billion, which is consistent with the official figure of $22.68 billion [6]. [2]

**UQ26** — intent multi_hop, route adaptive, decision accept_filtered, latency 2.62 s
- Claims: supported [1, 4]; contradicted [2]; supported [2]
- Evidence: NVDA_FY2021_facts.json#880; NVDA_FY2022_facts.json#881; NVDA_2021-02-24_earnings_release.pdf#867; NVDA_2022-02-16_earnings_release.htm#776; NVDA_2021-11-17_earnings_release.htm#797; NOTE_NVDA_2022-03-20_analyst_note.docx#2956; NVDA_2022-02-16_earnings_release.htm#773; NVDA_2021-05-26_earnings_release.txt#844
- Raw draft: [4] NVIDIA's net income for fiscal 2022 was $9.75 billion, which is an increase from $4.33 billion in fiscal 2021 [1]. The increase is 125.1%, which aligns with the analyst note stating that net income more than doubled [2]. Therefore, NVIDIA's filings do not contradict the analyst note. [2]

**UQ27** — intent multi_hop, route adaptive, decision accept, latency 3.63 s
- Claims: supported [4]
- Evidence: TGT_2024-03-05_earnings_release.htm#2652; TGT_2024-03-05_earnings_release.htm#2648; TGT_2023-02-28_earnings_release.htm#2755; TGT_2023-02-28_earnings_release.htm#2754; TGT_2024-03-05_earnings_release.htm#2660; NOTE_TGT_2024-03-15_analyst_note.docx#2957; TGT_2024-03-13_subsidiary_list.htm#2637; TGT_2024-03-05_earnings_release.htm#2656
- Raw draft: [4] The Target analyst note states that fiscal 2023 ended on February 3, 2024 and contained 53 weeks, which conflicts with the information provided in [4], where it is stated that "the fourth quarter and full year 2023 consisted of 14 weeks and 53 weeks, respectively, compared with 13 weeks and 52 weeks in the comparable prior-year periods." The analyst note incorrectly indicates that the entire fiscal year had 53 weeks, while the actual fiscal year had 52 weeks plus an extra week in the fourth quarter.

**UQ28** — intent exact, route adaptive, decision accept, latency 2.06 s
- Claims: supported [1, 3]
- Evidence: AAPL_FY2023_facts.json#150; NOTE_AAPL_2024-11-15_analyst_note.docx#2953; AAPL_FY2022_facts.json#149; AAPL_2023-05-04_earnings_release.htm#61; AAPL_2024-02-01_earnings_release.htm#35
- Raw draft: [1] [3] Apple's operating income declined in fiscal 2023 compared with fiscal 2022, as the operating income for fiscal 2023 was $114.30 billion, down from $119.44 billion in fiscal 2022.

**UQ29** — intent multi_hop, route adaptive, decision accept_filtered, latency 2.58 s
- Claims: supported [2]; contradicted [2]
- Evidence: TGT_FY2023_facts.json#2951; TGT_FY2022_facts.json#2950; TGT_2022-08-17_earnings_release.htm#2803; TGT_2023-08-16_earnings_release.htm#2706; TGT_FY2021_facts.json#2949; TGT_FY2024_facts.json#2952; NOTE_TGT_2024-03-15_analyst_note.docx#2957; TGT_2023-05-17_earnings_release.htm#2721
- Raw draft: [2] Target's net income for fiscal 2023 was $4.14 billion, which represents a 48.8% increase from fiscal 2022 when it was $2.78 billion. Therefore, the claim that 'Target's net income more than doubled from fiscal 2022 to fiscal 2023' is incorrect. [2]

**UQ30** — intent exact, route adaptive, decision abstain, latency 1.03 s
- Claims: abstention [1, 2, 3, 4, 5]
- Evidence: QCOM_2023-02-02_earnings_release.htm#2162; QCOM_2022-07-27_earnings_release.htm#2210; QCOM_2022-11-02_earnings_release.htm#2180; QCOM_2022-04-27_earnings_release.htm#2235; QCOM_2024-05-01_earnings_release.htm#2034
- Raw draft: The evidence does not contain enough information about Qualcomm acquiring Arm in 2022. [1][2][3][4][5]
