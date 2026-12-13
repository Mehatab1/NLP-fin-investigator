# Evaluation methodology: unseen-question generalisation test

## Purpose
Measure how the existing system, frozen at commit c830d8f, handles questions it was never developed, tuned or demonstrated on.

## Integrity sequence (all steps are in git history)
1. **Inventory**: the corpus manifest, XBRL files, risk sections, relation table and every recorded question bank were read.
2. **Question design**: 30 questions, distributed over the nine capabilities as the brief specified (4/4/3/3/3/3/4/3/3). The set includes direct, semantic, temporal, multi-step, relationship, ambiguous, adversarial and abstention items. Only corpus companies, periods and document types are used; unavailable parts are deliberate.
3. **Novelty check** (`novelty_check.py`): every question was compared with 1,446 recorded questions using TF-IDF (1–2-grams) cosine similarity and e5-small-v2 embedding cosine similarity. Pairs with embedding cosine ≥ 0.90 or TF-IDF cosine ≥ 0.60 were reviewed by hand. Five overlapping candidates were replaced, and related items are documented per question.
   - *Unseen*: no close match.
   - *Unseen\**: absent from all evaluation banks, but the same fact appears in an auto-generated intent-training template (labels only).
   - *Unverified* would have been used where novelty could not be checked; no question needed it.
4. **Freeze**: `unseen_questions_30.csv` plus `FROZEN.txt` (SHA-256 of the question texts), committed before execution (c830d8f).
5. **Execution** (`run_holdout.py`): the system is built exactly as in `app/streamlit_app.py`: `KnowledgeBase()` → `Retriever(kb, load_intent_classifier())` → `Investigator(retriever)`, then `investigate(question.strip(), strategy="adaptive")` (the app default).
   - Each question is submitted independently, in one process, with the same configuration throughout.
   - Only the question text is passed in; no answers, rubric or passages.
   - Recorded per question: final answer, raw draft, intent, route, sub-questions with strategies, evidence passages (file, chunk, score), the generator's context order, claims with verifier labels and citations, verification decision, contradiction counts, graph facts, latency and errors.
   - Raw records were committed (de8ee1f) before any reference work.
6. **References** (`build_references.py`): computed only from raw SEC files: XBRL company-facts JSON (tag, period end, filing date) and the original EX-99.1, EX-21 and 10-K text, with accession numbers parsed from the EDGAR URLs in `data/manifest.csv`.
   - No application module is imported.
   - Target's fiscal-year naming (start year) is applied.
   - Ambiguous or unavailable questions get a reference *behaviour* (clarify / decline) rather than a figure.
7. **Scoring** (`score_responses.py`): see the rubric below.

## Rubric
Six dimensions, each scored 0–4 (0 completely incorrect/absent; 1 major errors; 2 partially correct with material omissions; 3 mostly correct; 4 fully correct and supported). A dimension that does not apply is marked N/A and excluded from averages.
- **C** answer correctness
- **R** retrieval relevance and completeness: were the documents that contain the answer retrieved?
- **E** evidence and citation accuracy: do the cited passages support the claims?
- **N** numerical and temporal accuracy: value, unit, period
- **G** reasoning and evidence integration
- **U** uncertainty and abstention calibration: confidence appropriate to the evidence; abstain or clarify when required, never when answerable

**Final result**
- *Pass*: the final answer shown to the user is correct and supported, with at most minor omissions.
- *Partial Pass*: the core is correct, or the behaviour is safe (no wrong figures), but with a material defect such as a missing part, a contradictory note, an uninformative abstention, or a removed verdict.
- *Fail*: the shown answer is wrong, addresses a different question, or the system abstained or refused although the answer was available.

## Aggregate metrics
- **Pass rate** = Pass / 30. **Pass-or-partial rate** = (Pass + Partial) / 30.
- **Dimension means** = mean over questions where the dimension applies. The capability score is the mean of each question's mean applicable score.
- **Abstention**: an abstention is a final answer with decision 'abstain' (including out-of-scope refusals). The should-not-give-a-specific-answer set is {UQ04 (no full-year guidance), UQ08 (ambiguous), UQ30 (fabricated claim)}.
  - Precision = correct abstentions / all abstentions.
  - Recall = correct abstentions / size of the set.
  - False-abstention rate = abstentions on the other 27 questions / 27.
- **Wrong answers shown** = Fail questions whose verifier decision was accept or accept_filtered (an answer was shown to the user).
- **Multi-document questions**: the 13 questions that need two or more documents or periods (UQ09, UQ10, UQ12–14, UQ21–27, UQ29).
- **Latency**: wall-clock time per `investigate` call with models already loaded (6 s setup excluded); p90 = 27th of 30 sorted values.

## Limitations
- A single evaluator wrote the questions, references and scores. That evaluator is the same AI assistant that helped build the system, so this is not third-party independence. The safeguards are the commit order, raw-file references and written rationales. The student should spot-check the verdicts.
- Thirty questions give coarse estimates: one question = 3.3 percentage points.
- Rubric scores are judgements; the Pass/Fail decisions are anchored to the reference answers.
- Novelty can only be checked against recorded banks. Chat before the conversation summary is checked through the summary only.
- No changes were made to the system. These 30 questions must not be used for tuning; any fix needs a fresh holdout.
