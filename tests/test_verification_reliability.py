"""Verification reliability: source precedence, swapped companies, wrong direction words, round-2 analysis."""

from finvest.generation.verifier import direction_conflict, fact_status
from finvest.investigation.investigator import Investigator

NOTE = {"text": "The analyst note states that AMD revenue for fiscal 2023 was $24.5 billion.", "ticker": "AMD",
        "fiscal_year": 2023, "doc_type": "analyst_note"}
OFFICIAL = {"text": "AMD revenue for fiscal 2023 was $22.7 billion.", "ticker": "AMD", "fiscal_year": 2023,
            "doc_type": "financial_facts"}
INTEL = {"text": "Intel revenue for fiscal 2023 was $54.2 billion.", "ticker": "INTC", "fiscal_year": 2023,
         "doc_type": "financial_facts"}


def test_analyst_note_figure_does_not_beat_the_filing():
    assert fact_status("AMD revenue for fiscal 2023 was $24.5 billion.", [NOTE, OFFICIAL]) == "mismatch"
    assert fact_status("AMD revenue for fiscal 2023 was $22.7 billion.", [NOTE, OFFICIAL]) == "match"


def test_analyst_note_alone_still_supports_its_figure():
    # no official figure for the period: precedence cannot be applied
    assert fact_status("AMD revenue for fiscal 2023 was $24.5 billion.", [NOTE]) == "match"


def test_figure_of_another_company_is_a_mismatch():
    assert fact_status("AMD revenue for fiscal 2023 was $54.2 billion.", [INTEL]) == "mismatch"
    assert fact_status("Intel revenue for fiscal 2023 was $54.2 billion.", [INTEL]) == "match"


def test_direction_words_must_agree_with_the_figures():
    assert direction_conflict("Net income fell from $4.4 billion to $9.8 billion.")
    assert direction_conflict("Revenue increased from 26.97 billion to 16.68 billion.")
    assert not direction_conflict("Net income rose from $4.4 billion to $9.8 billion.")
    assert direction_conflict("R&D expense decreased by 8.5% from fiscal 2022 to fiscal 2024, going from $8.19 billion "
                              "to $8.89 billion [3].")
    assert direction_conflict("Revenue decreased from $567.76 billion in fiscal 2022 [1] to $605.88 billion [2].")
    assert not direction_conflict("Revenue grew from $5 billion in 2022, compared to $3 billion for AMD.")
    assert not direction_conflict("Revenue declined from $63.1 billion to $54.2 billion.")
    assert not direction_conflict("Revenue increased from $900 million to $1.2 billion.")   # units differ
    assert not direction_conflict("Revenue declined from 2022 to 2023.")                     # years, not figures


def test_number_rules_kept_on_purpose():
    from finvest.generation.verifier import number_is_grounded, numbers_in
    # years and the numbers 1-4 are period words / list markers, not figures
    assert numbers_in("In fiscal 2023, Q3 revenue was 14.2 billion [2].") == [14.2]
    # a loss written without a minus sign is the same figure as the negative XBRL value
    assert number_is_grounded(1.6, [-1.6e9], 1)


def test_second_round_evidence_is_analysed():
    calls = []
    investigator = Investigator.__new__(Investigator)
    investigator.retriever = type("R", (), {"predict_intent": lambda self, q: "semantic"})()
    investigator.plan_sub_questions = lambda q, intent: [{"question": q}]
    investigator.gather_evidence = lambda q, subs, strategy: ([{"chunk_id": 1}], {1: 0}, [])

    def analyse(question, intent, subs, evidence):
        calls.append(len(evidence))
        return {"relevant_facts": [{"sentence": f"fact {len(evidence)}"}], "inferences": [], "graph_facts": [],
                "contradiction_report": {"genuine_contradictions": []}, "missing": [], "analysis": {},
                "asked_metrics": []}
    investigator.analyse_evidence = analyse
    investigator.system_verdict = lambda q, report, facts: None
    prompts = []

    def write(question, evidence, origin, groups, priority, findings):
        prompts.append(findings["relevant_facts"][0]["sentence"])
        return "context", "answer", {}
    investigator.write_answer = write
    checks = iter([{"decision": "retrieve_more", "claims": []}, {"decision": "accept", "claims": []}])
    premises_seen = []

    def check(answer, context, premises, verdict, findings):
        premises_seen.append(list(premises))
        return next(checks)
    investigator.check_answer = check

    def add(verification, evidence, origin, groups):
        evidence.append({"chunk_id": 2})
        return [{"chunk_id": 2}]
    investigator.add_evidence_for_unsupported_claims = add
    investigator.apply_decline_rules = lambda verification, analysis: None
    investigator.compose_final_answer = lambda *args: "final"
    result = investigator.investigate("What did AMD say?", strategy="hybrid")
    assert calls == [1, 2]
    assert premises_seen == [["fact 1"], ["fact 2"]]
    assert prompts == ["fact 1", "fact 1"]      # the prompt of the second round is unchanged
    assert result["rounds"] == 2
