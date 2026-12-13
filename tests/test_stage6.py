"""Stage 6-8 repairs: shortcut gating (RC1), ambiguity (RC14), risk topics (RC2), role scope (RC13),
earnings verbs (RC17), period words (UQ04 follow-up)."""
from finvest.generation import verifier
from finvest.investigation import risk_answers
from finvest.investigation.fact_table import TEXT_CONDITIONS
from finvest.nlp.relations import role_scope
from finvest.retrieval import query_analysis


def test_text_conditions_block_dataset_shortcut():
    assert TEXT_CONDITIONS.search("Which retailer said that theft was hurting its profitability?")
    assert TEXT_CONDITIONS.search("Which company changed its chief executive in 2021?")
    assert not TEXT_CONDITIONS.search("Which companies reported a net loss in 2023?")


def test_sector_question_restricts_companies():
    assert query_analysis.analyse("Which retailer reported lower margins?")["companies"] == ["WMT", "TGT"]
    assert query_analysis.analyse("Which retailer did Walmart compete with?")["companies"] == ["WMT"]


def test_described_company_is_ambiguous():
    amb = query_analysis.analyse("How much revenue did the chip company in California report in 2023?")["ambiguity"]
    assert "described_company" in amb and "NVDA" in amb["described_company"]["candidates"]
    assert "described_company" not in query_analysis.analyse("How much did NVIDIA earn in 2023?")["ambiguity"]


def test_relative_time():
    assert "relative_time" in query_analysis.analyse("What was Intel's revenue last year?")["ambiguity"]
    assert "relative_time" not in query_analysis.analyse("What was Intel's revenue in 2023?")["ambiguity"]


def test_risk_topic_groups():
    assert risk_answers.topic_groups("Which companies have a dedicated risk factor on climate change?", []) == ["climate"]
    assert risk_answers.topic_groups("Classify Apple's risks by category", ["AAPL"]) == []
    assert risk_answers.is_risk_question("Which companies warn that X could harm them?")


def test_topic_match():
    groups = risk_answers.topic_groups("Which companies warn that the use of artificial intelligence could damage their reputation?", [])
    assert risk_answers.topic_match(groups, "Issues in the use of AI in our offerings may result in reputational harm.")
    assert not risk_answers.topic_match(groups, "Our supply chain depends on a few suppliers.")


def test_role_scope():
    assert role_scope("John Furner | Executive Vice President, President and Chief Executive Officer, Walmart U.S. effective November 2019.",
                      "Walmart") == "Walmart U.S."
    assert role_scope("Doug McMillon President and CEO, Walmart", "Walmart") == ""


def test_earnings_verb_is_net_income():
    evidence = [{"text": "NVIDIA reported revenue of $26.97 billion for fiscal 2023.", "ticker": "NVDA", "fiscal_year": 2023},
                {"text": "NVIDIA reported net income of $4.37 billion for fiscal 2023.", "ticker": "NVDA", "fiscal_year": 2023}]
    assert verifier.fact_status("NVIDIA earned $26.97 billion in fiscal 2023.", evidence) == "mismatch"
    assert verifier.fact_status("NVIDIA earned $4.37 billion in fiscal 2023.", evidence) == "match"


def test_period_words_conflict():
    assert verifier.period_words_conflict("Qualcomm guided full-year revenue of $10.5B.", "For the first quarter of fiscal 2025, revenue is expected to be $10.5B to $11.3B.")
    assert not verifier.period_words_conflict("Qualcomm guided first-quarter revenue of $10.5B.", "For the first quarter of fiscal 2025, revenue is expected to be $10.5B.")
