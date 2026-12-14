"""Decomposition keeps ordinary words; 'among the companies' questions; ratios; superlatives; risk phrases."""

from finvest.investigation import risk_answers
from finvest.investigation.decomposer import strip_other_companies
from finvest.investigation.fact_table import FactTable
from finvest.investigation.investigator import Investigator


def test_ordinary_words_survive_decomposition():
    assert "advanced" in strip_other_companies("How much did Intel and AMD spend on advanced packaging in 2023?",
                                               "INTC", ["INTC", "AMD"])
    text = strip_other_companies("Did Walmart and Target meet their sales target in 2023?", "WMT", ["WMT", "TGT"])
    assert "target" in text and "Target" not in text and "Walmart" in text
    text = strip_other_companies("Compare Advanced Micro Devices and Apple revenue", "AAPL", ["AAPL", "AMD"])
    assert "Advanced" not in text and "Apple" in text


def make_table():
    table = FactTable.__new__(FactTable)
    figures = {("WMT", "revenue"): 611.3e9, ("AAPL", "revenue"): 383.3e9, ("INTC", "revenue"): 54.2e9,
               ("WMT", "net_income"): 11.7e9, ("AAPL", "net_income"): 97.0e9, ("INTC", "net_income"): 1.7e9}
    table.rows = [{"ticker": t, "metric": m, "fiscal_year": 2023, "value": v, "unit": "USD", "sentence": "",
                   "chunk_id": None} for (t, m), v in figures.items()]
    return table


def test_among_the_companies_is_a_dataset_question():
    text, rows = make_table().answer("Among the eight companies, which reported the highest revenue for fiscal 2023?")
    assert text.startswith("Walmart had the highest revenue for fiscal 2023")
    text, _ = make_table().answer("Among the eight companies, which reported the lowest net income for fiscal 2023?")
    assert text.startswith("Intel had the lowest net income for fiscal 2023")


def test_margin_is_computed_not_replaced_by_net_income():
    text, rows = make_table().answer(
        "Among the eight companies, which had the highest net profit margin in fiscal 2023?")
    assert text.startswith("Apple had the highest net profit margin for fiscal 2023 (25.3%)")
    assert len(rows) == 6
    assert make_table().answer("Which company had the highest gross margin in fiscal 2023?") is None


def test_generated_superlative_is_checked_against_the_ranking():
    investigator = Investigator.__new__(Investigator)
    investigator._fact_table = make_table()
    claims = [{"claim": "Apple had the highest revenue in fiscal 2023 [1].", "label": "supported"},
              {"claim": "Walmart had the highest revenue in fiscal 2023 [2].", "label": "supported"}]
    verification = {"claims": claims, "supported_ratio": 1.0, "decision": "accept"}
    result = investigator.check_superlative_claims(verification, {"companies": [], "years": [2023]})
    assert [c["label"] for c in result["claims"]] == ["contradicted", "supported"]
    assert result["decision"] == "accept_filtered"


def test_risk_topic_words_form_a_phrase():
    groups = risk_answers.topic_groups("Which companies mention export controls in the risk factors?", [])
    assert len(groups) == 1
    assert risk_answers.topic_match(groups, "New export controls on chips could reduce sales.")
    assert not risk_answers.topic_match(groups, "Our exports may fall; we do not control demand.")


def test_risk_topics_joined_by_or_are_alternatives():
    groups = risk_answers.topic_groups("Which companies mention labor shortages or labor costs?", [])
    assert len(groups) == 1
    assert risk_answers.topic_match(groups, "Rising labor costs could reduce our margins.")
    assert risk_answers.topic_match(groups, "Labor shortages may disrupt our stores.")
    assert not risk_answers.topic_match(groups, "Labor relations and other costs may change.")


def test_generative_ai_is_one_topic():
    groups = risk_answers.topic_groups("Which companies mention generative AI in their risk factors?", [])
    assert risk_answers.topic_match(groups, "Generative AI products may produce harmful content.")
    assert not risk_answers.topic_match(groups, "We generate most revenue from hardware.")

def relation_investigator(facts):
    from types import SimpleNamespace
    investigator = Investigator.__new__(Investigator)

    class FakeRetriever:
        kb = SimpleNamespace(database=SimpleNamespace(
            document=lambda doc_id: {"file_name": "NVDA_2022-03-18_subsidiary_list.htm"}))

        def graph_facts(self, question):
            return facts

        def chunk_table(self):
            return {5: {"doc_id": 7, "text": "Icera LLC | Delaware, U.S."}}

        def describe(self, chunk_id, score):
            return {"chunk_id": chunk_id, "text": "Icera LLC | Delaware, U.S."}
    investigator.retriever = FakeRetriever()
    return investigator


ICERA = [{"subject": "Icera LLC", "relation": "SUBSIDIARY_OF", "object": "NVDA", "doc_id": 7, "detail": "",
          "evidence": "Icera LLC | Delaware, U.S."},
         {"subject": "Icera LLC", "relation": "INCORPORATED_IN", "object": "Delaware, U.S.", "doc_id": 7, "detail": "",
          "evidence": "Icera LLC | Delaware, U.S."}]


def test_parent_question_is_answered_from_the_relation_table():
    result = relation_investigator(ICERA).answer_from_relations(
        "Which company in the corpus lists Icera LLC as a subsidiary?", "relationship", 0.0)
    assert result["answer"].startswith("NVIDIA (NVIDIA Corporation) lists Icera LLC as a subsidiary")
    assert result["evidence"][0]["chunk_id"] == 5
    result = relation_investigator(ICERA).answer_from_relations(
        "Where is Icera LLC, a subsidiary of NVIDIA, incorporated?", "relationship", 0.0)
    assert result["answer"].startswith("Icera LLC is incorporated in Delaware, U.S.")


def test_relation_table_is_not_used_for_other_questions_or_several_parents():
    assert relation_investigator(ICERA).answer_from_relations("What was NVIDIA's revenue?", "temporal", 0.0) is None
    two_parents = ICERA + [{**ICERA[0], "object": "AMD"}]
    assert relation_investigator(two_parents).answer_from_relations(
        "Which company lists Icera LLC as a subsidiary?", "relationship", 0.0) is None


def test_phrase_is_required_even_with_other_topic_words():
    groups = risk_answers.topic_groups("Which companies warn that export controls could hurt their sales?", [])
    assert not risk_answers.topic_match(groups, "Weak demand could hurt our sales.")
    assert risk_answers.topic_match(groups, "New export controls could hurt our sales in China.")


def test_superlative_check_skips_questions_about_one_company():
    investigator = Investigator.__new__(Investigator)
    investigator._fact_table = make_table()
    claims = [{"claim": "Intel reported its lowest net income in fiscal 2023 [1].", "label": "supported"}]
    verification = {"claims": claims, "supported_ratio": 1.0, "decision": "accept"}
    result = investigator.check_superlative_claims(verification, {"companies": ["INTC"], "years": [2023]})
    assert result["claims"][0]["label"] == "supported"
