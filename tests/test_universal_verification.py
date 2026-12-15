"""
Task 1 (requirements S4 / F1): every answer path is verified claim by claim.
Fast tests use small stand-ins; the slow tests run on the built index (read-only).
"""

from types import SimpleNamespace

import pytest

from finvest.generation import verifier
from finvest.investigation import fact_table, risk_answers
from finvest.investigation.investigator import Investigator

ROW = {"risk_id": 1, "doc_id": 7, "chunk_id": 70, "ticker": "WMT", "filing_year": 2024,
       "file_name": "WMT_2024-03-15_risk_factors.txt", "category": "operational", "score": 0.9,
       "title": "Our failure to attract and retain qualified associates could harm us.",
       "text": "Our failure to attract and retain qualified associates could harm us. Labor shortages and rising "
               "labor costs may reduce our margins."}
OTHER = {**ROW, "risk_id": 2, "chunk_id": 71, "title": "Cyber attacks could disrupt our systems.",
         "text": "Cyber attacks could disrupt our systems and expose customer data.", "category": "cybersecurity"}


class FakeDatabase:
    def __init__(self, chunks):
        self.chunks = chunks

    def chunk(self, chunk_id):
        return self.chunks.get(chunk_id)


DB = FakeDatabase({70: {"chunk_id": 70, "doc_id": 7, "ticker": "WMT", "text": ROW["text"]},
                   71: {"chunk_id": 71, "doc_id": 7, "ticker": "WMT", "text": OTHER["text"]}})
LABOR = risk_answers.topic_groups(risk_answers.strip_category_words(
    "Which companies mention labor shortages or labor costs in their risk factors?"), [])


def labels(claims):
    return [c["label"] for c in claims]


def test_correct_risk_line_is_supported_with_its_evidence_sentence():
    text, used, items = risk_answers.topic_answer([ROW, OTHER], LABOR, ["WMT"], [2024], False)
    claims = risk_answers.verify_items(items, DB)
    assert labels(claims) == ["supported", "abstention"]          # the line, then the method note
    assert "Labor shortages" in claims[0]["evidence"]
    assert claims[0]["chunk_ids"] == [70]


def test_risk_line_with_wrong_year_or_foreign_passage_is_not_supported():
    _, _, items = risk_answers.topic_answer([ROW], LABOR, ["WMT"], [2024], False)
    wrong_year = [{**items[0], "sentence": items[0]["sentence"].replace("2024", "2022")}]
    assert labels(risk_answers.verify_items(wrong_year, DB)) == ["unsupported"]
    foreign = FakeDatabase({70: {"chunk_id": 70, "doc_id": 99, "ticker": "TGT", "text": ROW["text"]}})
    claim = risk_answers.verify_items(items[:1], foreign)[0]
    assert claim["label"] == "unsupported" and "another filing" in claim["reason"]


def test_risk_row_that_does_not_match_the_topic_is_rejected():
    item = {"sentence": f"Walmart 2024 10-K: yes - 1 risk factor(s), e.g. \"{OTHER['title']}\" ({OTHER['file_name']}).",
            "kind": "topic_yes", "ticker": "WMT", "year": 2024, "rows": [OTHER], "groups": LABOR,
            "dedicated": False}
    claim = risk_answers.verify_items([item], DB)[0]
    assert claim["label"] == "unsupported" and "matches the topic" in claim["reason"]


def test_claimed_absence_is_rechecked():
    item = {"sentence": "Walmart 2024 10-K: no risk factor text on this topic was found.", "kind": "topic_no",
            "ticker": "WMT", "year": 2024, "rows": [], "groups": LABOR, "dedicated": False, "all_rows": [ROW]}
    assert labels(risk_answers.verify_items([item], DB)) == ["contradicted"]
    item["all_rows"] = [OTHER]
    assert labels(risk_answers.verify_items([item], DB)) == ["supported"]


FACT_A = {"ticker": "MSFT", "metric": "operating_income", "value": 109.4e9, "unit": "USD", "fiscal_year": 2024,
          "quarter": None, "period_type": "full_year", "basis": "GAAP", "segment": None, "chunk_id": 1,
          "file_name": "MSFT_FY2024_facts.json", "sentence": "s1", "doc_type": "financial_facts",
          "document_date": "2024-07-30", "period_explicit": True}
FACT_B = {**FACT_A, "value": 88.5e9, "chunk_id": 2, "file_name": "NOTE_MSFT.docx", "sentence": "s2",
          "doc_type": "analyst_note"}


def scan_items():
    return [{"sentence": "10 figures were compared.", "kind": "computed"},
            {"sentence": "MSFT operating income fiscal 2024: ...", "kind": "pair", "a": FACT_A, "b": FACT_B,
             "category": "genuine_contradiction", "same_document": False}]


def test_scan_pair_is_supported_only_if_both_figures_are_found_again(monkeypatch):
    database = FakeDatabase({1: {"chunk_id": 1}, 2: {"chunk_id": 2}})
    store = {1: [FACT_A], 2: [FACT_B]}
    monkeypatch.setattr(fact_table.fact_tools, "extract_facts", lambda chunk: store[chunk["chunk_id"]])
    assert labels(fact_table.verify_scan_items(scan_items(), database)) == ["abstention", "supported"]
    store[2] = [{**FACT_B, "value": 70e9}]            # the passage no longer holds the stated figure
    claim = fact_table.verify_scan_items(scan_items(), database)[1]
    assert claim["label"] == "unsupported" and "not found again" in claim["reason"]
    store[2] = [{**FACT_B, "fiscal_year": 2023}]      # same value, but another period: no contradiction
    claim = fact_table.verify_scan_items(scan_items(), database)[1]
    assert claim["label"] == "unsupported" and "period difference" in claim["reason"]


def relation_investigator(document):
    investigator = Investigator.__new__(Investigator)
    chunks = {5: {"doc_id": 7, "text": "Icera LLC | Delaware, U.S."}}
    investigator.retriever = SimpleNamespace(
        kb=SimpleNamespace(database=SimpleNamespace(document=lambda doc_id: document)),
        chunk_table=lambda: chunks,
        describe=lambda chunk_id, score: {"chunk_id": chunk_id, "text": chunks[chunk_id]["text"]})
    return investigator


ICERA = {"subject": "Icera LLC", "relation": "SUBSIDIARY_OF", "object": "NVDA", "doc_id": 7, "detail": "",
         "evidence": "Icera LLC | Delaware, U.S."}


def test_relation_claim_checks_direction_and_passage():
    own = {"file_name": "NVDA_2022-03-18_subsidiary_list.htm", "ticker": "NVDA", "doc_type": "subsidiary_list"}
    investigator = relation_investigator(own)
    claim = investigator.check_relation_claim("NVIDIA lists Icera LLC as a subsidiary.", [ICERA], "NVDA", False)
    assert claim["label"] == "supported" and claim["chunk_ids"] == [5]
    # the same relation read from another company's list points the wrong way
    claim = relation_investigator({**own, "ticker": "AMD"}).check_relation_claim(
        "NVIDIA lists Icera LLC as a subsidiary.", [ICERA], "NVDA", False)
    assert claim["label"] == "unsupported" and "own filing" in claim["reason"]
    place = {**ICERA, "relation": "INCORPORATED_IN", "object": "Texas"}
    claim = investigator.check_relation_claim("Icera LLC is incorporated in Texas.", [place], "NVDA", True)
    assert claim["label"] == "unsupported" and "Texas" in claim["reason"]


def test_cited_claims_get_passage_numbers():
    investigator = relation_investigator({})
    context = [{"chunk_id": 9, "text": "x"}]
    claims, text = investigator.cite_claims([{"claim": "A.", "chunk_ids": [5]}, {"claim": "B.", "chunk_ids": []}],
                                            context)
    assert text == "A. [2] B." and claims[0]["citations"] == [2] and context[1]["chunk_id"] == 5


def test_status_mapping_and_computed_only_answers():
    supported = {"label": "supported"}
    assert verifier.verification_status(None) == "NOT VERIFIED"
    assert verifier.verification_status({"decision": "accept", "claims": [supported]}) == "VERIFIED"
    assert verifier.verification_status({"decision": "accept", "claims": [supported]},
                                        conflicts=True) == "CONFLICTING EVIDENCE"
    assert verifier.verification_status({"decision": "accept_filtered", "claims": [supported]}) == "PARTIALLY VERIFIED"
    assert verifier.verification_status({"decision": "abstain", "claims": [{"label": "unsupported"}]}) == "NOT VERIFIED"
    assert verifier.verification_status({"decision": "abstain", "claims": []}) == "INSUFFICIENT EVIDENCE"
    assert verifier.verification_status({"decision": "abstain", "claims": [supported],
                                         "out_of_scope": "Tesla not covered"}) == "INSUFFICIENT EVIDENCE"
    computed = Investigator.summarise_computed([{"label": "abstention"}])
    assert computed["decision"] == "accept" and computed["computed_only"]
    assert verifier.verification_status(computed) == "NOT VERIFIED"
    rejected = Investigator.summarise_computed([{"label": "unsupported"}, {"label": "abstention"}])
    assert rejected["decision"] == "abstain"


# ---------------------------------------------------------------- slow: built index, read-only
@pytest.fixture(scope="module")
def investigator():
    from finvest.retrieval.retrievers import Retriever
    from finvest.storage.knowledge_base import KnowledgeBase
    return Investigator(Retriever(KnowledgeBase()))


@pytest.mark.slow
def test_risk_answer_is_verified_on_the_index(investigator):
    result = investigator.investigate("Which companies mention labor shortages or labor costs in the risk "
                                      "factors of their annual reports?")
    assert result["strategy"] == "risk_table"
    claims = [c for c in result["verification"]["claims"] if c["label"] != "abstention"]
    assert claims and all(c["label"] == "supported" and c["citations"] for c in claims)
    assert result["verification_status"] == "VERIFIED"
    for name in ["AMD", "Intel", "NVIDIA", "Target", "Walmart"]:
        assert name in result["final_answer"]


@pytest.mark.slow
def test_relation_answer_is_verified_on_the_index(investigator):
    result = investigator.investigate("Which company lists Mellanox Technologies, Ltd. as a subsidiary?")
    assert result["strategy"] == "relation_table"
    assert result["verification_status"] == "VERIFIED"
    assert result["verification"]["claims"][0]["citations"]


@pytest.mark.slow
def test_scan_answer_lines_are_rechecked_on_the_index(investigator):
    result = investigator.investigate("Identify inconsistent figures across the companies in the dataset.")
    assert result["strategy"] == "contradiction_scan"
    pairs = [c for c in result["verification"]["claims"] if c["label"] != "abstention"]
    assert pairs and all(c["label"] == "supported" for c in pairs)
