"""
Task 2 (requirement E1): contradictions between statements without figures, connected to the pipeline.
Fast tests fix the NLI scores; the slow test uses the real NLI model and embedder.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from finvest.investigation import contradictions
from finvest.investigation.contradictions import analyse_statements, classify_statement_pair
from finvest.investigation.investigator import Investigator


def statement(sentence, file_name, ticker="INTC", fiscal_year=None):
    return {"sentence": sentence, "ticker": ticker, "file_name": file_name, "document_date": "2024-01-25",
            "fiscal_year": fiscal_year, "chunk_id": hash(file_name) % 1000}


# The four example cases of the task, each with a statement A and B from different documents
CASES = {
    "genuine": (statement("Intel plans to increase its manufacturing capacity in Ohio.", "a.htm"),
                statement("Intel announced that its manufacturing expansion plan in Ohio has been cancelled.", "b.htm")),
    "temporal": (statement("Intel had 10 manufacturing facilities in 2022.", "a.htm"),
                 statement("Intel had 15 manufacturing facilities in 2024.", "b.htm")),
    "scope": (statement("Revenue from the European segment increased.", "a.htm"),
              statement("Total company revenue decreased.", "b.htm")),
    "compatible": (statement("Intel plans to increase research spending.", "a.htm"),
                   statement("Intel has increased investment in product development.", "b.htm")),
}


def test_structural_differences_win_over_an_nli_contradiction():
    assert classify_statement_pair(*CASES["temporal"], 0.95, 0.0)[0] == "temporal_difference"
    assert classify_statement_pair(*CASES["scope"], 0.95, 0.0)[0] == "scope_difference"
    a, b = statement("Revenue rose in the first quarter.", "a"), statement("Revenue fell for the full year.", "b")
    assert classify_statement_pair(a, b, 0.95, 0.0)[0] == "period_difference"
    a, b = statement("Adjusted margin improved.", "a"), statement("Gross margin did not improve.", "b")
    assert classify_statement_pair(a, b, 0.95, 0.0)[0] == "terminology_difference"
    a = statement("The plan was approved.", "a", fiscal_year=2022)
    b = statement("The plan was rejected.", "b", fiscal_year=2024)
    assert classify_statement_pair(a, b, 0.95, 0.0)[0] == "period_difference"


def test_entity_mismatch_is_surfaced_not_dropped():
    a = statement("AMD expects demand to grow.", "a.htm", ticker="AMD")
    b = statement("Intel expects demand to shrink.", "b.htm")
    category, explanation = classify_statement_pair(a, b, 0.95, 0.0)
    assert category == "entity_mismatch" and "different companies" in explanation


def test_nli_decides_when_nothing_explains_the_difference():
    assert classify_statement_pair(*CASES["genuine"], 0.95, 0.02)[0] == "genuine_contradiction"
    assert classify_statement_pair(*CASES["compatible"], 0.05, 0.30)[0] == "compatible"
    assert classify_statement_pair(*CASES["compatible"], 0.65, 0.10)[0] == "insufficient_evidence"


class SameVectors:
    """Every text gets the same unit vector: all pairs are 'about the same thing'."""
    def encode_passages(self, texts):
        return np.ones((len(texts), 4), dtype="float32") / 2.0

    def encode_query(self, query):
        return np.ones((1, 4), dtype="float32") / 2.0


def test_report_buckets_keep_sources_and_skip_same_document_pairs(monkeypatch):
    monkeypatch.setattr(contradictions, "nli_scores",
                        lambda pairs: [{"contradiction": 0.97, "entailment": 0.01, "neutral": 0.02}] * len(pairs))
    statements = list(CASES["genuine"]) + list(CASES["temporal"]) + [statement("Intel cancelled nothing.", "a.htm")]
    report = analyse_statements(statements, SameVectors(), question="Did Intel cancel its Ohio expansion?")
    assert report["compared"] > 0
    assert all(p["statement_a"]["file_name"] != p["statement_b"]["file_name"]
               for p in report["genuine"] + report["explained"])
    genuine = [(p["statement_a"]["sentence"], p["statement_b"]["sentence"]) for p in report["genuine"]]
    assert (CASES["genuine"][0]["sentence"], CASES["genuine"][1]["sentence"]) in genuine
    assert any(p["category"] == "temporal_difference" for p in report["explained"])
    assert all("file_name" in p["statement_a"] and "document_date" in p["statement_a"] for p in report["genuine"])


def test_unrelated_statements_are_not_paired(monkeypatch):
    class Orthogonal(SameVectors):
        def encode_passages(self, texts):
            return np.eye(len(texts), 4, dtype="float32")
    called = []
    monkeypatch.setattr(contradictions, "nli_scores", lambda pairs: called.append(pairs) or [])
    report = analyse_statements(list(CASES["genuine"]), Orthogonal())
    assert report["compared"] == 0 and called == [[]]


def test_the_pipeline_runs_the_qualitative_analysis(monkeypatch):
    monkeypatch.setattr(contradictions, "nli_scores",
                        lambda pairs: [{"contradiction": 0.97, "entailment": 0.01, "neutral": 0.02}] * len(pairs))
    investigator = Investigator.__new__(Investigator)
    investigator.retriever = SimpleNamespace(kb=SimpleNamespace(embedder=SameVectors()),
                                             graph_facts=lambda question: [])
    evidence = [{"chunk_id": 1, "ticker": "INTC", "file_name": "a.htm", "document_date": "2024-01-25",
                 "fiscal_year": 2024, "doc_type": "earnings_release", "quarter": None,
                 "text": "Intel plans to increase its manufacturing capacity in Ohio. Revenue was $14.2 billion."},
                {"chunk_id": 2, "ticker": "INTC", "file_name": "b.htm", "document_date": "2024-04-25",
                 "fiscal_year": 2024, "doc_type": "earnings_release", "quarter": None,
                 "text": "Intel announced that its manufacturing expansion plan in Ohio has been cancelled."}]
    findings = investigator.analyse_evidence("Is Intel expanding manufacturing in Ohio?", "semantic", [], evidence)
    qualitative = findings["contradiction_report"]["qualitative"]
    sentences = {p["statement_a"]["sentence"] for p in qualitative["genuine"]} | \
                {p["statement_b"]["sentence"] for p in qualitative["genuine"]}
    assert qualitative["genuine"] and not any("$14.2 billion" in s for s in sentences)   # figures stay numeric
    assert Investigator.has_conflicts(findings)


@pytest.mark.slow
def test_example_cases_with_the_real_models():
    from finvest.retrieval.dense import Embedder
    embedder = Embedder()
    results = {}
    for name, (a, b) in CASES.items():
        report = analyse_statements([a, b], embedder, pair_similarity=0.0)
        pair = (report["genuine"] + report["explained"] + report["insufficient"] + report["entity_mismatches"])
        results[name] = pair[0]["category"] if pair else "compatible"
    assert results["genuine"] == "genuine_contradiction", results
    assert results["temporal"] != "genuine_contradiction", results
    assert results["scope"] != "genuine_contradiction", results
    assert results["compatible"] != "genuine_contradiction", results
