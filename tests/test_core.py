"""
Unit tests for the components implemented from scratch and the decision logic.
They need no GPU and no index:   python -m pytest -q
"""

import math

import pytest

from evaluation import metrics
from finvest.ingestion import deduplication, metadata, preprocessing
from finvest.investigation.contradictions import classify_pair
from finvest.investigation.decomposer import decompose
from finvest.investigation.facts import extract_facts
from finvest.retrieval.bm25 import BM25Index, tokenize
from finvest.retrieval.retrievers import reciprocal_rank_fusion
from datetime import date

DOCS = {
    1: "Intel revenue for fiscal 2023 was 54.2 billion dollars",
    2: "AMD revenue grew in 2023 while Intel revenue declined",
    3: "Target opened new stores and reported strong traffic",
    4: "revenue revenue revenue revenue revenue",
}


# ------------------------------------------------------------------ BM25
def test_bm25_score_equals_formula():
    """The index must return exactly the BM25 formula computed by hand."""
    index = BM25Index(k1=1.5, b=0.75)
    for doc_id, text in DOCS.items():
        index.add(doc_id, text)
    scores = index.score_all("Intel revenue 2023")
    # manual computation for document 1
    n_docs, avgdl = 4, index.average_length
    expected = 0.0
    for term in ["intel", "revenue", "2023"]:
        df = len(index.postings[term])
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
        tf = index.postings[term].get(1, 0)
        length = index.doc_lengths[1]
        expected += idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * length / avgdl))
    assert scores[1] == pytest.approx(expected)
    ranked = index.search("Intel revenue 2023", 4)
    assert {doc for doc, _ in ranked[:2]} == {1, 2}   # both documents mention Intel, revenue and 2023
    assert 3 not in [doc for doc, _ in ranked]    # no shared term -> not returned


def test_bm25_term_saturation():
    """Repeating a word must not increase the score linearly (k1 saturation)."""
    index = BM25Index()
    index.add(1, "revenue")
    index.add(2, "revenue " * 20)
    index.add(3, "other words here")
    scores = index.score_all("revenue")
    assert scores[2] < 20 * scores[1]


def test_bm25_incremental_add_changes_idf():
    index = BM25Index()
    index.add(1, "alpha beta")
    before = index.idf("alpha")
    index.add(2, "alpha gamma")
    assert index.idf("alpha") < before            # alpha became more common


def test_tokenizer_keeps_financial_tokens():
    assert tokenize("Q3 FY2024 revenue of $26.0 billion") == ["q3", "fy2024", "revenue", "26.0", "billion"]


# ------------------------------------------------------------------ duplicates
def test_exact_fingerprint_ignores_whitespace_and_case():
    assert deduplication.exact_fingerprint("Hello   World") == deduplication.exact_fingerprint("hello world")


def test_minhash_estimates_jaccard():
    hasher = deduplication.MinHasher(256)
    text_a = " ".join(f"word{i}" for i in range(300))
    text_b = " ".join(f"word{i}" for i in range(30, 330))
    true = deduplication.exact_jaccard(text_a, text_b)
    estimate = hasher.estimated_jaccard(hasher.signature(text_a), hasher.signature(text_b))
    assert abs(true - estimate) < 0.1


# ------------------------------------------------------------------ preprocessing / metadata
def test_chunks_overlap():
    chunks = preprocessing.split_into_chunks("a b c d e f g h", 5, 2)
    assert chunks == ["a b c d e", "d e f g h"]


def test_target_fiscal_year_naming():
    assert metadata.fiscal_year_label("TGT", date(2024, 2, 3)) == 2023
    assert metadata.fiscal_year_label("WMT", date(2024, 1, 31)) == 2024
    assert metadata.fiscal_year_label("AAPL", date(2024, 9, 28)) == 2024


# ------------------------------------------------------------------ facts and contradictions
def fact(**overrides):
    base = {"ticker": "AAPL", "metric": "net_income", "fiscal_year": 2024, "quarter": None, "period_type": "full_year",
            "basis": "GAAP", "value": 93.7e9, "unit": "USD", "document_date": "2024-11-01"}
    base.update(overrides)
    return base


def test_fact_extraction_from_sentence():
    facts = extract_facts({"text": "Intel reported a net loss of $18.8 billion for fiscal 2024.", "ticker": "INTC"})
    assert facts[0]["metric"] == "net_income"
    assert facts[0]["value"] == pytest.approx(-18.8e9)
    assert facts[0]["fiscal_year"] == 2024


@pytest.mark.parametrize("change, expected", [
    ({"value": 101.2e9}, "genuine_contradiction"),
    ({"value": 93.74e9}, "consistent"),
    ({"fiscal_year": 2023, "value": 97.0e9}, "period_difference"),
    ({"basis": "non-GAAP", "value": 99e9}, "terminology_difference"),
    ({"quarter": 4, "period_type": "quarter", "value": 14.7e9}, "scope_difference"),
    ({"ticker": "MSFT"}, "entity_difference"),
])
def test_contradiction_categories(change, expected):
    category, _ = classify_pair(fact(), fact(**change))
    assert category == expected


def test_stock_split_is_not_a_contradiction():
    eps_2021 = fact(ticker="NVDA", metric="diluted_eps", fiscal_year=2021, value=6.90, unit="USD/share")
    eps_2022 = fact(ticker="NVDA", metric="diluted_eps", fiscal_year=2022, value=3.85, unit="USD/share")
    category, _ = classify_pair(eps_2021, eps_2022)
    assert category == "scope_difference"


# ------------------------------------------------------------------ decomposition and fusion
def test_comparison_is_decomposed_per_company():
    subs = decompose("Compare Intel and AMD revenue in 2023")
    assert [s["ticker"] for s in subs] == ["INTC", "AMD"]


def test_consistency_question_uses_both_source_types():
    subs = decompose("Do the analyst notes about Apple contradict the official filings on net income?")
    assert {s["source_filter"] for s in subs} == {"official", "analyst_note"}


def test_rrf_prefers_items_ranked_high_by_both():
    fused = reciprocal_rank_fusion({"a": [(1, 9), (2, 8)], "b": [(2, 0.9), (3, 0.8)]}, {"a": 1, "b": 1})
    assert fused[0][0] == 2


# ------------------------------------------------------------------ metrics
def test_ranking_metrics():
    assert metrics.precision_at_k([1, 2, 3, 4, 5], {1, 3}, 5) == 0.4
    assert metrics.reciprocal_rank([7, 3, 1], {1}) == pytest.approx(1 / 3)
    assert metrics.ndcg_at_k([1, 2], {1}, 10) == 1.0


def test_answer_correctness_allows_units_and_rounding():
    query = {"expected": "answer", "reference_answer": "Intel's operating income was $0.09 billion.", "answer_keys": []}
    assert metrics.answer_is_correct(query, "It was $93.0 million.")
    assert not metrics.answer_is_correct(query, "It was $2.3 billion.")
