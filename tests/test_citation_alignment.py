"""
Task 3 (requirement E4): each shown claim cites the passage that supports it on its own.
Fast tests replace the per-passage check; the slow test uses the real verifier models.
"""

import pytest

from finvest.generation import verifier

EVIDENCE = [{"text": "alpha passage"}, {"text": "beta passage"}, {"text": "gamma passage"}]


def fake_check(claim_text, items, extra_premises=()):
    """A passage supports a claim if the claim names the passage's first word."""
    supported = any(item["text"].split()[0] in claim_text for item in items)
    return {"label": "supported" if supported else "unsupported", "entailment": 0.9 if supported else 0.1}


def claims(*rows):
    return {"claims": [{"sentence": f"{text} [{c}]." if c else f"{text}.", "claim": f"{text}.",
                        "citations": [c] if c else [], "label": label} for text, c, label in rows]}


def test_alignment_keeps_correct_fixes_wrong_and_adds_missing(monkeypatch):
    monkeypatch.setattr(verifier, "check_claim", fake_check)
    verification = claims(("alpha is right", 1, "supported"), ("beta is right", 3, "supported"),
                          ("gamma is right", None, "supported"), ("delta only computed", 2, "supported"),
                          ("wrong claim", 1, "unsupported"), ("The evidence does not contain it", None, "abstention"))
    before = [c["sentence"] for c in verification["claims"]]
    verifier.align_citations(verification, EVIDENCE)
    statuses = [c["citation_status"] for c in verification["claims"]]
    assert statuses == ["correct", "corrected", "added", "computed", "not verified", "not a claim"]
    assert [c["citations"] for c in verification["claims"][:4]] == [[1], [2], [3], [2]]
    assert verification["claims"][1]["sentence"] == "beta is right. [2]"
    assert verification["claims"][1]["original_citations"] == [3]
    answer = " ".join(before)
    rewritten = verifier.rewrite_citations(answer, verification, before)
    assert "beta is right. [2]" in rewritten and "beta is right [3]." not in rewritten
    assert "alpha is right [1]." in rewritten                  # correct citations are left as written


def test_labels_and_decision_are_unchanged_by_alignment(monkeypatch):
    monkeypatch.setattr(verifier, "check_claim", fake_check)
    verification = claims(("beta is right", 3, "supported"), ("wrong claim", 1, "unsupported"))
    verification.update(decision="accept_filtered", supported_ratio=0.5)
    verifier.align_citations(verification, EVIDENCE)
    assert [c["label"] for c in verification["claims"]] == ["supported", "unsupported"]
    assert verification["decision"] == "accept_filtered"


def test_citation_metrics_are_computed_from_the_records():
    from evaluation.citation_eval import summarise
    base = {"id": "Q1", "table_answer": False, "label": "supported"}
    records = [{**base, "citation_status": "correct", "original_citations": [1], "displayed_citations": [1]},
               {**base, "citation_status": "corrected", "original_citations": [3], "displayed_citations": [2]},
               {**base, "citation_status": "added", "original_citations": [], "displayed_citations": [3]},
               {**base, "citation_status": "computed", "original_citations": [2], "displayed_citations": [2]},
               {**base, "label": "unsupported", "citation_status": "not verified", "original_citations": [1],
                "displayed_citations": [1]}]
    metrics = summarise(records)
    assert metrics["claims"] == 5 and metrics["shown_claims"] == 4
    assert metrics["precision_before"] == round(1 / 3, 3)    # of 3 generated citations only 1 was right
    assert metrics["precision_after"] == 0.75                  # 3 of 4 displayed citations support alone
    assert metrics["citation_recall_after"] == 0.75


@pytest.mark.slow
def test_wrong_citation_is_corrected_with_the_real_verifier():
    evidence = [{"text": "Walmart opened new stores in Texas and expanded its delivery service.", "ticker": "WMT",
                 "fiscal_year": 2024, "doc_type": "earnings_release"},
                {"text": "Microsoft revenue for fiscal year 2024 was $245.1 billion.", "ticker": "MSFT",
                 "fiscal_year": 2024, "doc_type": "financial_facts"}]
    verification = {"claims": [{"sentence": "Microsoft revenue for fiscal 2024 was $245.1 billion [1].",
                                "claim": "Microsoft revenue for fiscal 2024 was $245.1 billion.",
                                "citations": [1], "label": "supported"}]}
    verifier.align_citations(verification, evidence)
    claim = verification["claims"][0]
    assert claim["citation_status"] == "corrected" and claim["citations"] == [2]
