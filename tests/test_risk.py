"""Tests for risk segmentation, header labels and title matching (no models needed)."""

from finvest.investigation.risk_answers import similar
from finvest.nlp.risk import header_category, keyword_classify, segment_risks

LONG = " ".join(["word"] * 45)
SECTION = f"""Item 1A. Risk Factors
CYBERSECURITY, DATA PRIVACY, AND PLATFORM ABUSE RISKS
Cyberattacks and security vulnerabilities could lead to reduced revenue and increased costs.
{LONG}
Legal and Regulatory Risks
Government litigation and regulatory activity relating to competition rules may limit our business.
{LONG}
"""


def test_segmentation_finds_titles_and_headers():
    risks = segment_risks(SECTION)
    assert len(risks) == 2
    assert risks[0]["header"].startswith("CYBERSECURITY")
    assert risks[1]["title"].startswith("Government litigation")


def test_header_labels_only_when_unambiguous():
    assert header_category("CYBERSECURITY, DATA PRIVACY, AND PLATFORM ABUSE RISKS") == "cybersecurity"
    assert header_category("Legal and Regulatory Compliance Risks") == "regulatory_legal"
    assert header_category("Risks Related to Human Capital Management") == "operational"
    assert header_category("General Risks") is None
    assert header_category("Economic and Strategic Risks") is None     # two categories -> no label


def test_keyword_baseline_and_title_similarity():
    assert keyword_classify("A ransomware attack or data breach could expose personal data.") == "cybersecurity"
    assert similar("We face risks related to cybersecurity threats.", "We face risks related to cybersecurity threats and incidents.") > 0.5
