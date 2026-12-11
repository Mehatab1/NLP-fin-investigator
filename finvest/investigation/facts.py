"""
Extract structured financial facts from evidence text.

A fact is: company, metric, period (fiscal year, quarter or full year),
basis (GAAP / non-GAAP), value (normalised to a float in USD or USD/share),
the sentence it came from and its source document.

Structured facts are what makes contradiction analysis possible: two numbers
can only contradict each other if they describe the same company, metric,
period and basis. Everything else is a difference in scope, period, entity or
terminology (requirement E).
"""

import re
from datetime import date

from finvest.nlp.relations import split_sentences
from finvest.retrieval.query_analysis import find_companies

METRIC_PATTERNS = {
    "revenue": r"\b(?:total |net )?(?:revenue|revenues|net sales)\b",
    "net_income": r"\b(?:net income|net earnings|net loss)\b",
    "operating_income": r"\b(?:operating income|operating loss|income from operations)\b",
    "diluted_eps": r"\b(?:diluted (?:earnings|net income|eps)[a-z ]*per share|diluted eps|earnings per diluted share|eps)\b",
    "research_and_development": r"\b(?:research and development|r&d)\b",
}
VALUE_PATTERN = re.compile(
    r"(?P<negative>-|\()?\$\s?(?P<number>\d[\d,]*(?:\.\d+)?)\s?(?P<scale>billion|million|thousand)?"
    r"|(?P<plain>\d{1,3}(?:,\d{3}){2,}) USD", re.IGNORECASE)
SCALES = {"billion": 1e9, "million": 1e6, "thousand": 1e3}
QUARTER_PATTERN = re.compile(r"\b(first|second|third|fourth) quarter\b|\bQ([1-4])\b", re.IGNORECASE)
QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
FISCAL_YEAR_PATTERN = re.compile(r"\bfiscal(?: year)? (\d{4})\b|\bFY ?'?(\d{2,4})\b", re.IGNORECASE)
YEAR_END_PATTERN = re.compile(r"fiscal year ending (\d{4})-(\d{2})-(\d{2})")


def fiscal_year_label(ticker, period_end):
    """
    Convert a fiscal-year END date into the company's own fiscal-year name.
    Most companies name the fiscal year after the calendar year in which it
    ends (Apple FY2024 ends Sept 2024; NVIDIA and Walmart FY2024 end Jan 2024).
    Target names it after the year in which it STARTS: the year ending
    3 February 2024 is Target's "fiscal 2023". Getting this wrong would create
    false contradictions (a terminology/period difference, not a conflict).
    """
    if ticker == "TGT" and period_end.month <= 2:
        return period_end.year - 1
    return period_end.year


def parse_value(match, sentence):
    """Return (value as float, unit) for a matched money expression."""
    if match.group("plain"):
        return float(match.group("plain").replace(",", "")), "USD"
    number = float(match.group("number").replace(",", ""))
    scale = (match.group("scale") or "").lower()
    value = number * SCALES.get(scale, 1.0)
    after = sentence[match.end():match.end() + 40].lower()
    if "per share" in after or "per diluted share" in after or (not scale and number < 100):
        unit = "USD/share"
    else:
        unit = "USD"
    negative = bool(match.group("negative")) or bool(re.search(r"\bnet loss\b|\boperating loss\b", sentence, re.I))
    return (-value if negative else value), unit


def detect_period(sentence, chunk_meta):
    """Return (fiscal_year, quarter or None, 'quarter' / 'full_year')."""
    quarter_match = QUARTER_PATTERN.search(sentence)
    quarter = None
    if quarter_match:
        quarter = QUARTER_WORDS[quarter_match.group(1).lower()] if quarter_match.group(1) else int(quarter_match.group(2))

    end_match = YEAR_END_PATTERN.search(sentence)
    if end_match:
        end = date(int(end_match.group(1)), int(end_match.group(2)), int(end_match.group(3)))
        return fiscal_year_label(chunk_meta.get("ticker"), end), None, "full_year"

    fy_match = FISCAL_YEAR_PATTERN.search(sentence)
    if fy_match:
        raw = fy_match.group(1) or fy_match.group(2)
        year = int(raw) + (2000 if len(raw) == 2 else 0)
    else:
        calendar = re.search(r"\b(20[12]\d)\b", sentence)
        year = int(calendar.group(1)) if calendar else chunk_meta.get("fiscal_year")
        if quarter is None and chunk_meta.get("doc_type") == "earnings_release" and chunk_meta.get("quarter"):
            quarter = chunk_meta.get("quarter")

    full_year = bool(re.search(r"full[- ]year|fiscal year|annual|for the year", sentence, re.I))
    if full_year and not quarter_match:
        quarter = None
    return year, quarter, ("quarter" if quarter else "full_year")


def extract_facts(chunk):
    """Facts from one retrieved chunk (dict with text, ticker and document metadata)."""
    facts = []
    for sentence in split_sentences(chunk["text"]):
        if len(sentence) > 400 or "|" in sentence:
            continue   # table rows are skipped: their units/periods are in the header (limitation)
        lowered = sentence.lower()
        metric = next((name for name, pattern in METRIC_PATTERNS.items() if re.search(pattern, lowered)), None)
        if metric is None:
            continue
        value_match = VALUE_PATTERN.search(sentence)
        if value_match is None:
            continue
        value, unit = parse_value(value_match, sentence)
        if (metric == "diluted_eps") != (unit == "USD/share"):
            continue   # e.g. a dollar amount in billions next to the word EPS
        mentioned = find_companies(sentence)
        year, quarter, period_type = detect_period(sentence, chunk)
        facts.append({
            "ticker": mentioned[0] if mentioned else chunk.get("ticker"),
            "metric": metric, "fiscal_year": year, "quarter": quarter, "period_type": period_type,
            "basis": "non-GAAP" if re.search(r"non-gaap|adjusted", lowered) else "GAAP",
            "value": value, "unit": unit,
            "sentence": sentence, "chunk_id": chunk.get("chunk_id"), "file_name": chunk.get("file_name"),
            "doc_type": chunk.get("doc_type"), "document_date": chunk.get("document_date"),
        })
    return facts


def format_value(value, unit):
    if unit == "USD/share":
        return f"${value:.2f} per share"
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.2f} billion"
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.1f} million"
    return f"${value:,.0f}"


def describe_period(fact):
    if fact["fiscal_year"] is None:
        return "unspecified period"
    if fact["quarter"]:
        return f"Q{fact['quarter']} fiscal {fact['fiscal_year']}"
    return f"fiscal {fact['fiscal_year']}"
