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

from finvest.ingestion.metadata import fiscal_year_label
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
    r"|(?P<plain>-?\d{1,3}(?:,\d{3}){2,}) USD", re.IGNORECASE)
SCALES = {"billion": 1e9, "million": 1e6, "thousand": 1e3}
QUARTER_PATTERN = re.compile(r"\b(first|second|third|fourth) quarter\b|\bQ([1-4])\b", re.IGNORECASE)
QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
FISCAL_YEAR_PATTERN = re.compile(r"\bfiscal(?: year)? (\d{4})\b|\bFY ?'?(\d{2,4})\b", re.IGNORECASE)
YEAR_END_PATTERN = re.compile(r"fiscal year ending (\d{4})-(\d{2})-(\d{2})")


# Words that may stand before a metric without making it a business-segment figure
NOT_SEGMENT_WORDS = {
    "total", "net", "gaap", "non-gaap", "quarterly", "annual", "record", "first", "second", "third",
    "fourth", "full-year", "full", "year", "fiscal", "consolidated", "the", "our", "its", "company",
    "company's", "reported", "adjusted", "worldwide", "global", "q1", "q2", "q3", "q4", "and", "of", "in",
}


SKIP_WORDS = {"quarterly", "annual", "record", "reported", "gaap", "non-gaap", "adjusted", "worldwide", "global"}
STOP_WORDS = {"total", "consolidated", "the", "our", "its", "company", "company's", "of", "in", "and", "fiscal", "year",
              "full-year", "full", "first", "second", "third", "fourth", "q1", "q2", "q3", "q4", "with", "a", "an", "for"}


def detect_segment(sentence, metric_start, ticker, metric_end=None):
    """
    Return the business segment a figure refers to, or None for a company total.
      "Data Center revenue was $14.5 billion"            -> "Data Center"
      "Microsoft Cloud quarterly revenue of $36.8 billion" -> "Microsoft Cloud"
      "Revenue for the fourth quarter was $22.1 billion"  -> None
      "Microsoft revenue was $64.7 billion"               -> None (company name only)
    Segment figures must never be compared with company totals: doing so produced false
    contradictions and wrong growth rates (found in the audit).
    """
    from finvest.retrieval.query_analysis import find_companies

    words = re.findall(r"[A-Za-z][A-Za-z0-9&.'\-]*", sentence[:metric_start])[-5:]
    segment_words = []
    for word in reversed(words):
        lowered = word.lower().strip(".")
        if lowered in SKIP_WORDS:
            continue
        if lowered in STOP_WORDS:
            break
        is_company = bool(find_companies(word.removesuffix("'s")))
        if is_company:
            if segment_words:
                segment_words.insert(0, word)   # "Microsoft Cloud", "Walmart U.S."
            break
        if word[0].isupper() or lowered in {"iphone", "ipad", "mac", "services", "gaming", "client"}:
            segment_words.insert(0, word)
        else:
            break
    if segment_words:
        return " ".join(segment_words)
    after = sentence[metric_end:metric_end + 60] if metric_end else ""
    if re.search(r"\bsegment\b", sentence[max(0, metric_start - 60):metric_start + 40], re.I) or \
            re.match(r"\s*(?:in|from|for) (?:the |our )?[A-Z][a-z]+", after):
        return "segment"   # "Revenue in Productivity and Business Processes was ..."
    return None


def parse_value(match, sentence):
    """Return (value as float, unit) for a matched money expression."""
    if match.group("plain"):
        return float(match.group("plain").replace(",", "")), "USD"   # keeps a leading minus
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
        calendar = re.search(r"\b(20\d\d)\b", sentence)
        year = int(calendar.group(1)) if calendar else chunk_meta.get("fiscal_year")
        if quarter is None and chunk_meta.get("doc_type") == "earnings_release" and chunk_meta.get("quarter"):
            quarter = chunk_meta.get("quarter")

    full_year = bool(re.search(r"full[- ]year|fiscal year|annual|for the year", sentence, re.I))
    if full_year and not quarter_match:
        quarter = None
    # "quarterly revenue of ..." is a quarter even when the sentence also says "fiscal year"
    if re.search(r"\bquarterly\b", sentence, re.I) or (re.search(r"\bquarter\b", sentence, re.I)
                                                        and not re.search(r"full[- ]year|for the (?:fiscal )?year", sentence, re.I)):
        return year, quarter, "quarter"
    return year, quarter, ("quarter" if quarter else "full_year")


def period_is_explicit(sentence):
    """
    True if the sentence itself states the period (a fiscal year, a fiscal-year end date, or a
    quarter together with a year). Figures whose period is only guessed from the document date
    are never used to claim a genuine contradiction (audit: the corpus-wide scan otherwise
    flagged >1,000 false contradictions between quarterly figures of different releases).
    """
    if YEAR_END_PATTERN.search(sentence) or FISCAL_YEAR_PATTERN.search(sentence):
        return True
    return bool(QUARTER_PATTERN.search(sentence) and re.search(r"\b20\d\d\b", sentence))


def extract_facts(chunk):
    """Facts from one retrieved chunk (dict with text, ticker and document metadata)."""
    facts = []
    for sentence in split_sentences(chunk["text"]):
        if len(sentence) > 400 or "|" in sentence:
            continue   # table rows are skipped: their units/periods are in the header (limitation)
        lowered = sentence.lower()
        metric, metric_match = None, None
        for name, pattern in METRIC_PATTERNS.items():
            metric_match = re.search(pattern, lowered)
            if metric_match:
                metric = name
                break
        if metric is None:
            continue
        value_match = VALUE_PATTERN.search(sentence)
        if value_match is None:
            continue
        value, unit = parse_value(value_match, sentence)
        # Precision of the written number: "$0.9 billion" means 0.85-0.95 billion
        written = value_match.group("number") or value_match.group("plain") or ""
        decimals = len(written.split(".")[1]) if "." in written else 0
        scale = SCALES.get((value_match.group("scale") or "").lower(), 1.0) if not value_match.group("plain") else 1.0
        precision = 0.5 * 10 ** (-decimals) * scale
        if (metric == "diluted_eps") != (unit == "USD/share"):
            continue   # e.g. a dollar amount in billions next to the word EPS
        mentioned = find_companies(sentence)
        year, quarter, period_type = detect_period(sentence, chunk)
        facts.append({
            "ticker": mentioned[0] if mentioned else chunk.get("ticker"),
            "metric": metric, "fiscal_year": year, "quarter": quarter, "period_type": period_type,
            "basis": "non-GAAP" if re.search(r"non-gaap|adjusted", lowered) else "GAAP",
            "value": value, "unit": unit, "precision": precision, "period_explicit": period_is_explicit(sentence),
            "segment": detect_segment(sentence, metric_match.start(), mentioned[0] if mentioned else chunk.get("ticker"),
                                      metric_match.end()),
            "sentence": sentence, "chunk_id": chunk.get("chunk_id"), "file_name": chunk.get("file_name"),
            "doc_type": chunk.get("doc_type"), "document_date": chunk.get("document_date"),
        })
    return facts


def format_value(value, unit):
    """Human-readable amount; negative values are written as -$18.76 billion (a loss)."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    if unit == "USD/share":
        return f"{sign}${value:.2f} per share"
    if value >= 1e9:
        return f"{sign}${value / 1e9:,.2f} billion"
    if value >= 1e6:
        return f"{sign}${value / 1e6:,.1f} million"
    return f"{sign}${value:,.0f}"


def describe_period(fact):
    if fact["fiscal_year"] is None:
        return "unspecified period"
    if fact["quarter"]:
        return f"Q{fact['quarter']} fiscal {fact['fiscal_year']}"
    return f"fiscal {fact['fiscal_year']}"
