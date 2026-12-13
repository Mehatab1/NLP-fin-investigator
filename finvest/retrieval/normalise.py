"""
Query normalisation: translate everyday wording into the vocabulary of the
filings BEFORE query analysis and retrieval.

Why: users ask "What were Microsoft's profits in FY2024?" but the filings say
"net income ... fiscal year 2024". BM25 needs the exact words, the year filter
needs a year it can read, and the fact table needs the metric name. A
paraphrase test (evaluation/paraphrase_test.py) showed that rephrased
questions lost evidence for exactly these reasons.

What it does (transparent rules, no model):
  1. Rewrites fiscal-year shorthands in place: "FY2024", "FY24", "FY '24" -> "fiscal 2024".
  2. For every everyday phrase it recognises, appends the official term in
     brackets, e.g. "profits" -> "(net income)". The original words are kept,
     so nothing the user wrote is lost (dense retrieval still sees them).
The function is idempotent: normalising twice gives the same text.
"""

import re

FISCAL_YEAR = re.compile(r"\bFY\s?'?(\d{4}|\d{2})(?!\d)", re.IGNORECASE)

# (everyday wording, official term appended). Order matters only for readability.
VOCABULARY = [
    # earnings per share must come before the general "earnings" rule
    (r"\bearn(?:s|ed)? per share\b|\bper[- ]share (?:earnings|profit)\b", "earnings per share"),
    (r"\boperating profit\b|\boperating earnings\b|\b(?:earn|earns|earned|made|make|profit) from operations\b",
     "operating income"),
    (r"\bprofits?\b(?! from operations)|\bbottom line\b|\b(?:make|made|lose|lost)(?: or (?:lose|lost))? money\b|"
     r"\bearnings\b(?! (?:per share|release|call|report|came|announcement|date|season))",
     "net income"),
    (r"\bsales\b|\btop line\b|\bturnover\b|\b(?:take|took|bring|brought) in\b|\bsell\b|\bsold\b", "revenue"),
    (r"\bR&D (?:budget|spending|investment)\b|\b(?:invest|invested|spend|spent)\w* (?:on|in) R&D\b",
     "research and development"),
    (r"\bfinance (?:chief|head|boss)\b|\bhead of finance\b", "chief financial officer CFO"),
    (r"\bwho (?:runs|ran|heads|headed|leads|led|is running|was running|is in charge of|was in charge of)\b|"
     r"\btop executive\b|\bboss\b(?<!finance boss)", "chief executive officer CEO"),
    (r"\b(?:buy|buys|bought|buying|purchase|purchased|purchasing)\b|\bpay for\b|\bpaid for\b",
     "acquire acquisition"),
    (r"\boverall\b|\bin total\b|\baltogether\b", "total"),
    (r"\bregistered\b", "incorporated"),
    (r"\bbelongs? to\b|\bparent(?: company)?\b", "subsidiary"),
    (r"\banalyst reports?\b", "analyst note"),
    (r"\bheadcount\b|\bstaff\b|\bworkforce\b", "employees"),
]
COMPILED = [(re.compile(pattern, re.IGNORECASE), term) for pattern, term in VOCABULARY]


def rewrite_fiscal_years(text):
    """'FY2024' / 'FY24' / "FY '24" -> 'fiscal 2024'."""
    def replace(match):
        digits = match.group(1)
        year = int(digits) if len(digits) == 4 else 2000 + int(digits)
        return f"fiscal {year}"
    return FISCAL_YEAR.sub(replace, text)


ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def period_terms(text):
    """'quarter that ended in December 2022' (Qualcomm) -> 'fiscal 2023 first quarter' (Stage 3b, RC5)."""
    from finvest.retrieval.query_analysis import resolve_periods

    terms = []
    for period in resolve_periods(text):
        term = f"fiscal {period['fiscal_year']}" + (f" {ORDINALS[period['quarter']]} quarter" if period["quarter"] else "")
        if term not in terms:
            terms.append(term)
    return terms


def official_terms(text):
    """Official terms for the everyday phrases found in the text (not already present)."""
    lowered = text.lower()
    terms = []
    for pattern, term in COMPILED:
        if pattern.search(text) and term.lower() not in lowered and term not in terms:
            terms.append(term)
    for term in period_terms(text):
        if term.lower() not in lowered and term not in terms:
            terms.append(term)
    return terms


def normalise_query(text):
    """Everyday question -> question in filing vocabulary (see module docstring)."""
    text = rewrite_fiscal_years(text)
    terms = official_terms(text)   # terms already in the text are skipped -> idempotent
    return f"{text} ({'; '.join(terms)})" if terms else text


def user_wording(text):
    """
    The question without the bracket of official terms added by normalise_query.
    The intent classifier sees the user's own words: the extra terms help word
    matching, but they confused the router (one rephrased question was sent to
    multi-hop). The generator does get the terms (see investigator.investigate).
    """
    if text.endswith(")") and " (" in text:
        head, tail = text.rsplit(" (", 1)
        if tail[:-1].split("; ") == official_terms(head):
            return head
    return text
