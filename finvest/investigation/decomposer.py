"""
Query decomposition for multi-step retrieval (requirement D).

A complex question is split into simpler sub-questions, each answered by its
own retrieval operation. Decomposition is rule-based and transparent:

  1. Several companies  ("Compare Intel and AMD revenue in 2023")
        -> one sub-question per company, keeping the rest of the question
  2. Several years      ("... from 2022 to 2024")
        -> one sub-question per year (combined with rule 1)
  3. Consistency / contradiction questions
        -> the same sub-question against official filings AND against analyst notes
  4. Conjunctions       ("Who is the CEO of Intel and how did revenue develop?")
        -> one sub-question per clause, the company carried over

Why rules and not an LLM? The small local LLM decomposes unreliably, rules are
deterministic (reproducible evaluation) and every sub-question can be shown to
the examiner. The intent classifier decides whether decomposition is needed.
"""

import re

from finvest import config
from finvest.nlp.entities import CASE_SENSITIVE_ALIASES, company_aliases
from finvest.retrieval import query_analysis

CONSISTENCY_WORDS = re.compile(r"\b(contradict\w*|conflict\w*|consistent|inconsistent|agree|disagree|accurate|correct)\b", re.I)
METRIC_WORDS = re.compile(r"\b(revenue|net income|operating income|diluted eps|earnings per share|eps|"
                          r"r&d|research and development|net loss|sales)\b", re.I)


SHORT_NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel",
               "QCOM": "Qualcomm", "WMT": "Walmart", "TGT": "Target"}


def company_name(ticker):
    return SHORT_NAMES.get(ticker, ticker)


def strip_other_companies(question, keep_ticker, all_tickers):
    """
    Remove the names of the other companies from the question text. The same aliases as for
    company detection are used, so "Advanced" and "target" as ordinary words are kept; only
    "Advanced Micro Devices" and a capitalised "Target" name a company.
    """
    text = question
    aliases = company_aliases()
    for ticker in all_tickers:
        if ticker == keep_ticker:
            continue
        names = sorted((alias for alias, owner in aliases.items() if owner == ticker), key=len, reverse=True)
        for alias in names:
            text = re.sub(rf"\b{re.escape(alias)}('s)?\b", "", text, flags=re.I)
        for alias, owner in CASE_SENSITIVE_ALIASES.items():
            if owner == ticker:
                text = re.sub(rf"\b{re.escape(alias)}('s)?\b", "", text)
    text = re.sub(r"\b(and|or|vs\.?|versus|compared (?:to|with))\s+(?=[,?]|\s|$)", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip(" ,")


def decompose(question, _depth=0):
    """Return a list of sub-question dicts: {"question", "ticker", "year", "source_filter"}."""
    analysis = query_analysis.analyse(question)
    companies = analysis["companies"] or [None]
    years = analysis["years"] or [None]
    metric_match = METRIC_WORDS.search(question)
    metric = metric_match.group(0) if metric_match else ""
    sub_questions = []

    # Rule 4: clauses joined by "and" that each contain a question word
    clauses = re.split(r",? and (?=(?:who|what|how|did|does|is|was|which|where)\b)", question, flags=re.I)
    if len(clauses) > 1 and _depth == 0:
        for clause in clauses:
            clause = clause.strip(" ?")
            if not query_analysis.find_companies(clause) and companies[0]:
                clause = f"{company_name(companies[0])}: {clause}"   # carry the company over
            sub_questions += decompose(clause + "?", _depth=1)
        return sub_questions

    # Rules 1 + 2: one sub-question per company and year
    for ticker in companies:
        for year in years:
            if ticker and (len(companies) > 1 or len(years) > 1):
                if metric:
                    text = f"{company_name(ticker)} {metric}" + (f" fiscal {year}" if year else "")
                else:
                    text = strip_other_companies(question, ticker, companies)
                    if year and len(years) > 1:
                        text = re.sub(r"\b20[12]\d\b", "", text) + f" {year}"
            else:
                text = question
            sub_questions.append({"question": re.sub(r"\s+", " ", text).strip(), "ticker": ticker,
                                  "year": year, "source_filter": None})

    # Rule 3: consistency questions -> official sources vs analyst notes
    if CONSISTENCY_WORDS.search(question):
        expanded = []
        for sub in sub_questions:
            if metric and sub["ticker"]:
                sub = {**sub,
                       "question": f"{company_name(sub['ticker'])} {metric}" + (f" fiscal {sub['year']}" if sub["year"] else "")}
            expanded.append({**sub, "source_filter": "official"})
            expanded.append({**sub, "source_filter": "analyst_note"})
        sub_questions = expanded
    return sub_questions
