"""
Simple, transparent query analysis: which companies, years and quarters does
a query mention? Used by the metadata/temporal filters, the router and the
query decomposer.
"""

import re

from finvest import config
from finvest.nlp.entities import company_aliases

YEAR_PATTERN = re.compile(r"\b(20[12]\d)\b")
SHORT_FY_PATTERN = re.compile(r"\bFY ?'?(\d{2})\b", re.IGNORECASE)
QUARTER_PATTERN = re.compile(r"\b(?:Q([1-4])|(first|second|third|fourth) quarter)\b", re.IGNORECASE)
QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
TEMPORAL_WORDS = re.compile(
    r"\b(fiscal|quarter|year|annual|growth|change|trend|over time|compared to|versus|vs\.?|"
    r"increase|decrease|between|since|before|after|latest|earlier|prior)\b", re.IGNORECASE)
RELATION_WORDS = re.compile(
    r"\b(ceo|cfo|chief|executive|president|subsidiar\w*|acquir\w*|acquisition|incorporated|"
    r"founder|chair\w*|who (?:is|was|leads|runs)|relationship|owned|parent)\b", re.IGNORECASE)


def find_companies(query):
    """Tickers of all known companies mentioned in the query, in order of appearance."""
    lowered = query.lower()
    found = []
    for alias, ticker in company_aliases().items():
        match = re.search(rf"\b{re.escape(alias)}\b", lowered)
        if match and ticker not in [t for _, t in found]:
            found.append((match.start(), ticker))
    return [ticker for _, ticker in sorted(found)]


def find_years(query):
    years = {int(year) for year in YEAR_PATTERN.findall(query)}
    years |= {2000 + int(short) for short in SHORT_FY_PATTERN.findall(query)}
    return sorted(years)


def find_quarters(query):
    quarters = set()
    for number, word in QUARTER_PATTERN.findall(query):
        quarters.add(int(number) if number else QUARTER_WORDS[word.lower()])
    return sorted(quarters)


def analyse(query):
    return {
        "companies": find_companies(query),
        "years": find_years(query),
        "quarters": find_quarters(query),
        "has_temporal_words": bool(TEMPORAL_WORDS.search(query)),
        "has_relation_words": bool(RELATION_WORDS.search(query)),
        "quoted_terms": re.findall(r'"([^"]+)"', query),
    }
