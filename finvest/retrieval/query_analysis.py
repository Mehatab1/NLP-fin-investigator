"""
Simple, transparent query analysis: which companies, years and quarters does
a query mention? Used by the metadata/temporal filters, the router and the
query decomposer.
"""

import re

from finvest import config
from finvest.nlp.entities import company_aliases

YEAR_PATTERN = re.compile(r"(?<!\d)(20\d\d)(?!\d)")  # also finds the year in "FY2024"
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


# Well-known companies that are NOT in the corpus; used to say so explicitly instead of
# silently ignoring them (audit finding). spaCy ORG entities are checked as well.
UNCOVERED_COMPANIES = ["Amazon", "Tesla", "Alphabet", "Google", "Meta", "Facebook", "Oracle", "IBM", "Netflix",
                       "Cisco", "Adobe", "Salesforce", "Samsung", "TSMC", "Broadcom", "Costco", "Nike", "Micron",
                       "Texas Instruments", "Sony", "Dell", "HP", "Uber", "Coca-Cola", "Pfizer", "JPMorgan"]


# Words spaCy tags as organisations that are metrics, roles or filing terms (audit RC12: "EPS" was reported
# as a company outside the corpus)
NOT_COMPANIES = {"sec", "gaap", "non-gaap", "edgar", "fiscal", "the sec", "sec edgar", "eps", "diluted eps", "r&d", "ceo",
                 "cfo", "coo", "ai", "xbrl", "usd", "ebitda", "capex", "10-k", "10-q", "8-k", "fy"}


def corpus_entity_names():
    """Lower-case names of all entities in the relation table (subsidiaries, acquired companies, people)."""
    if getattr(corpus_entity_names, "cache", None) is None:
        import sqlite3
        names = set()
        try:
            with sqlite3.connect(str(config.DATABASE_PATH)) as connection:
                for subject, obj in connection.execute("SELECT subject, object FROM relations WHERE relation IN ('ACQUIRED', 'SUBSIDIARY_OF')"):
                    names |= {str(subject).lower(), str(obj).lower()}
        except sqlite3.Error:
            pass
        corpus_entity_names.cache = names
    return corpus_entity_names.cache


def is_corpus_entity(name):
    """True if the name occurs in the corpus's relation table (e.g. 'Mellanox' -> 'Mellanox Technologies, Ltd'); audit RC12."""
    lowered = name.lower()
    if len(lowered) < 4:
        return False
    pattern = re.compile(rf"(?:^|\s){re.escape(lowered)}\b")
    return any(pattern.search(known) for known in corpus_entity_names())


def find_unknown_companies(query):
    """Company names in the query that are not part of the corpus."""
    unknown = [name for name in UNCOVERED_COMPANIES if re.search(rf"\b{re.escape(name)}\b", query, re.I)]
    try:
        from finvest.nlp.entities import load_spacy, normalise_org
        for entity in load_spacy()(query).ents:
            name = entity.text.strip(" .,").removesuffix("'s")
            if entity.label_ == "ORG" and not normalise_org(name) and name not in unknown and len(name) > 2 \
                    and name.lower() not in NOT_COMPANIES and name[0].isupper() and not is_corpus_entity(name):
                unknown.append(name)
    except Exception:
        pass
    return unknown


_FY_PREFIX = r"(?:fiscal\s+(?:years?\s+)?|FY\s?)?"
# "2021 to 2024", "from fiscal 2021 through fiscal 2024", "FY2021-FY2024", "between 2022 and 2024"
RANGE_PATTERN = re.compile(rf"{_FY_PREFIX}(20\d\d)\s*(?:to|through|thru|until|-|\u2013)\s*{_FY_PREFIX}(20\d\d)(?![\d-])"
                           rf"|between\s+{_FY_PREFIX}(20\d\d)\s+and\s+{_FY_PREFIX}(20\d\d)", re.IGNORECASE)
MAX_RANGE_YEARS = 6
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
# "fiscal year ended September 2022", "the quarter that ended in December 2022", "quarter ended April 30, 2023"
PERIOD_END_PATTERN = re.compile(
    r"\b(?:fiscal\s+)?(year|quarter|three months|twelve months|period|weeks?)\s+(?:that\s+)?(?:ended|ending|ends)\s+"
    r"(?:in\s+|on\s+)?(" + "|".join(MONTHS) + r")\s+(?:(\d{1,2}),?\s+)?(20\d\d)", re.IGNORECASE)


def find_year_ranges(query):
    """Year ranges written in the question, expanded: '2021 to 2024' -> [2021, 2022, 2023, 2024]."""
    years = set()
    for match in RANGE_PATTERN.finditer(query):
        first, last = (match.group(1), match.group(2)) if match.group(1) else (match.group(3), match.group(4))
        first, last = int(first), int(last)
        if 0 < last - first <= MAX_RANGE_YEARS:      # implausible spans keep only their end points
            years |= set(range(first, last + 1))
    return years


def find_years(query):
    """
    Years mentioned in the question, with written ranges expanded (audit RC6: "2021 to 2024" used to
    give only 2021 and 2024, so the middle years were never retrieved).
    """
    years = {int(year) for year in YEAR_PATTERN.findall(query)}
    years |= {2000 + int(short) for short in SHORT_FY_PATTERN.findall(query)}
    years |= find_year_ranges(query)
    return sorted(years)


def resolve_periods(query, companies=None):
    """
    Periods the question defines by an END DATE, mapped onto each named company's fiscal calendar
    (audit RC5). "Qualcomm ... quarter that ended in December 2022" -> fiscal 2023, Q1.
    Returns [{"ticker", "fiscal_year", "quarter" (None for a year), "phrase"}]; [] when the question
    defines no such period or the company's fiscal calendar is unknown (nothing is guessed).
    """
    from finvest.investigation.facts import resolve_period_end

    companies = find_companies(query) if companies is None else companies
    periods = []
    for match in PERIOD_END_PATTERN.finditer(query):
        month = MONTHS.index(match.group(2).lower()) + 1
        for ticker in companies:
            resolved = resolve_period_end(ticker, match.group(1), int(match.group(4)), month, match.group(3))
            if resolved:
                periods.append({"ticker": ticker, "fiscal_year": resolved[0], "quarter": resolved[1], "phrase": match.group(0)})
    return periods


def find_quarters(query):
    quarters = set()
    for number, word in QUARTER_PATTERN.findall(query):
        quarters.add(int(number) if number else QUARTER_WORDS[word.lower()])
    return sorted(quarters)


SECTOR_WORDS = {"semiconductor": r"chip\w*|semiconductor\w*", "retail": r"retail\w*|store chain|discounter",
                "technology": r"tech|technology|software"}
_SECTOR = "|".join(f"(?P<{name}>{pattern})" for name, pattern in SECTOR_WORDS.items())
# "Which retailer ...", "which chip makers ..."
SECTOR_QUESTION = re.compile(rf"\b(?:which|what)\s+(?:[a-z-]+\s+)?(?:{_SECTOR})(?:\s+(?:compan\w*|makers?|firms?|groups?))?\b", re.I)
# "the chip company headquartered in Santa Clara", "the retailer": a company described but not named
DESCRIBED_COMPANY = re.compile(rf"\bthe\s+(?:[a-z-]+\s+)?(?:(?:{_SECTOR})\s+(?:company|maker|firm|giant|group)|chipmaker|retailer)\b", re.I)
RELATIVE_TIME = re.compile(r"\b(?:last|this|past|previous|current|most recent)\s+(?:fiscal\s+)?(?:year|quarter)\b|\brecently\b|\bcurrently\b", re.I)


def sector_of(match):
    return next(name for name, value in match.groupdict().items() if value) if match.groupdict() and any(match.groupdict().values()) \
        else ("semiconductor" if "chip" in match.group(0).lower() else "retail")


def find_ambiguity(query, companies, years):
    """
    Audit RC14: questions that do not say which company or which period they mean.
      * described_company: "the chip company headquartered in Santa Clara" - several corpus companies fit, and the
        corpus does not store headquarters, so the system asks for the name instead of guessing.
      * relative_time: "last year" without a year - the corpus has no reference date; the latest fiscal year is
        assumed and the answer says so.
    """
    notes = {}
    described = DESCRIBED_COMPANY.search(query)
    if described and not companies:
        sector = sector_of(described)
        notes["described_company"] = {"phrase": described.group(0), "candidates": list(config.SECTORS.get(sector, []))}
    if RELATIVE_TIME.search(query) and not years:
        notes["relative_time"] = RELATIVE_TIME.search(query).group(0)
    return notes


def analyse(query):
    companies = find_companies(query)
    sector_question = SECTOR_QUESTION.search(query)
    if sector_question and not companies:
        # "Which retailer said ..." -> the answer can only be one of the corpus's retailers
        companies = list(config.SECTORS.get(sector_of(sector_question), []))
    periods = resolve_periods(query, companies)
    years, quarters = find_years(query), find_quarters(query)
    if periods:
        # the calendar year inside "quarter ended December 2022" is not the fiscal year asked about
        text_without_dates = PERIOD_END_PATTERN.sub(" ", query)
        years = sorted(set(find_years(text_without_dates)) | {p["fiscal_year"] for p in periods})
        quarters = sorted(set(quarters) | {p["quarter"] for p in periods if p["quarter"]})
    return {
        "companies": companies,
        "years": years,
        "quarters": quarters,
        "periods": periods,
        "has_temporal_words": bool(TEMPORAL_WORDS.search(query)),
        "has_relation_words": bool(RELATION_WORDS.search(query)),
        "quoted_terms": re.findall(r'"([^"]+)"', query),
        "unknown_companies": find_unknown_companies(query),
        "ambiguity": find_ambiguity(query, find_companies(query), years),
    }
