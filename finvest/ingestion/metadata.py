"""
Metadata extraction: company, dates and reporting periods.

Metadata makes temporal queries possible ("revenue in fiscal 2023") and is the
key to telling a genuine contradiction from a difference in reporting period
(requirement E). Values come from the file name / manifest when available and
are otherwise detected in the text with regular expressions.
"""

import re

from finvest import config

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"

# "fiscal 2024", "fiscal year 2024", "FY2024", "FY24"
FISCAL_YEAR_PATTERN = re.compile(r"\b(?:fiscal(?: year)?\s+|FY\s?)'?(\d{2,4})\b", re.IGNORECASE)
# "first quarter", "Q3", "third quarter of fiscal 2024"
QUARTER_PATTERN = re.compile(r"\b(?:(first|second|third|fourth) quarter|Q([1-4]))\b", re.IGNORECASE)
DATE_PATTERN = re.compile(rf"\b(?:{MONTHS}) \d{{1,2}}, (\d{{4}})\b")
ISO_DATE_PATTERN = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
FILE_DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")
QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def normalise_year(text):
    year = int(text)
    return 2000 + year if year < 100 else year


def detect_company(text, file_name=""):
    """Return the ticker of the company the document is about."""
    upper_name = file_name.upper()
    for ticker in config.COMPANIES:
        if upper_name.startswith(ticker + "_"):
            return ticker
    # Otherwise: the company named most often in the first part (whole words only, so that "intelligence"
    # does not count as Intel and "a target" does not count as Target)
    from finvest.nlp.entities import find_company_mentions
    counts = {}
    for _, ticker in find_company_mentions(text[:5000]):
        counts[ticker] = counts.get(ticker, 0) + 1
    best_ticker, best_count = None, 0
    for ticker in config.COMPANIES:
        if counts.get(ticker, 0) > best_count:
            best_ticker, best_count = ticker, counts[ticker]
    return best_ticker


def detect_fiscal_years(text):
    """All fiscal years mentioned, e.g. {2023, 2024}."""
    return sorted({normalise_year(match) for match in FISCAL_YEAR_PATTERN.findall(text)
                   if 2000 <= normalise_year(match) <= 2099})


def detect_quarters(text):
    quarters = set()
    for word, number in QUARTER_PATTERN.findall(text):
        quarters.add(QUARTER_WORDS[word.lower()] if word else int(number))
    return sorted(quarters)


def detect_document_date(text, file_name=""):
    """Prefer the date in the file name, otherwise the first date in the text."""
    match = FILE_DATE_PATTERN.search(file_name)
    if match:
        return match.group(1)
    match = ISO_DATE_PATTERN.search(text[:3000])
    if match:
        return match.group(0)
    match = re.search(rf"\b({MONTHS}) (\d{{1,2}}), (\d{{4}})\b", text[:3000])
    if match:
        month = MONTHS.split("|").index(match.group(1)) + 1
        return f"{match.group(3)}-{month:02d}-{int(match.group(2)):02d}"
    return None


def extract_metadata(text, file_name=""):
    """Return a dictionary of metadata for one document."""
    fiscal_years = detect_fiscal_years(text[:4000])
    return {
        "ticker": detect_company(text, file_name),
        "document_date": detect_document_date(text, file_name),
        "fiscal_years": fiscal_years,
        "quarters": detect_quarters(text[:2000]),
        "primary_fiscal_year": fiscal_years[-1] if fiscal_years else None,
    }


def chunk_period(chunk_text):
    """Fiscal year and quarter mentioned inside a single chunk (may be None)."""
    years = detect_fiscal_years(chunk_text)
    quarters = detect_quarters(chunk_text)
    return (years[-1] if years else None, quarters[0] if quarters else None)


def fiscal_year_label(ticker, period_end):
    """
    Convert a fiscal-year END date (datetime.date) into the company's own
    fiscal-year name. Most companies name the fiscal year after the calendar
    year in which it ends (Apple FY2024 ends Sept 2024; NVIDIA and Walmart
    FY2024 end in January 2024). Target names it after the year in which it
    STARTS: the year ending 3 February 2024 is Target's "fiscal 2023".
    Getting this wrong would create false contradictions (a terminology /
    period difference, not a conflict).
    """
    if ticker == "TGT" and period_end.month <= 2:
        return period_end.year - 1
    return period_end.year
