"""
Turn documents of different formats into plain text.

Supported formats (requirement A: "at least three document formats"):
    .htm / .html  - SEC press releases and exhibits (BeautifulSoup)
    .pdf          - PDF files (PyMuPDF)
    .txt          - plain text
    .docx         - Word documents (python-docx)
    .json         - structured XBRL financial facts, turned into sentences

Why turn JSON into sentences? Retrieval models and NLI models work on natural
language. "Apple revenue for the fiscal year ending 2023-09-30 was
383,285,000,000 USD" can be matched by both BM25 and embeddings, while a raw
JSON tree cannot.
"""

import json
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

SUPPORTED_EXTENSIONS = {".htm", ".html", ".pdf", ".txt", ".docx", ".json"}


def parse_html(path):
    """Extract visible text from an HTML file, keeping table rows on one line."""
    raw = Path(path).read_bytes()
    soup = BeautifulSoup(raw, "lxml")

    # Scripts and styles are not content
    for tag in soup(["script", "style"]):
        tag.decompose()

    # Put each table row on its own line with cells separated by " | ",
    # so financial tables stay readable after conversion.
    for row in soup.find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])]
        cells = [cell for cell in cells if cell and cell not in {"$", ")", "%"}]
        row.replace_with(soup.new_string("\n" + " | ".join(cells) + "\n"))

    text = soup.get_text("\n")
    return text


def parse_pdf(path):
    """Extract text from every page of a PDF."""
    import pymupdf  # imported here so the rest works even without PyMuPDF

    pages = []
    with pymupdf.open(path) as document:
        for page in document:
            pages.append(page.get_text())
    return "\n".join(pages)


def parse_txt(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def parse_docx(path):
    """Read paragraphs and table cells from a Word document."""
    import docx

    document = docx.Document(path)
    lines = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(lines)


METRIC_NAMES = {
    "revenue": "total revenue",
    "net_income": "net income",
    "operating_income": "operating income",
    "diluted_eps": "diluted earnings per share",
    "research_and_development": "research and development expense",
}


def format_number(value, unit):
    if unit == "USD":
        return f"{value:,.0f} USD (about {value / 1e9:,.2f} billion USD)"
    if unit == "USD/shares":
        return f"{value:.2f} USD per share"
    return f"{value} {unit}"


def parse_json(path):
    """Turn an XBRL facts document (see scripts/download_edgar.py) into sentences."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("document_type") != "xbrl_annual_facts":
        # Unknown JSON: fall back to a readable dump of all key/value pairs
        return json.dumps(data, indent=1)

    from finvest.ingestion.metadata import fiscal_year_label

    company = data["company"]
    end = date.fromisoformat(data["fiscal_year_end"])
    label = fiscal_year_label(data["ticker"], end)
    # The company's own fiscal-year name is written out, so that a question
    # about "fiscal 2023" matches lexically and the period is unambiguous.
    lines = [f"{company} ({data['ticker']}) annual financial facts for fiscal {label} "
             f"(fiscal year ending {data['fiscal_year_end']}), reported in Form 10-K."]
    for metric, record in data["metrics"].items():
        name = METRIC_NAMES.get(metric, metric)
        lines.append(
            f"{company} ({data['ticker']}) {name} for fiscal {label} (fiscal year ending {record['period_end']}) was "
            f"{format_number(record['value'], record['unit'])}, as filed on {record['filed']}."
        )
    return "\n".join(lines)


PARSERS = {
    ".htm": parse_html,
    ".html": parse_html,
    ".pdf": parse_pdf,
    ".txt": parse_txt,
    ".docx": parse_docx,
    ".json": parse_json,
}


def parse_document(path):
    """Pick the right parser from the file extension and return plain text."""
    extension = Path(path).suffix.lower()
    if extension not in PARSERS:
        raise ValueError(f"Unsupported format '{extension}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    return PARSERS[extension](path)
