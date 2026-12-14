"""
Download the "Risk Factors" section (Item 1A) of 10-K annual reports.

For every company, the 10-K filed in 2022 and the 10-K filed in 2024 are fetched from
SEC EDGAR and the text between the "Item 1A. Risk Factors" heading and the next item
("Item 1B. Unresolved Staff Comments", or "Item 1C"/"Item 2") is saved as one TXT
document per filing. Some companies print the item headings twice (table of contents
and body); the longest span is the body.

The documents are appended to data/manifest.csv with doc_type "risk_factors".

Run from the project root:  python -m scripts.download_risk_factors
"""

import csv
import re

from finvest import config
from finvest.ingestion.parsers import parse_html
from finvest.ingestion.preprocessing import clean_text
from scripts.download_edgar import EdgarClient, load_user_agent

FILING_YEARS = ["2022", "2024"]
# Headings are sometimes split over several lines by the HTML styling ("ITEM 1A. R" / "ISK FACTORS"),
# so any line starting with "Item 1A" is a candidate; the longest span to the next item is the body.
START = re.compile(r"^\s*item\s*1a\b", re.I)
END = re.compile(r"^\s*(item\s*(?:1b|1c|[2-9][a-c]?|1[0-6])\b|unresolved staff comments|properties\s*$|"
                 r"legal proceedings\s*$|quantitative and qualitative disclosures|other key information\s*$)", re.I)
FALLBACK_START = re.compile(r"^\s*risk\s+factors\s*$", re.I)


def ten_k_filings(client, cik):
    data = client.get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    recent = data["filings"]["recent"]
    filings = []
    for i, form in enumerate(recent["form"]):
        if form == "10-K" and recent["filingDate"][i][:4] in FILING_YEARS:
            filings.append({"filing_date": recent["filingDate"][i], "accession": recent["accessionNumber"][i],
                            "primary": recent["primaryDocument"][i], "report_date": recent["reportDate"][i]})
    chosen = {}
    for filing in sorted(filings, key=lambda f: f["filing_date"]):
        chosen.setdefault(filing["filing_date"][:4], filing)   # first 10-K of each year
    return list(chosen.values())


def extract_item_1a(text):
    """
    Return the Risk Factors section. Every "Item 1A" line (and, as a fallback, a stand-alone
    "Risk Factors" heading) is a candidate start; the section ends at the next item heading.
    Table-of-contents entries and cross-references give short spans, so the longest span with
    a "risk" heading nearby is the section body.
    """
    lines = text.splitlines()
    ends = [i for i, line in enumerate(lines) if END.match(line)]

    def span_from(start):
        following = [end for end in ends if end > start + 5]
        return start, (following[0] if following else min(len(lines), start + 1500))

    def words(span):
        return sum(len(line.split()) for line in lines[span[0]:span[1]])

    candidates = [i for i, line in enumerate(lines)
                  if START.match(line) and "riskfactors" in re.sub(r"\s", "", "".join(lines[i:i + 3])).lower()]
    candidates += [i for i, line in enumerate(lines) if FALLBACK_START.match(line)]
    spans = [span_from(start) for start in candidates]
    spans = [span for span in spans if 1500 <= words(span) <= 40000]
    if not spans:
        return ""
    best = max(spans, key=words)
    return "\n".join(lines[best[0]:best[1]])


def main():
    client = EdgarClient(load_user_agent())
    out_dir = config.RAW_DIR / "risk"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(config.DATA_DIR / "manifest.csv", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["doc_type"] != "risk_factors"]
    added = []
    for ticker, info in config.COMPANIES.items():
        for filing in ten_k_filings(client, info["cik"]):
            folder = f"https://www.sec.gov/Archives/edgar/data/{int(info['cik'])}/{filing['accession'].replace('-', '')}"
            url = f"{folder}/{filing['primary']}"
            html_path = out_dir / f"{ticker}_{filing['filing_date']}_10K.htm"
            if not html_path.exists():
                html_path.write_bytes(client.get(url).content)
            section = clean_text(extract_item_1a(parse_html(html_path)))
            words = len(section.split())
            if words < 1500:
                print(f"  {ticker} {filing['filing_date']}: Item 1A not found ({words} words) - skipped")
                continue
            txt_path = out_dir / f"{ticker}_{filing['filing_date']}_risk_factors.txt"
            txt_path.write_text(section, encoding="utf-8")
            print(f"  {ticker} {filing['filing_date']}: {words} words")
            added.append({"file": str(txt_path.relative_to(config.DATA_DIR)), "ticker": ticker, "form": "10-K",
                          "doc_type": "risk_factors", "filing_date": filing["filing_date"],
                          "period_end": filing["report_date"], "source_url": url,
                          "origin": "SEC EDGAR 10-K, Item 1A extracted"})
    with open(config.DATA_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows + added)
    print(f"Added {len(added)} risk-factor documents.")


if __name__ == "__main__":
    main()
