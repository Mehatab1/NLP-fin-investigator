"""
Download the document collection from SEC EDGAR (public US government data).

What is downloaded for every company in finvest/config.py:
  1. Quarterly earnings press releases: exhibit 99.1 of 8-K filings that report
     "Item 2.02 Results of Operations and Financial Condition"   -> HTML
  2. Lists of subsidiaries: exhibit 21 of 10-K annual reports       -> HTML
  3. Structured XBRL "company facts" (revenue, net income, ...) for every
     fiscal year, rewritten as one small JSON document per year       -> JSON

Every file is recorded in data/manifest.csv with its source URL, so the
collection can be rebuilt by anyone (reproducibility requirement).

SEC fair-access rules: at most 10 requests per second and a User-Agent that
names the requester. Put your contact in .env as SEC_USER_AGENT.

Run from the project root:
    python -m scripts.download_edgar
"""

import csv
import json
import os
import time

import requests

from finvest import config

REQUEST_PAUSE_SECONDS = 0.2  # 5 requests per second, well below the SEC limit

# XBRL concepts we turn into JSON documents. Companies use different tags for
# revenue, so we try several and keep the first one that exists.
XBRL_CONCEPTS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "diluted_eps": ["EarningsPerShareDiluted"],
    "research_and_development": ["ResearchAndDevelopmentExpense"],
}


def load_user_agent():
    """Read SEC_USER_AGENT from the .env file or the environment."""
    env_file = config.PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("SEC_USER_AGENT="):
                return line.split("=", 1)[1].strip().strip('"')
    user_agent = os.environ.get("SEC_USER_AGENT")
    if not user_agent:
        raise SystemExit("Please set SEC_USER_AGENT in .env (see .env.example).")
    return user_agent


class EdgarClient:
    """A tiny polite HTTP client for SEC EDGAR."""

    def __init__(self, user_agent):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    def get(self, url):
        """Download a URL, pausing first so we never exceed the rate limit."""
        time.sleep(REQUEST_PAUSE_SECONDS)
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        return response

    def get_json(self, url):
        return self.get(url).json()


def list_filings(client, cik):
    """Return the company's recent filings as a list of dictionaries."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    data = client.get_json(url)
    recent = data["filings"]["recent"]
    filings = []
    for index in range(len(recent["form"])):
        filings.append({
            "form": recent["form"][index],
            "filing_date": recent["filingDate"][index],
            "report_date": recent["reportDate"][index],
            "accession": recent["accessionNumber"][index],
            "items": recent["items"][index],
        })
    return filings


def find_exhibit(client, cik, accession, exhibit_types):
    """
    Open the filing's index page and return the URL of the first document whose
    official exhibit type (the "Type" column, e.g. "EX-99.1" or "EX-21.1")
    starts with one of 'exhibit_types'. File names differ between companies,
    but the exhibit type is standardised by the SEC, so we rely on it.
    """
    from bs4 import BeautifulSoup

    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
    index_page = client.get(f"{folder}/{accession}-index.html").text
    soup = BeautifulSoup(index_page, "lxml")
    for wanted in exhibit_types:  # try the preferred type first
        for row in soup.find_all("tr"):
            cells = row.find_all("td")
            if len(cells) < 4:
                continue
            document_type = cells[3].get_text(strip=True).upper()
            link = cells[2].find("a")
            if link is None or not document_type.startswith(wanted):
                continue
            href = link["href"].split("?doc=")[-1]  # inline-XBRL viewer links
            if href.lower().endswith((".htm", ".html")):
                return "https://www.sec.gov" + href
    return None


def in_date_range(date_text):
    return config.START_DATE <= date_text <= config.END_DATE


def download_press_releases_and_subsidiaries(client, ticker, cik, manifest_rows):
    html_dir = config.RAW_DIR / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    for filing in list_filings(client, cik):
        if not in_date_range(filing["filing_date"]):
            continue

        is_earnings_8k = filing["form"] == "8-K" and "2.02" in filing["items"]
        is_annual_report = filing["form"] == "10-K"
        if not (is_earnings_8k or is_annual_report):
            continue

        if is_earnings_8k:
            prefixes, doc_type = ["EX-99.1", "EX-99"], "earnings_release"
        else:
            prefixes, doc_type = ["EX-21"], "subsidiary_list"

        try:
            exhibit_url = find_exhibit(client, cik, filing["accession"], prefixes)
        except requests.HTTPError as error:
            print(f"  skipped {filing['accession']}: {error}")
            continue
        if exhibit_url is None:
            print(f"  no exhibit found in {filing['accession']} ({filing['form']})")
            continue

        file_name = f"{ticker}_{filing['filing_date']}_{doc_type}.htm"
        local_path = html_dir / file_name
        if not local_path.exists():
            local_path.write_bytes(client.get(exhibit_url).content)
        print(f"  {file_name}")

        manifest_rows.append({
            "file": str(local_path.relative_to(config.DATA_DIR)),
            "ticker": ticker,
            "form": filing["form"],
            "doc_type": doc_type,
            "filing_date": filing["filing_date"],
            "period_end": filing["report_date"],
            "source_url": exhibit_url,
            "origin": "SEC EDGAR (original)",
        })


def pick_annual_values(facts, tag_options):
    """
    From the XBRL facts, keep one value per fiscal year, taken from the 10-K
    that first reported it (so later restatements do not overwrite it).
    Companies switch tags over time (e.g. "Revenues" vs
    "RevenueFromContractWithCustomerExcludingAssessedTax"), so for every year
    we use the first tag in 'tag_options' that has a value for that year.
    Returns {fiscal_year: {"value", "unit", "period_end", "filed", "xbrl_tag"}}.
    """
    us_gaap = facts["facts"].get("us-gaap", {})
    combined = {}
    for tag in tag_options:
        if tag not in us_gaap:
            continue
        values_by_year = {}
        for unit, entries in us_gaap[tag]["units"].items():
            for entry in entries:
                if entry.get("form") != "10-K" or entry.get("fp") != "FY":
                    continue
                # A full-year value covers roughly 12 months
                if "start" in entry:
                    days = (time.mktime(time.strptime(entry["end"], "%Y-%m-%d"))
                            - time.mktime(time.strptime(entry["start"], "%Y-%m-%d"))) / 86400
                    if days < 300:
                        continue
                fiscal_year = int(entry["end"][:4])
                already = values_by_year.get(fiscal_year)
                if already is None or entry["filed"] < already["filed"]:
                    values_by_year[fiscal_year] = {
                        "value": entry["val"], "unit": unit,
                        "period_end": entry["end"], "filed": entry["filed"], "xbrl_tag": tag,
                    }
        for year, record in values_by_year.items():
            combined.setdefault(year, record)   # earlier tags in the list win
    return combined


def download_company_facts(client, ticker, cik, manifest_rows):
    json_dir = config.RAW_DIR / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    facts = client.get_json(url)

    per_year = {}
    for metric, tag_options in XBRL_CONCEPTS.items():
        for year, record in pick_annual_values(facts, tag_options).items():
            per_year.setdefault(year, {})[metric] = record

    first_year = int(config.START_DATE[:4])
    last_year = int(config.END_DATE[:4])
    for year, metrics in sorted(per_year.items()):
        if not first_year <= year <= last_year:
            continue
        period_end = max(record["period_end"] for record in metrics.values())
        document = {
            "company": config.COMPANIES[ticker]["name"],
            "ticker": ticker,
            "document_type": "xbrl_annual_facts",
            "fiscal_year_end": period_end,
            "source": url,
            "metrics": metrics,
        }
        file_name = f"{ticker}_FY{year}_facts.json"
        local_path = json_dir / file_name
        local_path.write_text(json.dumps(document, indent=2), encoding="utf-8")
        print(f"  {file_name}")
        manifest_rows.append({
            "file": str(local_path.relative_to(config.DATA_DIR)),
            "ticker": ticker,
            "form": "XBRL",
            "doc_type": "financial_facts",
            "filing_date": max(record["filed"] for record in metrics.values()),
            "period_end": period_end,
            "source_url": url,
            "origin": "SEC EDGAR XBRL API (restructured to one JSON per fiscal year)",
        })


def main():
    client = EdgarClient(load_user_agent())
    manifest_rows = []
    for ticker, info in config.COMPANIES.items():
        print(f"{ticker}:")
        download_press_releases_and_subsidiaries(client, ticker, info["cik"], manifest_rows)
        download_company_facts(client, ticker, info["cik"], manifest_rows)

    manifest_path = config.DATA_DIR / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"\nSaved {len(manifest_rows)} documents. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
