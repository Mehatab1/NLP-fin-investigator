"""
Answers to risk questions from the table of classified 10-K risk factors.

Supported question types
  * which companies disclosed <category> risks (optionally in a year)
  * classify the risks of a company / of all companies by category
  * how did <company>'s risk disclosures change between <year A> and <year B>
    (new and removed risk-factor titles, change in counts per category)

Answers are computed by code from the risk table; every listed risk factor is quoted by
its title with the source document, so each statement can be traced.
"""

import re
from collections import Counter, defaultdict

from finvest.retrieval import query_analysis

CATEGORY_WORDS = {
    "cybersecurity": r"cyber|security breach|data breach|hack|privacy",
    "supply_chain": r"supply|supplier|component|raw material|manufactur|shortage",
    "regulatory_legal": r"regulat|legal|litigation|law|compliance|antitrust",
    "macroeconomic_geopolitical": r"macro|economic|geopolit|inflation|pandemic|war\b",
    "competition_market": r"competi|market risk|demand",
    "operational": r"operational|operations",
    "financial": r"financial risk|liquidity|tax|currency|debt",
}
SHORT = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel",
         "QCOM": "Qualcomm", "WMT": "Walmart", "TGT": "Target"}


def similar(a, b):
    """Token Jaccard similarity of two risk titles (used to match titles across years)."""
    set_a, set_b = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    return len(set_a & set_b) / max(len(set_a | set_b), 1)


def is_risk_question(question):
    return bool(re.search(r"\brisks?\b", question, re.I))


def answer(database, question, max_titles=2):
    """Return (answer text, risk rows used) or None if the risk table is empty."""
    risks = database.risks()
    if not risks:
        return None
    analysis = query_analysis.analyse(question)
    companies = analysis["companies"] or sorted({r["ticker"] for r in risks})
    years = analysis["years"]
    categories = [c for c, pattern in CATEGORY_WORDS.items() if re.search(pattern, question, re.I)]
    rows = [r for r in risks if r["ticker"] in companies]
    lines, used = [], []

    if re.search(r"\b(chang\w*|evolv\w*|differ\w*|compare\w*|new)\b", question, re.I) and len(years) >= 2:
        first, last = min(years), max(years)
        for ticker in companies:
            old = [r for r in rows if r["ticker"] == ticker and r["filing_year"] == first]
            new = [r for r in rows if r["ticker"] == ticker and r["filing_year"] == last]
            if not old or not new:
                lines.append(f"{SHORT[ticker]}: no risk-factor section for both {first} and {last} is in the corpus.")
                continue
            added = [r for r in new if max(similar(r["title"], o["title"]) for o in old) < 0.5]
            removed = [r for r in old if max(similar(r["title"], n["title"]) for n in new) < 0.5]
            count_old, count_new = Counter(r["category"] for r in old), Counter(r["category"] for r in new)
            changes = [f"{c.replace('_', ' ')} {count_old[c]}->{count_new[c]}" for c in sorted(set(count_old) | set(count_new))
                       if count_old[c] != count_new[c]]
            lines.append(f"{SHORT[ticker]}'s 10-K risk factors: {len(old)} in the {first} filing ({old[0]['file_name']}) and "
                         f"{len(new)} in the {last} filing ({new[0]['file_name']}). Changes by category (classified): "
                         f"{', '.join(changes) if changes else 'none'}.")
            for r in added[:max_titles + 1]:
                lines.append(f"New in {last}: \"{r['title']}\" [{r['category'].replace('_', ' ')}].")
                used.append(r)
            for r in removed[:max_titles]:
                lines.append(f"No longer present in {last}: \"{r['title']}\".")
                used.append(r)
        return " ".join(lines), used

    if years:
        rows = [r for r in rows if r["filing_year"] in years] or rows
    if categories:
        rows = [r for r in rows if r["category"] in categories]
    by_company = defaultdict(list)
    for r in rows:
        by_company[r["ticker"]].append(r)
    if not by_company:
        return (f"No risk factors of the requested category were found for {', '.join(SHORT[c] for c in companies)} "
                f"in the 10-K risk sections of the corpus.", [])
    for ticker, items in sorted(by_company.items()):
        per_year = Counter(r["filing_year"] for r in items)
        per_category = Counter(r["category"] for r in items)
        summary = ", ".join(f"{c.replace('_', ' ')} {n}" for c, n in per_category.most_common())
        lines.append(f"{SHORT[ticker]} ({', '.join(f'{y} 10-K: {n}' for y, n in sorted(per_year.items()))} risk factors; "
                     f"by category: {summary}).")
        for r in sorted(items, key=lambda r: -r["score"])[:max_titles]:
            lines.append(f"Example [{r['category'].replace('_', ' ')}, {r['filing_year']} 10-K]: \"{r['title']}\" ({r['file_name']}).")
            used.append(r)
    lines.append("Categories are assigned by a zero-shot NLI classifier (evaluated against the companies' own "
                 "section headers, see the report).")
    return " ".join(lines), used
