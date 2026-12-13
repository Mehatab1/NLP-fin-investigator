"""
Dataset-wide questions answered from a table of all annual SEC figures (audit fix P1).

Retrieval returns the top-k passages for ONE question, so questions about the whole
dataset ("Which companies reported a net loss?", "Rank the companies by revenue in
2023", "Which companies grew revenue between 2022 and 2024?") cannot be answered by
retrieval alone. This module builds a small table from the XBRL fact documents
(company, metric, fiscal year, value) and answers such questions with exact
filtering, sorting and arithmetic. The answer text cites the fact passages, so the
normal verifier still checks it.

The module also provides a dataset-wide contradiction scan over ALL extracted
facts (press releases, XBRL facts and analyst notes), used for questions such as
"Identify inconsistent figures across reporting periods".
"""

import re
from collections import defaultdict

from finvest import config
from finvest.investigation import facts as fact_tools
from finvest.investigation.contradictions import analyse_facts, classify_pair, split_between
from finvest.retrieval import query_analysis

METRIC_WORDS = {
    "net loss": "net_income", "net income": "net_income", "profit": "net_income", "earnings per share": "diluted_eps",
    "eps": "diluted_eps", "operating loss": "operating_income", "operating income": "operating_income",
    "research and development": "research_and_development", "r&d": "research_and_development",
    "revenue": "revenue", "sales": "revenue",
}
SHORT = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel",
         "QCOM": "Qualcomm", "WMT": "Walmart", "TGT": "Target"}
DATASET_WORDS = re.compile(r"\b(which compan\w*|what compan\w*|all compan\w*|any compan\w*|in the dataset|"
                           r"rank\w*|list (?:all|the) compan\w*|across (?:all|the) compan\w*|each company)\b", re.I)
# Conditions that only the filing TEXT can answer ("said that theft hurt profitability", "changed its chief
# executive"): such questions are not dataset ranking questions even if they contain "which company" and a
# metric word (audit RC1)
TEXT_CONDITIONS = re.compile(r"\b(said|says|stat(?:e|ed|es)|warn\w*|mention\w*|describ\w*|blam\w*|attribut\w*|cit(?:e|ed|es)|"
                             r"explain\w*|why|because|chief executive|ceo|cfo|executive|appoint\w*|resign\w*|hired|"
                             r"acqui\w*|headquarter\w*|theft|lawsuit\w*|litigation)\b", re.I)
SCAN_WORDS = re.compile(r"\b(inconsisten\w*|conflict\w*|contradict\w*|discrepan\w*)\b", re.I)


class FactTable:
    def __init__(self, knowledge_base):
        self.rows = []
        for chunk in knowledge_base.database.all_chunks():
            if chunk["doc_type"] != "financial_facts":
                continue
            for fact in fact_tools.extract_facts(chunk):
                if fact["fiscal_year"] and not fact.get("segment"):
                    self.rows.append(fact)
        self.knowledge_base = knowledge_base

    def lookup(self, ticker, metric, year):
        for row in self.rows:
            if row["ticker"] == ticker and row["metric"] == metric and row["fiscal_year"] == year:
                return row
        return None

    # ------------------------------------------------------------------ dataset questions
    def answer(self, question):
        """Return (answer text, cited fact rows) for a dataset-wide question, or None."""
        lowered = question.lower()
        if not DATASET_WORDS.search(question) or SCAN_WORDS.search(question) or TEXT_CONDITIONS.search(question):
            return None
        # whole words only: "profit" must not match "profitability" (audit RC1)
        metric = next((m for word, m in METRIC_WORDS.items() if re.search(rf"\b{re.escape(word)}\b", lowered)), None)
        if metric is None:
            return None
        years = query_analysis.find_years(question)
        companies = query_analysis.find_companies(question) or list(SHORT)

        if re.search(r"\b(net loss|operating loss|negative|loss)\b", lowered):
            rows = [r for r in self.rows if r["metric"] == metric and r["value"] < 0 and r["ticker"] in companies
                    and (not years or r["fiscal_year"] in years)]
            if not rows:
                return (f"No company in the corpus reported a negative {metric.replace('_', ' ')} "
                        f"in the annual SEC figures{' for ' + ', '.join(map(str, years)) if years else ''}.", [])
            lines = [f"{SHORT[r['ticker']]} reported a {metric.replace('_', ' ')} of {fact_tools.format_value(r['value'], r['unit'])} "
                     f"(a loss) for fiscal {r['fiscal_year']}." for r in rows]
            return " ".join(lines), rows

        if re.search(r"\b(grew|growth|increas\w*|declin\w*|decreas\w*|fell)\b", lowered) and len(years) >= 2:
            first, last = min(years), max(years)
            lines, used = [], []
            for ticker in companies:
                a, b = self.lookup(ticker, metric, first), self.lookup(ticker, metric, last)
                if a and b and a["unit"] == "USD/share" and split_between(ticker, a.get("document_date"), b.get("document_date")):
                    lines.append(f"{SHORT[ticker]} {metric.replace('_', ' ')}: fiscal {first} and fiscal {last} are not directly "
                                 f"comparable because a stock split took effect between the filings.")
                    used += [a, b]
                    continue
                if a and b and a["value"]:
                    change = (b["value"] - a["value"]) / abs(a["value"]) * 100
                    word = "grew" if change > 0 else "declined"
                    lines.append(f"{SHORT[ticker]} {metric.replace('_', ' ')} {word} from {fact_tools.format_value(a['value'], a['unit'])} "
                                 f"in fiscal {first} to {fact_tools.format_value(b['value'], b['unit'])} in fiscal {last} ({change:+.1f}%).")
                    used += [a, b]
            return (" ".join(lines), used) if lines else None

        # Default: rank companies by the metric in one fiscal year
        year = years[-1] if years else max(r["fiscal_year"] for r in self.rows if r["fiscal_year"] <= 2024)
        rows = [self.lookup(ticker, metric, year) for ticker in companies]
        rows = sorted([r for r in rows if r], key=lambda r: r["value"], reverse=True)
        if not rows:
            return None
        sentences = [f"{SHORT[r['ticker']]} {metric.replace('_', ' ')} for fiscal {year} was "
                     f"{fact_tools.format_value(r['value'], r['unit'])}." for r in rows]
        order = " > ".join(SHORT[r["ticker"]] for r in rows)
        note = (f"Order (computed): {order}. Fiscal years end in different months for different companies "
                "(Apple and Qualcomm in September, Microsoft in June, NVIDIA, Walmart and Target in January/February).")
        if metric == "revenue" and any(r["ticker"] == "WMT" for r in rows):
            note += " Walmart's XBRL revenue tag is net sales."
        return " ".join(sentences) + " " + note, rows

    # ------------------------------------------------------------------ dataset-wide contradiction scan
    def scan_contradictions(self, ticker=None, same_document=False, max_items=10):
        """
        Extract facts from EVERY chunk and compare them per company and metric.
        same_document=True instead lists differing figures inside one document and explains them.
        """
        all_facts = []
        for chunk in self.knowledge_base.database.all_chunks():
            if ticker and chunk["ticker"] != ticker:
                continue
            all_facts += fact_tools.extract_facts(chunk)
        if same_document:
            by_document = defaultdict(list)
            for fact in all_facts:
                by_document[fact["file_name"]].append(fact)
            explained = defaultdict(int)
            examples = []
            for facts in by_document.values():
                for i, a in enumerate(facts):
                    for b in facts[i + 1:]:
                        if a["metric"] != b["metric"] or a["unit"] != b["unit"] or a["sentence"] == b["sentence"]:
                            continue
                        category, explanation = classify_pair(a, b)
                        if category == "genuine_contradiction":
                            # inside one document this usually means the extractor could not see the
                            # context (e.g. a figure from a table header); flagged for manual review
                            category = "unexplained_needs_review"
                        explained[category] += 1
                        if len(examples) < max_items and category != "consistent":
                            examples.append((category, explanation, a, b))
            return {"same_document_counts": dict(explained), "examples": examples}
        groups = defaultdict(list)
        for fact in all_facts:
            groups[(fact["ticker"], fact["metric"])].append(fact)
        genuine, counts = [], defaultdict(int)
        for facts in groups.values():
            report = analyse_facts(facts)
            genuine += report["genuine_contradictions"]
            for pair in report["explained_differences"]:
                counts[pair["category"]] += 1
            counts["consistent"] += len(report["consistent"])
        genuine.sort(key=lambda p: -p.get("nli_contradiction", 0))
        return {"genuine_contradictions": genuine[:max_items], "total_genuine": len(genuine),
                "explained_counts": dict(counts), "facts_compared": len(all_facts)}


def scan_answer(table, question):
    """Deterministic answer for dataset-wide contradiction questions (no single company)."""
    if not SCAN_WORDS.search(question):
        return None
    companies = query_analysis.find_companies(question)
    if len(companies) == 1 and not re.search(r"\b(across|all)\b", question, re.I):
        return None
    if re.search(r"same document|within (?:a|one|the same) (?:document|filing)", question, re.I):
        result = table.scan_contradictions(same_document=True)
        lines = [f"Figures for the same metric inside one document were compared ({sum(result['same_document_counts'].values())} pairs). "
                 f"By category: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(result['same_document_counts'].items())) + "."]
        lines.append("Differences inside one press release are explained by context (business segment vs company total, "
                     "quarter vs full year, GAAP vs non-GAAP); pairs the system cannot explain are listed as 'needs review', "
                     "never as genuine contradictions.")
        for category, explanation, a, b in result["examples"][:5]:
            lines.append(f"Example ({category.replace('_', ' ')}): {a['file_name']}: "
                         f"{fact_tools.format_value(a['value'], a['unit'])} vs {fact_tools.format_value(b['value'], b['unit'])} - {explanation}.")
        rows = [a for _, _, a, _ in result["examples"][:5]] + [b for _, _, _, b in result["examples"][:5]]
        return " ".join(lines), rows
    result = table.scan_contradictions(ticker=companies[0] if len(companies) == 1 else None)
    lines = [f"{result['facts_compared']} extracted figures were compared per company and metric. "
             f"Genuine contradictions (same company, metric, period, scope and basis): {result['total_genuine']}. "
             "Explained differences: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(result['explained_counts'].items())) + "."]
    rows = []
    for pair in result["genuine_contradictions"][:6]:
        a, b = pair["fact_a"], pair["fact_b"]
        lines.append(f"{a['ticker']} {a['metric'].replace('_', ' ')} {fact_tools.describe_period(a)}: "
                     f"{a['file_name']} reports {fact_tools.format_value(a['value'], a['unit'])}, "
                     f"{b['file_name']} reports {fact_tools.format_value(b['value'], b['unit'])}.")
        rows += [a, b]
    return " ".join(lines), rows
