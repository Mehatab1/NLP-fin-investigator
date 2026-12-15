"""
Risk intelligence: extraction and classification of disclosed risks.

Source: the "Risk Factors" section (Item 1A) of 10-K annual reports
(scripts/download_risk_factors.py).

1. Segmentation. Item 1A consists of company-defined SECTION HEADERS (e.g.
   "Legal and Regulatory Compliance Risks") and individual RISK FACTORS, each a
   one-sentence title followed by explanatory paragraphs. Short lines containing
   "risk" without a final full stop are section headers; sentences of 6-60 words
   followed by a longer paragraph are risk-factor titles.

2. Classification into 7 categories with a zero-shot NLI model: for every category
   the cross-encoder scores the hypothesis "This risk is about <description>." against
   the risk text; the category with the highest entailment probability wins. Zero-shot
   classification needs no labelled training data, which does not exist for this corpus.
   Baseline: a keyword lexicon.

3. Evaluation without hand labels: many companies group their risk factors under their
   own section headers. Headers that map unambiguously to one category (e.g.
   "Cybersecurity, Data Privacy, and Platform Abuse Risks") give an INDEPENDENT label
   written by the company itself (see evaluation/risk_eval.py).
"""

import re

CATEGORIES = {
    "cybersecurity": "cybersecurity, cyberattacks, data breaches, hacking or data privacy",
    "supply_chain": "suppliers, manufacturing capacity, components, sourcing or supply chain disruptions",
    "regulatory_legal": "laws, government regulation, litigation, investigations, intellectual property disputes or compliance",
    "macroeconomic_geopolitical": "economic conditions, inflation, interest rates, pandemics, wars, trade tensions or geopolitical events",
    "competition_market": "competition, customer demand, pricing, technological change or market acceptance of products",
    "operational": "business operations, employees, facilities, IT system failures, acquisitions or execution of strategy",
    "financial": "financial results, liquidity, debt, taxes, currency exchange rates, accounting or the stock price",
}

KEYWORDS = {
    "cybersecurity": ["cyber", "security breach", "hack", "malware", "ransomware", "data privacy", "personal data",
                      "breach"],
    "supply_chain": ["supplier", "supply chain", "manufactur", "component", "foundry", "sourcing", "shortage",
                     "logistics"],
    "regulatory_legal": ["regulat", "law", "litigation", "legal", "government", "compliance", "antitrust", "patent"],
    "macroeconomic_geopolitical": ["economic", "inflation", "interest rate", "pandemic", "covid", "geopolitical",
                                   "war", "tariff", "recession"],
    "competition_market": ["compet", "demand", "pricing", "market share", "customer", "technolog", "innovation"],
    "operational": ["employee", "personnel", "talent", "facilit", "outage", "acquisition", "integration", "execution",
                    "operations"],
    "financial": ["tax", "currency", "exchange rate", "debt", "liquidity", "stock price", "accounting", "impairment",
                  "credit"],
}

# Mapping of company section headers to categories (checked in this order)
HEADER_RULES = [
    ("cybersecurity", r"cyber|security|privacy|data protection"),
    ("supply_chain", r"supply|manufactur|sourcing|vendor"),
    ("regulatory_legal", r"legal|regulat|litigation|government|compliance|\blaws?\b|intellectual property"),
    ("macroeconomic_geopolitical", r"macro|economic|geopolitic|pandemic|covid|international operations"),
    ("operational", r"operation|personnel|employee|talent|acquisition|human capital|integration"),
    ("financial", r"financ|\btax|capital resources|liquidity|indebtedness|debt|stock|accounting"),
    ("competition_market", r"competit|industry|market|strateg|product|technolog|customer"),
]


def header_category(header):
    """
    Category implied by a company's own section header. Returns None when the header is
    generic ("General Risks", "Business Risks") or names two different categories
    ("Economic and Strategic Risks"): only unambiguous headers are used as labels.
    """
    if not header:
        return None
    header = re.sub(r"human capital", "personnel", header, flags=re.I)
    matches = {category for category, pattern in HEADER_RULES if re.search(pattern, header, re.I)}
    return matches.pop() if len(matches) == 1 else None


def is_section_header(line):
    words = line.split()
    return (1 <= len(words) <= 14 and re.search(r"\brisks?\b", line, re.I) and not line.rstrip().endswith(".")
            and line[0].isupper() and '"' not in line and "|" not in line
            and not line.lower().startswith(("see ", "risk factors")))


CONTINUATION_STARTS = ("therefore", "however", "in addition", "additionally", "for example", "also", "moreover",
                       "these", "this", "such", "as a result", "accordingly", "further", "if ", "while", "although")


def is_title(line, next_line):
    """
    A risk-factor title is one sentence of 6-40 words, shorter than the paragraph that follows,
    and does not start like a continuation of a paragraph ("Therefore, ...", "In addition, ...").
    """
    words = line.split()
    return (6 <= len(words) <= 40 and line.rstrip().endswith(".") and len(next_line.split()) >= 30
            and len(words) < len(next_line.split()) and not line.lower().startswith(CONTINUATION_STARTS)
            and line.count(". ") <= 1)


def segment_risks(text):
    """Split an Item 1A section into risk factors: [{"header", "title", "text"}]."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    risks, header, current = [], None, None
    for i, line in enumerate(lines):
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        if is_section_header(line) and not line.lower().startswith("item 1a"):
            header = line
            current = None
            continue
        if is_title(line, next_line):
            current = {"header": header, "title": line, "text": line}
            risks.append(current)
        elif current is not None and len(current["text"].split()) < 400:
            current["text"] += " " + line
    return [risk for risk in risks if len(risk["text"].split()) >= 40]


def document_risk_rows(text, document, chunks):
    """
    Risk-factor rows of ONE risk_factors document, used by scripts/build_risks.py (whole corpus) and by
    KnowledgeBase.add_document (one upload). document: dict with doc_id, ticker, document_date (or
    fiscal_year); chunks: the document's chunk rows (others are ignored). Each risk factor is linked to the
    chunk that contains the first words of its title (else the document's first chunk).
    Category and score are added by classify_rows.
    """
    doc_chunks = [c for c in chunks if c["doc_id"] == document["doc_id"]]
    if not doc_chunks:
        return []
    if document.get("document_date"):
        year = int(str(document["document_date"])[:4])
    elif document.get("fiscal_year"):
        year = int(document["fiscal_year"])
    else:
        raise ValueError("the document has no filing date or fiscal year")
    rows = []
    for item in segment_risks(text):
        probe = " ".join(item["title"].split()[:8])
        chunk_id = next((c["chunk_id"] for c in doc_chunks if probe in c["text"]), doc_chunks[0]["chunk_id"])
        rows.append({"doc_id": document["doc_id"], "chunk_id": chunk_id, "ticker": document["ticker"],
                     "filing_year": year, "header": item["header"], "header_category": header_category(item["header"]),
                     "title": item["title"], "text": item["text"], "keyword_category": keyword_classify(item["text"])})
    return rows


def classify_rows(rows):
    """Add the zero-shot NLI category and its probability to every risk-factor row (in place)."""
    for row, (category, score) in zip(rows, zero_shot_classify([row["text"] for row in rows])):
        row["category"], row["score"] = category, score
    return rows


def keyword_classify(text):
    lowered = text.lower()
    scores = {category: sum(lowered.count(word) for word in words) for category, words in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "operational"


def zero_shot_classify(texts, batch_size=64):
    """Return [(category, probability)] using the NLI cross-encoder (title + first 120 words)."""
    from finvest.nlp.nli import nli_scores

    pairs = []
    for text in texts:
        premise = " ".join(text.split()[:120])
        for description in CATEGORIES.values():
            pairs.append((premise, f"This risk is about {description}."))
    scores = nli_scores(pairs, batch_size=batch_size)
    results, names = [], list(CATEGORIES)
    for i in range(len(texts)):
        block = scores[i * len(names):(i + 1) * len(names)]
        entail = [s["entailment"] for s in block]
        best = max(range(len(names)), key=lambda j: entail[j])
        results.append((names[best], round(entail[best], 3)))
    return results
