"""
Contradiction and evidence intelligence (requirement E).

Given facts extracted from several documents, every pair of facts about the
same company and metric is classified by a decision procedure that checks the
reasons two numbers may legitimately differ BEFORE calling them a conflict:

    different company                    -> entity_difference
    different fiscal year or quarter     -> period_difference
    quarter vs full year                 -> scope_difference
    GAAP vs non-GAAP                     -> terminology_difference
    per-share figure across a stock split-> scope_difference (split-adjusted basis)
    same everything, values within 2 %   -> consistent (rounding)
    same everything, values differ > 2 % -> genuine_contradiction

The NLI model adds a second, text-based signal: for genuine contradictions we
report its contradiction probability for the two source sentences, and for
statements without numbers ("revenue grew" vs "revenue fell") NLI is the only
signal (see qualitative_conflicts).
"""

from itertools import combinations

from finvest.investigation.facts import describe_period, format_value
from finvest.nlp.nli import nli_scores

RELATIVE_TOLERANCE = 0.02

# Known stock splits that change per-share figures (company, fiscal year of the split).
# Values on different sides of a split are not comparable without adjustment.
KNOWN_SPLITS = {"NVDA": [2022, 2025], "WMT": [2025], "AAPL": [2021]}
# Effective dates of stock splits (public record). Per-share figures reported before and after
# such a date are on different bases (NVIDIA 4:1 2021 and 10:1 2024, Walmart 3:1 2024).
SPLIT_DATES = {"NVDA": ["2021-07-20", "2024-06-10"], "WMT": ["2024-02-26"]}


def split_between(ticker, date_a, date_b):
    """True if a stock split of the company took effect between two document dates."""
    if not date_a or not date_b:
        return False
    low, high = sorted([date_a[:10], date_b[:10]])
    return any(low < split <= high for split in SPLIT_DATES.get(ticker, []))


def crosses_split(ticker, year_a, year_b, document_dates=("", "")):
    if ticker not in KNOWN_SPLITS:
        return False
    return year_a != year_b or document_dates[0][:4] != document_dates[1][:4]


def classify_pair(fact_a, fact_b):
    """Return (category, explanation) for two facts about the same metric."""
    if fact_a["ticker"] != fact_b["ticker"]:
        return "entity_difference", f"{fact_a['ticker']} vs {fact_b['ticker']}: different companies"
    if fact_a.get("segment") != fact_b.get("segment"):
        return "scope_difference", f"{fact_a.get('segment') or 'company total'} vs {fact_b.get('segment') or 'company total'}"
    if fact_a["unit"] == "USD/share" and split_between(fact_a["ticker"], fact_a.get("document_date"),
                                                       fact_b.get("document_date")):
        return "scope_difference", ("a stock split took effect between the two documents: per-share values are on "
                                    "different bases (split-adjusted vs original)")
    if fact_a["fiscal_year"] != fact_b["fiscal_year"] and None not in (fact_a["fiscal_year"], fact_b["fiscal_year"]):
        if fact_a["unit"] == "USD/share" and crosses_split(fact_a["ticker"], fact_a["fiscal_year"],
                                                           fact_b["fiscal_year"]):
            return "scope_difference", ("different fiscal years AND a stock split lies between them: "
                                        "per-share values are not directly comparable")
        return "period_difference", f"{describe_period(fact_a)} vs {describe_period(fact_b)}"
    if fact_a["period_type"] != fact_b["period_type"] or fact_a["quarter"] != fact_b["quarter"]:
        return "scope_difference", f"{describe_period(fact_a)} vs {describe_period(fact_b)} (quarter vs full year)"
    if fact_a["basis"] != fact_b["basis"]:
        return "terminology_difference", f"{fact_a['basis']} vs {fact_b['basis']} measure"
    reference = max(abs(fact_a["value"]), abs(fact_b["value"]), 1e-9)
    if abs(fact_a["value"] - fact_b["value"]) / reference <= RELATIVE_TOLERANCE:
        return "consistent", "same value within rounding"
    if not (fact_a.get("period_explicit", True) and fact_b.get("period_explicit", True)):
        return "uncertain_period", ("the period of at least one figure is not stated in its sentence, "
                                    "so the figures cannot be shown to describe the same period")
    if fact_a["unit"] == "USD/share" and fact_a["ticker"] in KNOWN_SPLITS:
        dates = (fact_a.get("document_date") or "", fact_b.get("document_date") or "")
        if dates[0][:4] != dates[1][:4]:
            return "scope_difference", ("per-share values reported before and after a stock split "
                                        "(split-adjusted vs original basis)")
    return "genuine_contradiction", (f"{format_value(fact_a['value'], fact_a['unit'])} vs "
                                     f"{format_value(fact_b['value'], fact_b['unit'])} for the same company, metric, "
                                     f"period and basis")


def analyse_facts(facts):
    """
    Compare all fact pairs with the same metric (and same company) and group the results.
    Returns {"genuine_contradictions": [...], "explained_differences": [...], "consistent": [...]}.
    """
    report = {"genuine_contradictions": [], "explained_differences": [], "consistent": []}
    unique = []
    seen = set()
    for fact in facts:
        key = (fact["chunk_id"], fact["sentence"])
        if key not in seen:
            seen.add(key)
            unique.append(fact)

    genuine_pairs = []
    for fact_a, fact_b in combinations(unique, 2):
        if fact_a["metric"] != fact_b["metric"] or fact_a["unit"] != fact_b["unit"]:
            continue
        if fact_a["ticker"] != fact_b["ticker"]:
            continue   # different companies are not compared (entity difference)
        if fact_a.get("file_name") and fact_a.get("file_name") == fact_b.get("file_name"):
            continue   # two figures in ONE document describe different things (segments, periods, outlook)
        if fact_a.get("segment") != fact_b.get("segment"):
            continue   # a business-segment figure is not comparable with a company total
        category, explanation = classify_pair(fact_a, fact_b)
        item = {"category": category, "explanation": explanation, "fact_a": fact_a, "fact_b": fact_b}
        if category == "genuine_contradiction":
            genuine_pairs.append(item)
        elif category == "consistent":
            report["consistent"].append(item)
        elif category != "period_difference" or len(report["explained_differences"]) < 30:
            report["explained_differences"].append(item)

    # Second opinion from the NLI model on the two source sentences
    scores = nli_scores([(p["fact_a"]["sentence"], p["fact_b"]["sentence"]) for p in genuine_pairs])
    for pair, score in zip(genuine_pairs, scores):
        pair["nli_contradiction"] = round(score["contradiction"], 3)
        report["genuine_contradictions"].append(pair)
    return report


def qualitative_conflicts(statements, embedder, similarity_threshold=0.6, contradiction_threshold=0.8):
    """
    Text-only conflicts between statements without comparable numbers.
    statements: list of dicts with "sentence", "ticker", "file_name".
    Pairs are pre-selected by cosine similarity (cheap), then checked by NLI (precise).
    """
    from finvest.nlp.nli import cosine_similarity_matrix
    if len(statements) < 2:
        return []
    texts = [s["sentence"] for s in statements]
    similarity = cosine_similarity_matrix(embedder, texts, texts)
    candidates = []
    for i, j in combinations(range(len(statements)), 2):
        same_company = statements[i]["ticker"] == statements[j]["ticker"]
        different_source = statements[i]["file_name"] != statements[j]["file_name"]
        if same_company and different_source and similarity[i, j] >= similarity_threshold:
            candidates.append((i, j))
    scores = nli_scores([(texts[i], texts[j]) for i, j in candidates])
    conflicts = []
    for (i, j), score in zip(candidates, scores):
        if score["contradiction"] >= contradiction_threshold:
            conflicts.append({"statement_a": statements[i], "statement_b": statements[j],
                              "nli_contradiction": round(score["contradiction"], 3)})
    return conflicts
