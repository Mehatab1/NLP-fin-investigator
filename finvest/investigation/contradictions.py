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
report its contradiction probability for the two source sentences. Statements
without figures ("expansion planned" vs "expansion cancelled") are compared by
analyse_statements(), called from the investigator for every question.
"""

import re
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


# ---------------------------------------------------------------------------
# Qualitative (text-only) contradictions
# ---------------------------------------------------------------------------
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
QUARTER_PATTERN = re.compile(r"\b(?:Q[1-4]|(?:first|second|third|fourth) quarter|three months|quarter(?:ly)?)\b", re.I)
FULL_YEAR_PATTERN = re.compile(r"\b(?:full[- ]year|annual(?:ly)?|fiscal year|for the year|twelve months)\b", re.I)
QUARTER_NUMBER = re.compile(r"\b(?:Q([1-4])|(first|second|third|fourth) quarter)\b", re.I)
ORDINALS = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
SEGMENT_PATTERN = re.compile(
    r"\b(segments?|divisions?|business units?|regions?|europe(?:an)?|asia(?:n)?|china|japan|americas|international|"
    r"domestic|data center|gaming|client|embedded|automotive|cloud|services|iphone|ipad|mac|wearables|"
    r"sam'?s club|e-?commerce|walmart u\.s\.)\b", re.I)
TOTAL_PATTERN = re.compile(r"\b(total|overall|consolidated|company-wide|whole company|entire company)\b", re.I)
NON_GAAP_PATTERN = re.compile(r"\b(non-gaap|adjusted|pro forma)\b", re.I)
GENUINE_THRESHOLD = 0.8     # NLI contradiction probability for a genuine contradiction
EXPLAIN_THRESHOLD = 0.5     # below this the statements are not in conflict at all


def statement_companies(statement):
    from finvest.retrieval.query_analysis import find_companies
    return set(find_companies(statement["sentence"])) or ({statement["ticker"]} if statement.get("ticker") else set())


def quarter_numbers(text):
    return {number or ORDINALS[word.lower()] for number, word in QUARTER_NUMBER.findall(text)}


def classify_statement_pair(a, b, contradiction, entailment):
    """
    (category, explanation) for two statements without comparable figures, checked in this order:
      entity_mismatch        the statements are about different companies (surfaced for investigation)
      temporal_difference    they name different years
      period_difference      quarter vs full year, different quarters, or (no year written) different
                             fiscal years of their documents
      scope_difference       a business segment or region vs the company total, or different segments
      terminology_difference GAAP vs non-GAAP / adjusted wording
      genuine_contradiction  same entity, period and scope, and NLI contradiction >= 0.8
      compatible             NLI finds no conflict (contradiction < 0.5)
      insufficient_evidence  NLI is unsure (contradiction 0.5-0.8)
    """
    text_a, text_b = a["sentence"], b["sentence"]
    companies_a, companies_b = statement_companies(a), statement_companies(b)
    if companies_a and companies_b and not companies_a & companies_b:
        return "entity_mismatch", (f"{', '.join(sorted(companies_a))} vs {', '.join(sorted(companies_b))}: "
                                   "different companies - check whether the statements should be compared")
    years_a, years_b = set(YEAR_PATTERN.findall(text_a)), set(YEAR_PATTERN.findall(text_b))
    if years_a and years_b and not years_a & years_b:
        return "temporal_difference", f"{', '.join(sorted(years_a))} vs {', '.join(sorted(years_b))}"
    quarter_a, quarter_b = bool(QUARTER_PATTERN.search(text_a)), bool(QUARTER_PATTERN.search(text_b))
    annual_a, annual_b = bool(FULL_YEAR_PATTERN.search(text_a)), bool(FULL_YEAR_PATTERN.search(text_b))
    if (quarter_a and not quarter_b and annual_b) or (quarter_b and not quarter_a and annual_a):
        return "period_difference", "a quarter vs a full year"
    numbers_a, numbers_b = quarter_numbers(text_a), quarter_numbers(text_b)
    if numbers_a and numbers_b and not numbers_a & numbers_b:
        return "period_difference", f"Q{'/Q'.join(sorted(numbers_a))} vs Q{'/Q'.join(sorted(numbers_b))}"
    if not years_a and not years_b and a.get("fiscal_year") and b.get("fiscal_year") \
            and a["fiscal_year"] != b["fiscal_year"]:
        return "period_difference", (f"documents of fiscal {a['fiscal_year']} vs fiscal {b['fiscal_year']} "
                                     f"({a.get('file_name')} vs {b.get('file_name')})")
    segments_a = {m.lower() for m in SEGMENT_PATTERN.findall(text_a)}
    segments_b = {m.lower() for m in SEGMENT_PATTERN.findall(text_b)}
    if (segments_a or segments_b) and segments_a != segments_b:
        scope_a = ", ".join(sorted(segments_a)) or ("company total" if TOTAL_PATTERN.search(text_a) else "no segment")
        scope_b = ", ".join(sorted(segments_b)) or ("company total" if TOTAL_PATTERN.search(text_b) else "no segment")
        return "scope_difference", f"{scope_a} vs {scope_b}"
    if bool(NON_GAAP_PATTERN.search(text_a)) != bool(NON_GAAP_PATTERN.search(text_b)):
        return "terminology_difference", "GAAP vs non-GAAP / adjusted wording"
    if contradiction >= GENUINE_THRESHOLD and entailment < 0.3:
        return "genuine_contradiction", "same company, period and scope; the statements contradict each other"
    if contradiction < EXPLAIN_THRESHOLD:
        return "compatible", "no conflict found between the statements"
    return "insufficient_evidence", "the statements may conflict, but the evidence is not clear enough to decide"


def analyse_statements(statements, embedder, question=None, top_k=24, pair_similarity=0.8, max_pairs=40):
    """
    Text-only contradiction analysis for statements that carry no comparable figure.
    statements: dicts with "sentence", "ticker", "file_name", and optionally "document_date", "fiscal_year",
    "chunk_id". Only statements relevant to the question (the top_k most similar to it) are used, and only
    pairs from DIFFERENT documents whose statements are about the same thing (cosine >= pair_similarity) are
    compared, so unrelated sentences about the same company are never paired. Each pair is classified by
    classify_statement_pair (NLI in both directions). Structural differences are reported only when NLI sees
    a possible conflict; compatible pairs are counted.
    Returns {"genuine", "explained", "entity_mismatches", "insufficient", "compatible", "compared"}.
    """
    import numpy as np
    from finvest.nlp.nli import cosine_similarity_matrix

    report = {"genuine": [], "explained": [], "entity_mismatches": [], "insufficient": [], "compatible": 0,
              "compared": 0}
    unique, seen = [], set()
    for statement in statements:
        key = statement["sentence"].strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(statement)
    if len(unique) < 2:
        return report
    if question:
        vectors = embedder.encode_passages([s["sentence"] for s in unique])
        relevance = vectors @ np.asarray(embedder.encode_query(question))[0]
        order = sorted(range(len(unique)), key=lambda i: -float(relevance[i]))[:top_k]
        unique = [unique[i] for i in sorted(order)]
    texts = [s["sentence"] for s in unique]
    similarity = cosine_similarity_matrix(embedder, texts, texts)
    candidates = [(float(similarity[i, j]), i, j) for i, j in combinations(range(len(unique)), 2)
                  if unique[i].get("file_name") != unique[j].get("file_name")
                  and float(similarity[i, j]) >= pair_similarity]
    candidates = sorted(candidates, reverse=True)[:max_pairs]
    pairs = [(texts[i], texts[j]) for _, i, j in candidates] + [(texts[j], texts[i]) for _, i, j in candidates]
    scores = nli_scores(pairs)
    half = len(candidates)
    for k, (sim, i, j) in enumerate(candidates):
        forward, backward = scores[k], scores[half + k]
        # judge the direction with the stronger contradiction: one statement can entail the other
        # in one direction ("cancelled" implies there was a plan) while contradicting it in the other
        strongest = forward if forward["contradiction"] >= backward["contradiction"] else backward
        contradiction, entailment = strongest["contradiction"], strongest["entailment"]
        category, explanation = classify_statement_pair(unique[i], unique[j], contradiction, entailment)
        item = {"category": category, "explanation": explanation, "statement_a": unique[i],
                "statement_b": unique[j], "similarity": round(sim, 3),
                "nli_contradiction": round(contradiction, 3), "nli_entailment": round(entailment, 3)}
        report["compared"] += 1
        if category == "genuine_contradiction":
            report["genuine"].append(item)
        elif category == "compatible":
            report["compatible"] += 1
        elif contradiction < EXPLAIN_THRESHOLD:
            report["compatible"] += 1        # a structural difference without any conflict signal
        elif category == "entity_mismatch":
            report["entity_mismatches"].append(item)
        elif category == "insufficient_evidence":
            report["insufficient"].append(item)
        else:
            report["explained"].append(item)
    return report


def qualitative_conflicts(statements, embedder, similarity_threshold=0.6, contradiction_threshold=0.8):
    """Genuine text-only contradictions between statements (kept for compatibility; see analyse_statements)."""
    report = analyse_statements(statements, embedder, pair_similarity=similarity_threshold)
    return [{"statement_a": p["statement_a"], "statement_b": p["statement_b"],
             "nli_contradiction": p["nli_contradiction"]} for p in report["genuine"]
            if p["nli_contradiction"] >= contradiction_threshold]
