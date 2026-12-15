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
    # "Which companies warn that ..." is a risk question even without the word "risk"
    return bool(re.search(r"\brisks?\b", question, re.I)
                or (re.search(r"\bwarn\w*\b", question, re.I) and re.search(r"\bcompan\w*\b", question, re.I)))


# Words of a risk question that do not describe its topic
TOPIC_STOPWORDS = set("""which what who whose companies company corpus dataset devote devotes dedicated dedicate risk risks factor
factors annual report reports filing filings warn warns warned that the a an of in to as and or for on by with from about
any all do does did still include includes included stand alone standalone separate its their it they them could would
may might can be is are was were has have had mention mentions mentioned disclose disclosed discuss discussed describe
describes said say says year years fiscal k form section item its own still also both either stand-alone classify
classified category categories how change changed changes evolve evolved between compare compared list show summarise
summarize main key top biggest major new types kinds primary face faces facing disclosure disclosures identify number
many count companys report's give provide use uses using""".split())
# Multi-word topics and their usual written forms
TOPIC_SYNONYMS = {
    "generative ai": r"generative (?:AI|artificial intelligence)",
    "artificial intelligence": r"artificial intelligence|\bAI\b",
    "climate change": r"climate",
    "covid-19": r"covid",
    "reputation": r"reput",
    "damage": r"damag|harm|hurt|adversely affect",
}


def topic_groups(question, companies):
    """
    The topic of a risk question as groups of patterns (without it, every risk
    question would get the same category summary). Company names, years, category words and generic words are removed.
    """
    text = question
    for ticker in companies:
        for name in (SHORT.get(ticker, ticker), ticker):
            text = re.sub(rf"\b{re.escape(name)}(?:'s)?\b", " ", text, flags=re.I)
    text = re.sub(r"\b(?:19|20)\d\d\b", " ", text)
    groups = []
    lowered = text.lower()
    for phrase, pattern in TOPIC_SYNONYMS.items():
        if phrase in lowered:
            groups.append(pattern)
            lowered = lowered.replace(phrase, " ")
    # Consecutive topic words form a phrase ("export controls", "labor costs"): matching the
    # words separately would accept "exports" in one clause and "control" in another.
    # Two phrases joined by "or" are alternatives of one group (single words stay separate groups).
    phrases, alternatives, run = [], False, []
    for word in re.findall(r"[a-z][a-z-]+", lowered) + ["and"]:
        if word not in TOPIC_STOPWORDS and len(word) >= 3:
            run.append(word)
            continue
        if run:
            pattern = word_pattern(run[0]) if len(run) == 1 else r"\b" + PHRASE_MARK.join(
                re.escape(stem(w)) for w in run) + r"\w*"
            if alternatives and len(run) > 1 and PHRASE_MARK in phrases[-1]:
                phrases[-1] = f"{phrases[-1]}|{pattern}"   # two phrases joined by "or"
            else:
                phrases.append(pattern)
            run = []
        alternatives = word == "or" and bool(phrases)
    for pattern in phrases:
        if pattern not in groups:
            groups.append(pattern)
    return groups


def stem(word):
    return word[:5] if len(word) > 5 else word


def word_pattern(word):
    return TOPIC_SYNONYMS.get(word, re.escape(stem(word)))


PHRASE_MARK = r"\w*[\s-]+"


def strip_category_words(question):
    """
    Remove category words so they do not become the topic, except where one ends a
    topic phrase: in "labor shortages" the word "shortages" belongs to the topic,
    not to the supply-chain category.
    """
    pattern = "|".join(CATEGORY_WORDS.values())
    names = {n.lower() for ticker, name in SHORT.items() for n in (ticker, name)}

    def replace(match):
        before = re.findall(r"[a-z][a-z-]+", question[:match.start()].lower())
        word = before[-1] if before else ""
        is_topic_word = (len(word) >= 3 and word not in TOPIC_STOPWORDS
                         and word not in names and not re.search(pattern, word, re.I))
        return match.group(0) if is_topic_word else " "

    return re.sub(pattern, replace, question, flags=re.I)


def topic_match(groups, text):
    """
    A sentence of the text contains all topic groups (one may be missing when there are three or more);
    a multi-word phrase ("export controls") is the core of the topic and must always be present.
    """
    needed = len(groups) - 1 if len(groups) >= 3 else len(groups)
    phrases = [g for g in groups if PHRASE_MARK in g]
    for sentence in re.split(r"(?<=[.;])\s+", text or ""):
        if all(re.search(g, sentence, re.I) for g in phrases) and \
                sum(bool(re.search(g, sentence, re.I)) for g in groups) >= needed:
            return True
    return False


def topic_score(groups, row):
    """How well a risk factor matches the topic: groups found in the title count twice, in the text once."""
    title = sum(bool(re.search(g, row["title"] or "", re.I)) for g in groups)
    text = sum(bool(re.search(g, row["text"] or "", re.I)) for g in groups)
    return 2 * title + text


def topic_answer(rows, groups, companies, years, dedicated):
    """Which companies have a risk factor about the topic (in the title if 'dedicated', else anywhere in the text).
    Returns (text, rows used, items): one item per answer line, used by verify_items()."""
    lines, used, items = [], [], []
    hits = [r for r in rows if topic_match(groups, r["title"]) or (not dedicated and topic_match(groups, r["text"]))]
    asked_years = years or sorted({r["filing_year"] for r in rows})
    for ticker in companies:
        for year in asked_years:
            own = sorted([r for r in hits if r["ticker"] == ticker and r["filing_year"] == year],
                         key=lambda r: -topic_score(groups, r))
            had_section = any(r["ticker"] == ticker and r["filing_year"] == year for r in rows)
            if own:
                titles = "; ".join(f"\"{r['title'][:160]}\"" for r in own[:2])
                lines.append(f"{SHORT[ticker]} {year} 10-K: yes - {len(own)} risk factor(s), e.g. {titles} ({own[0]['file_name']}).")
                used += own[:2]
                items.append({"sentence": lines[-1], "kind": "topic_yes", "ticker": ticker, "year": year,
                              "rows": own[:2], "groups": groups, "dedicated": dedicated})
            elif had_section and (years or len(companies) <= 2):
                lines.append(f"{SHORT[ticker]} {year} 10-K: no risk factor {'title' if dedicated else 'text'} on this topic was found.")
                items.append({"sentence": lines[-1], "kind": "topic_no", "ticker": ticker, "year": year, "rows": [],
                              "groups": groups, "dedicated": dedicated})
    if not used:
        text = (f"No 10-K risk factor {'title' if dedicated else ''} in the corpus matches the topic of the question "
                f"for {', '.join(SHORT[c] for c in companies)}.").replace("  ", " ")
        return text, [], [{"sentence": text, "kind": "topic_none", "companies": list(companies), "rows": [],
                           "groups": groups, "dedicated": dedicated, "all_rows": rows}]
    lines.append("Matching is by the topic words of the question in the risk-factor " + ("titles" if dedicated else "titles and texts") + ".")
    items.append({"sentence": lines[-1], "kind": "note", "rows": []})
    for item in items:
        item["all_rows"] = rows
    return " ".join(lines), used, items


def answer(database, question, max_titles=2):
    """Return (answer text, risk rows used) or None if the risk table is empty."""
    result = answer_with_items(database, question, max_titles)
    return None if result is None else result[:2]


def answer_with_items(database, question, max_titles=2):
    """Like answer(), plus one item per answer line for claim verification: (text, rows, items) or None."""
    risks = database.risks()
    if not risks:
        return None
    analysis = query_analysis.analyse(question)
    companies = analysis["companies"] or sorted({r["ticker"] for r in risks})
    years = analysis["years"]
    categories = [c for c, pattern in CATEGORY_WORDS.items() if re.search(pattern, question, re.I)]
    rows = [r for r in risks if r["ticker"] in companies]

    category_free = strip_category_words(question)
    groups = topic_groups(category_free, analysis["companies"] or companies)
    if groups:
        dedicated = bool(re.search(r"\b(dedicated|stand-?alone|separate|own risk factor|devot\w*)\b", question, re.I))
        return topic_answer(rows, groups, companies, years, dedicated)

    if re.search(r"\b(chang\w*|evolv\w*|differ\w*|compare\w*|new)\b", question, re.I) and len(years) >= 2:
        return change_answer(rows, companies, years, max_titles)
    return category_answer(rows, companies, years, categories, max_titles)


def change_answer(rows, companies, years, max_titles):
    """How the risk factors of each company changed between the first and the last year asked about."""
    lines, used, items = [], [], []
    first, last = min(years), max(years)
    for ticker in companies:
        old = [r for r in rows if r["ticker"] == ticker and r["filing_year"] == first]
        new = [r for r in rows if r["ticker"] == ticker and r["filing_year"] == last]
        if not old or not new:
            lines.append(f"{SHORT[ticker]}: no risk-factor section for both {first} and {last} is in the corpus.")
            items.append({"sentence": lines[-1], "kind": "missing_years", "ticker": ticker, "years": [first, last],
                          "rows": [], "all_rows": rows})
            continue
        added = [r for r in new if max(similar(r["title"], o["title"]) for o in old) < 0.5]
        removed = [r for r in old if max(similar(r["title"], n["title"]) for n in new) < 0.5]
        count_old, count_new = Counter(r["category"] for r in old), Counter(r["category"] for r in new)
        changes = [f"{c.replace('_', ' ')} {count_old[c]}->{count_new[c]}" for c in sorted(set(count_old) | set(count_new))
                   if count_old[c] != count_new[c]]
        lines.append(f"{SHORT[ticker]}'s 10-K risk factors: {len(old)} in the {first} filing ({old[0]['file_name']}) and "
                     f"{len(new)} in the {last} filing ({new[0]['file_name']}). Changes by category (classified): "
                     f"{', '.join(changes) if changes else 'none'}.")
        items.append({"sentence": lines[-1], "kind": "computed", "rows": [old[0], new[0]]})
        for r in added[:max_titles + 1]:
            lines.append(f"New in {last}: \"{r['title']}\" [{r['category'].replace('_', ' ')}].")
            used.append(r)
            items.append({"sentence": lines[-1], "kind": "title", "ticker": ticker, "year": last, "rows": [r],
                          "category": r["category"]})
        for r in removed[:max_titles]:
            lines.append(f"No longer present in {last}: \"{r['title']}\".")
            used.append(r)
            items.append({"sentence": lines[-1], "kind": "title", "ticker": ticker, "year": first, "rows": [r]})
    return " ".join(lines), used, items


def category_answer(rows, companies, years, categories, max_titles):
    """Risk factors per company, counted by filing year and category, with the highest-scoring examples."""
    lines, used, claims = [], [], []
    if years:
        rows = [r for r in rows if r["filing_year"] in years] or rows
    if categories:
        rows = [r for r in rows if r["category"] in categories]
    by_company = defaultdict(list)
    for r in rows:
        by_company[r["ticker"]].append(r)
    if not by_company:
        text = (f"No risk factors of the requested category were found for {', '.join(SHORT[c] for c in companies)} "
                f"in the 10-K risk sections of the corpus.")
        return text, [], [{"sentence": text, "kind": "computed", "rows": []}]
    for ticker, items in sorted(by_company.items()):
        per_year = Counter(r["filing_year"] for r in items)
        per_category = Counter(r["category"] for r in items)
        summary = ", ".join(f"{c.replace('_', ' ')} {n}" for c, n in per_category.most_common())
        lines.append(f"{SHORT[ticker]} ({', '.join(f'{y} 10-K: {n}' for y, n in sorted(per_year.items()))} risk factors; "
                     f"by category: {summary}).")
        claims.append({"sentence": lines[-1], "kind": "computed", "rows": []})
        for r in sorted(items, key=lambda r: -r["score"])[:max_titles]:
            lines.append(f"Example [{r['category'].replace('_', ' ')}, {r['filing_year']} 10-K]: \"{r['title']}\" ({r['file_name']}).")
            used.append(r)
            claims.append({"sentence": lines[-1], "kind": "title", "ticker": ticker, "year": r["filing_year"],
                           "rows": [r], "category": r["category"]})
    lines.append("Categories are assigned by a zero-shot NLI classifier (evaluated against the companies' own "
                 "section headers, see the report).")
    claims.append({"sentence": lines[-1], "kind": "note", "rows": []})
    return " ".join(lines), used, claims


# ---------------------------------------------------------------------------
# Claim verification of risk-table answers (requirement F)
# ---------------------------------------------------------------------------
def topic_sentence(groups, text):
    """The first sentence of 'text' that matches the topic (the evidence for a topic claim), or None."""
    for sentence in re.split(r"(?<=[.;])\s+", text or ""):
        if topic_match(groups, sentence):
            return sentence
    return None


def provenance_problem(row, database):
    """Why the row's passage cannot be traced to its filing ("" if it can)."""
    if database is None:
        return ""
    chunk = database.chunk(row["chunk_id"]) if row.get("chunk_id") is not None else None
    if chunk is None:
        return "the cited passage does not exist"
    if chunk["doc_id"] != row["doc_id"] or chunk["ticker"] != row["ticker"]:
        return "the cited passage belongs to another filing"
    return ""


def claim(item, label, reason, chunk_ids=(), evidence=""):
    return {"sentence": item["sentence"], "claim": item["sentence"], "citations": [], "label": label,
            "reason": reason, "chunk_ids": [c for c in chunk_ids if c is not None], "evidence": evidence,
            "cited": bool(chunk_ids), "numbers_grounded": None, "entailment": None, "contradiction": None}


def verify_items(items, database=None):
    """
    Check every line of a risk-table answer against the stored risk factors it names. Returns claim dicts
    in the verifier's format (label supported / contradicted / unsupported, or abstention for system notes):

      topic_yes      for each named risk factor: same company and filing year as the line, its title quoted
                     exactly, a sentence of its title or text matches the topic, and its passage is part of
                     the same filing
      topic_no/none  the absence is re-checked over all stored risk factors of that company and year
      title          the named risk factor has the stated company, year, title (and category)
      missing_years  re-checked over the stored risk factors
      computed/note  counts and method notes produced by code: not claims about a document ("abstention")
    """
    results = []
    for item in items:
        kind, rows = item["kind"], item.get("rows", [])
        if kind in ("computed", "note"):
            results.append(claim(item, "abstention", "computed by the system (counts or method), not a statement "
                                                     "taken from a document", [r.get("chunk_id") for r in rows]))
            continue
        if kind in ("topic_no", "topic_none", "missing_years"):
            pool = item.get("all_rows", [])
            if kind == "topic_no":
                pool = [r for r in pool if r["ticker"] == item["ticker"] and r["filing_year"] == item["year"]]
            if kind == "missing_years":
                years = {r["filing_year"] for r in pool if r["ticker"] == item["ticker"]}
                ok = not set(item["years"]) <= years
                results.append(claim(item, "supported" if ok else "contradicted",
                                     "re-checked over the stored risk factors" if ok else
                                     "risk factors for both years are stored"))
                continue
            hits = [r for r in pool if topic_match(item["groups"], r["title"])
                    or (not item["dedicated"] and topic_match(item["groups"], r["text"]))]
            reference = [pool[0]["chunk_id"]] if pool and kind == "topic_no" else []
            results.append(claim(item, "contradicted" if hits else "supported",
                                 f"{len(hits)} stored risk factor(s) do match the topic" if hits else
                                 f"absence re-checked over {len(pool)} stored risk factor(s)", reference))
            continue
        problems, evidence = [], []
        for row in rows:
            if kind == "topic_yes":
                # the line names the filing as "<Company> <year> 10-K"
                if not item["sentence"].startswith(f"{SHORT.get(row['ticker'], row['ticker'])} {row['filing_year']} 10-K"):
                    problems.append(f"{row['file_name']} is not the filing (company and year) the line names")
            elif row["ticker"] != item.get("ticker") or row["filing_year"] != item.get("year"):
                problems.append(f"{row['file_name']} is not the filing (company and year) the line names")
            if row["title"][:160] not in item["sentence"]:
                problems.append("the quoted title differs from the stored risk factor")
            if kind == "title" and item.get("category") and item["category"] != row["category"]:
                problems.append("the stored category differs")
            if kind == "topic_yes":
                found = topic_sentence(item["groups"], row["title"]) or (
                    None if item["dedicated"] else topic_sentence(item["groups"], row["text"]))
                if found is None:
                    problems.append(f"no sentence of the risk factor in {row['file_name']} matches the topic")
                else:
                    evidence.append(found)
            problem = provenance_problem(row, database)
            if problem:
                problems.append(problem)
        if not rows:
            problems.append("no stored risk factor supports the line")
        chunk_ids = [r.get("chunk_id") for r in rows]
        if problems:
            results.append(claim(item, "unsupported", "; ".join(dict.fromkeys(problems)), chunk_ids))
        else:
            results.append(claim(item, "supported", "matched against the stored risk factor(s) of that filing",
                                 chunk_ids, " | ".join(evidence)))
    return results
