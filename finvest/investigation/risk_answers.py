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
    """Which companies have a risk factor about the topic (in the title if 'dedicated', else anywhere in the text)."""
    lines, used = [], []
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
            elif had_section and (years or len(companies) <= 2):
                lines.append(f"{SHORT[ticker]} {year} 10-K: no risk factor {'title' if dedicated else 'text'} on this topic was found.")
    if not used:
        return (f"No 10-K risk factor {'title' if dedicated else ''} in the corpus matches the topic of the question "
                f"for {', '.join(SHORT[c] for c in companies)}.").replace("  ", " "), []
    lines.append("Matching is by the topic words of the question in the risk-factor " + ("titles" if dedicated else "titles and texts") + ".")
    return " ".join(lines), used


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
    lines, used = [], []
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


def category_answer(rows, companies, years, categories, max_titles):
    """Risk factors per company, counted by filing year and category, with the highest-scoring examples."""
    lines, used = [], []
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
