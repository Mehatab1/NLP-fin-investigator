"""
Self-evaluating response generation: claim verification (requirement F).

The verifier does NOT ask the LLM whether it is right. It checks every
generated sentence (claim) with two independent signals:

1. Entailment (NLI cross-encoder): does some sentence window of the cited
   evidence entail the claim? We take the maximum entailment probability over
   windows of two consecutive sentences.
2. Numeric grounding: every number in the claim (amounts, percentages, EPS)
   must appear in the cited evidence, allowing rounding (1 %) and unit changes
   (391,035,000,000 = 391.0 billion). Small LLMs often copy the right words
   with a wrong number, which NLI alone can miss.

3. Structured fact matching: financial facts (company, metric, fiscal year,
   quarter, value) are extracted from the claim and from the evidence with the
   same extractor used for contradiction analysis. A claim fact that matches an
   evidence fact supports the claim; a claim fact whose company and metric
   exist in the evidence but with a different period or value is a MISMATCH.
   This signal exists because the small NLI model often fails to see that
   "$391.0 billion" and "391,035,000,000 USD" are the same amount.

Labels
    supported     numbers grounded AND no fact mismatch AND
                  (entailment >= SUPPORT_THRESHOLD OR a matching fact)
    contradicted  the evidence contradicts the claim (contradiction prob >= 0.6)
    unsupported   anything else (including claims without any citation)
    abstention    the sentence says the evidence is insufficient (not a claim)

Decision logic (used by the investigator)
    share of supported claims >= MIN_SUPPORTED_RATIO     -> answer accepted
    otherwise -> one additional retrieval round with the unsupported claims as
                 queries, regenerate, verify again
    still below -> abstain: return only the supported claims and say what is missing
"""

import re

from finvest import config
from finvest.nlp.nli import nli_scores
from finvest.nlp.relations import split_sentences

CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")   # [2], [1][3] and [3, 4]
NUMBER_PATTERN = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
# A sentence is an abstention only if it talks about the EVIDENCE being insufficient.
# "X was not mentioned in the 2022 filings" is a factual claim about documents and must be
# verified like any other claim.
ABSTENTION_PATTERN = re.compile(
    r"(does not contain|not enough information|insufficient|no information|cannot be determined|not (?:mentioned|provided|available|specified))"
    r".{0,60}\b(evidence|passages?|provided|context|information available)\b"
    r"|\b(evidence|passages?|context)\b.{0,40}(does not|do not|doesn't|don't) (?:contain|mention|provide|include)",
                                re.I)
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
CONCLUSION_PATTERN = re.compile(r"\b(claim|consistent|inconsistent|contradict\w*|correct(?:ly)?|incorrect\w*|accurate|inaccurate|"
                                r"supported|unsupported|conflict\w*|discrepanc\w*|matches|does not match|therefore)\b",
                                re.I)
NEGATIVE_PATTERN = re.compile(r"\b(not|no|inconsistent|contradict\w*|incorrect\w*|inaccurate|unsupported|partially|"
                              r"discrepanc\w*|conflict\w*|decreas\w*|declin\w*|fell|lower|differ\w*)\b", re.I)


ABBREVIATIONS = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|Inc|Corp|Co|Ltd|Jr|Sr|St|No|vs|U\.S)\. ")


CITATION_ONLY = re.compile(r"(?:\[\d+(?:\s*,\s*\d+)*\]\s*)+")


def split_claims(answer):
    """Split the answer into sentences and read their citation numbers."""
    claims = []
    # Protect abbreviations so that "Dr. Lisa Su" is not cut into "AMD has Dr." + "Lisa Su ..."
    protected = ABBREVIATIONS.sub(lambda m: m.group(0)[:-2] + "\u00a7 ", answer)   # "Dr. " -> "Dr§ "
    segments = []
    for segment in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])|\n+", protected):
        segment = segment.replace("\u00a7", ".").strip()
        leading = CITATION_ONLY.match(segment)
        if leading and segments and segment[leading.end():].strip():
            # "...in 2023. [1] Net income was ..." -> "[1]" closes the previous sentence
            segments[-1] += " " + leading.group(0).strip()
            segment = segment[leading.end():].strip()
        if CITATION_ONLY.fullmatch(segment) and segments:
            segments[-1] += " " + segment        # "...in 2023. [2]" -> the citation belongs to that sentence
        elif segment:
            segments.append(segment)
    for sentence in segments:
        if len(sentence) < 8:
            continue
        citations = sorted({int(n) for group in CITATION_PATTERN.findall(sentence) for n in group.split(",")})
        text = CITATION_PATTERN.sub("", sentence).strip()
        if text:
            claims.append({"sentence": sentence, "claim": text, "citations": citations})
    return claims


FORMULA_CONSTANT = re.compile(r"[*x×]\s*100\b|\b100\s*[*x×]")


def numbers_in(text, with_precision=False):
    """
    Numbers that carry meaning (years and citation markers excluded).
    With with_precision=True, returns (number, decimals) pairs: "0.9" has one
    decimal, so it may stand for anything that rounds to 0.9.
    """
    values = []
    text = FORMULA_CONSTANT.sub(" ", CITATION_PATTERN.sub("", text))   # "* 100" in a formula is not a claim
    for raw in NUMBER_PATTERN.findall(text):
        raw = raw.rstrip(",.")          # "2023," at the end of a clause
        if not raw:
            continue
        number = float(raw.replace(",", ""))
        if 1990 <= number <= 2035 and "." not in raw and "," not in raw:
            continue  # a year
        if number in (1, 2, 3, 4) and "." not in raw:
            continue  # quarter numbers, list markers
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        values.append((number, decimals) if with_precision else number)
    return values


def number_is_grounded(number, evidence_numbers, decimals=2):
    """
    True if the claim's number matches an evidence number after unit scaling
    (raw USD, thousands, millions, billions). Allowed difference: 1 % or the
    rounding implied by the decimals written in the claim ("0.9" covers 0.85-0.95).
    """
    tolerance_rounding = 0.5 * 10 ** (-decimals)
    candidates = []
    for value in evidence_numbers:
        candidates += [value, value / 1e9, value / 1e6, value / 1e3, value * 1e3]
    for candidate in candidates:
        allowed = max(0.01 * max(abs(candidate), abs(number)), tolerance_rounding)
        if abs(abs(candidate) - abs(number)) <= allowed + 1e-9:
            return True
    return False


EARNINGS_VERBS = re.compile(r"\b(?:earned|made (?:a )?(?:net )?profit of|(?:net )?profits? of)\b(?!\s+per\b)", re.I)


def fact_status(claim_text, evidence_items):
    """
    Compare structured facts in the claim with facts in the evidence.
    Returns "match", "mismatch" or "none" (no checkable fact in the claim).
    evidence_items: list of dicts with "text" and optionally "ticker", "fiscal_year", "doc_type".
    """
    from finvest.investigation.facts import extract_facts

    # "X earned $14.0 billion" is a claim about net income, not revenue
    claim_for_facts = EARNINGS_VERBS.sub("net income of", claim_text)
    claim_facts = extract_facts({"text": claim_for_facts, "ticker": None, "fiscal_year": None, "quarter": None})
    claim_facts = [f for f in claim_facts if f["ticker"]]
    if not claim_facts:
        return "none"
    evidence_facts = []
    for item in evidence_items:
        evidence_facts += extract_facts({"text": item["text"], "ticker": item.get("ticker"),
                                         "fiscal_year": item.get("fiscal_year"), "quarter": item.get("quarter"),
                                         "doc_type": item.get("doc_type")})
    status = "none"
    for claim_fact in claim_facts:
        same_metric = [f for f in evidence_facts if f["metric"] == claim_fact["metric"]]
        comparable = [f for f in same_metric if f["ticker"] == claim_fact["ticker"]]
        matched_sources, official_differs = [], False
        for fact in comparable:
            same_period, same_value = compare_facts(claim_fact, fact)
            if same_period and same_value:
                matched_sources.append(fact.get("doc_type"))
            # Mismatch only when the evidence speaks about THIS claim: the same period with another value,
            # or the same value taken from another period. Figures of other periods with other
            # values say nothing about the claim and must not reject it.
            elif same_period != same_value:
                status = "mismatch"
                official_differs = official_differs or (same_period and fact.get("doc_type") in OFFICIAL_DOC_TYPES)
        if matched_sources:
            # Source precedence: a figure found only in an analyst note does not support a claim
            # when an official filing reports another figure for the same period, unless the
            # claim says that it is the note's figure ("the analyst note states $88.5 billion").
            if official_differs and all(source == "analyst_note" for source in matched_sources) \
                    and not NOTE_WORDS.search(claim_text):
                continue
            return "match"
        # Swapped company: the claimed figure is another company's figure for the same metric and
        # (stated) period, and nothing about the claimed company supports it.
        if claim_fact["fiscal_year"] is not None and any(
                fact["ticker"] and fact["ticker"] != claim_fact["ticker"] and all(compare_facts(claim_fact, fact))
                for fact in same_metric):
            status = "mismatch"
    return status


# Document types written by the companies themselves (an analyst note is a secondary source)
NOTE_WORDS = re.compile(r"\b(analyst|note)\b", re.I)
OFFICIAL_DOC_TYPES = {"earnings_release", "financial_facts", "subsidiary_list", "risk_factors"}


def compare_facts(claim_fact, fact):
    """(same_period, same_value) of a claimed figure and an evidence figure."""
    # A quarterly figure never supports an annual claim and vice versa (e.g. Qualcomm's
    # fiscal-2022 annual revenue must not support a claim about one quarter).
    same_period = (claim_fact["fiscal_year"] in (None, fact["fiscal_year"])
                   and claim_fact["quarter"] == fact["quarter"]
                   and claim_fact["period_type"] == fact["period_type"])
    difference = abs(claim_fact["value"] - fact["value"])
    allowed = max(0.01 * max(abs(claim_fact["value"]), abs(fact["value"])), claim_fact["precision"])
    return same_period, difference <= allowed + 1e-9


def normalise_dates(text):
    """'2024-09-28' -> 'September 28, 2024' so that the NLI model can compare dates written differently."""
    def replace(match):
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 1 <= month <= 12:
            return f"{MONTH_NAMES[month - 1]} {day}, {year}"
        return match.group(0)
    return re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", replace, text)


def derived_numbers_check(claim_numbers, grounded):
    """
    Numbers that are not in the evidence may be CALCULATED from numbers that are
    (a margin, a growth rate, a difference). A number counts as verified if it equals
    a/b*100, (a-b)/b*100, a-b or a/b for two grounded numbers a, b of the same claim,
    within the rounding of the written value. A wrongly calculated value is rejected.
    Returns the list of derived numbers that could be verified.
    """
    verified = []
    for number, decimals in claim_numbers:
        allowed = max(0.5 * 10 ** (-decimals), 0.001 * abs(number))
        found = any(abs(abs(candidate) - abs(number)) <= allowed
                    for a in grounded for b in grounded if a != b and b != 0 and number not in (a, b)
                    for candidate in (a / b * 100, (a - b) / b * 100, a - b, a / b))
        if found:
            verified.append(number)
    return verified


def evidence_windows(texts):
    windows = []
    for text in texts:
        text = normalise_dates(text)
        sentences = split_sentences(text)
        if len(sentences) == 1:
            windows.append(sentences[0])
        for i in range(len(sentences)):
            windows.append(" ".join(sentences[i:i + 2]))
    return windows


FULL_YEAR_WORDS = re.compile(r"\b(full[- ]year|annual|for the (?:fiscal )?year|twelve months)\b", re.I)
QUARTER_WORDS = re.compile(r"\b(quarter\w*|three months|Q[1-4])\b", re.I)


def period_words_conflict(claim_text, premise):
    """
    A claim about a FULL YEAR whose best evidence only talks about a QUARTER (or the other way
    round) is not supported, even when NLI entails it ("guided full-year revenue of $10.5B-$11.3B" from a
    first-quarter outlook). Returns a reason or "".
    """
    claim_year, claim_quarter = bool(FULL_YEAR_WORDS.search(claim_text)), bool(QUARTER_WORDS.search(claim_text))
    premise_year, premise_quarter = bool(FULL_YEAR_WORDS.search(premise)), bool(QUARTER_WORDS.search(premise))
    if claim_year and not claim_quarter and premise_quarter and not premise_year:
        return "the claim is about a full year, the evidence about a quarter"
    if claim_quarter and not claim_year and premise_year and not premise_quarter:
        return "the claim is about a quarter, the evidence about a full year"
    return ""


CHANGE_FROM_TO = re.compile(
    r"\b(?P<verb>increas\w*|rose|risen|rising|grew|grow\w*|climb\w*|jump\w*|declin\w*|decreas\w*|fell|fall\w*|"
    r"dropp?\w*|shr[ai]nk\w*)\b(?:[^.;]|(?<=\d)\.(?=\d)){0,60}?\bfrom\s+\$?\s?(?P<a>-?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit_a>billion|million|thousand|%|percent)?(?:\s+(?:in|for)\s+(?:fiscal\s+)?(?:year\s+)?\d{4})?\s*"
    r",?\s*\bto\s+\$?\s?(?P<b>-?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit_b>billion|million|thousand|%|percent)?", re.I)
UPWARD = re.compile(r"increas|rose|risen|rising|grew|grow|climb|jump", re.I)
UNIT_SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3, "%": 1, "percent": 1}


def direction_conflict(claim_text):
    """
    "Net income fell from $4.4 billion to $9.8 billion" contradicts itself: the direction word
    disagrees with the two figures it names. Returns a reason or "".
    """
    for match in CHANGE_FROM_TO.finditer(CITATION_PATTERN.sub("", claim_text)):
        raw_a, raw_b = match.group("a"), match.group("b")
        unit_b = (match.group("unit_b") or match.group("unit_a") or "").lower()
        unit_a = (match.group("unit_a") or unit_b).lower()
        a, b = float(raw_a.replace(",", "")), float(raw_b.replace(",", ""))
        if not unit_a and not unit_b and any(1990 <= x <= 2035 and "." not in raw
                                             for x, raw in ((a, raw_a), (b, raw_b))):
            continue  # "declined from 2022 to 2023": years, not figures
        a, b = a * UNIT_SCALE.get(unit_a, 1), b * UNIT_SCALE.get(unit_b, 1)
        if a == b:
            continue
        upward = bool(UPWARD.match(match.group("verb")))
        if upward != (b > a):
            return (f"the claim says the figure {'rose' if upward else 'fell'} although it goes from "
                    f"{raw_a} to {raw_b}")
    return ""


def check_claim(claim_text, items, extra_premises=()):
    """Verify one claim against the given evidence items; returns the measurement fields and the label."""
    cited = [item["text"] for item in items]
    premises = evidence_windows(cited) + list(extra_premises)
    if not premises:
        numbers = [n for n, _ in numbers_in(claim_text, with_precision=True)]
        return {"label": "unsupported", "reason": "no evidence passages to check the claim against",
                "entailment": 0.0, "contradiction": 0.0, "numbers_grounded": not numbers, "fact_check": "none",
                "derived_numbers": [], "ungrounded_numbers": numbers, "best_premise": ""}
    scores = nli_scores([(premise, claim_text) for premise in premises])
    entailment = max(score["entailment"] for score in scores)
    contradiction = max(score["contradiction"] for score in scores)
    best = max(range(len(scores)), key=lambda i: scores[i]["entailment"])
    best_premise = premises[best]

    evidence_numbers = numbers_in(" ".join(cited) + " " + " ".join(extra_premises))
    claim_numbers = numbers_in(claim_text, with_precision=True)
    grounded = [n for n, d in claim_numbers if number_is_grounded(n, evidence_numbers, d)]
    derived = derived_numbers_check(claim_numbers, grounded)
    ungrounded = [n for n, d in claim_numbers if n not in grounded and n not in derived]
    numbers_grounded = not ungrounded

    facts_check = fact_status(claim_text, items + [{"text": p} for p in extra_premises])
    period_conflict = period_words_conflict(claim_text, best_premise)
    wrong_direction = direction_conflict(claim_text)
    if numbers_grounded and facts_check != "mismatch" and not period_conflict and not wrong_direction and (
            entailment >= config.SUPPORT_THRESHOLD or facts_check == "match" or derived):
        label = "supported"
    elif wrong_direction or (contradiction >= 0.6 and entailment < 0.3):
        label = "contradicted"
    else:
        label = "unsupported"
    reason = {"supported": "entailed / matched by the evidence",
              "contradicted": wrong_direction or "the evidence contradicts the claim (NLI contradiction)",
              "unsupported": ("numbers not found in the evidence: " + ", ".join(map(str, ungrounded))) if ungrounded else
                             ("a figure for the same period differs, or the figure belongs to another period" if facts_check == "mismatch"
                              else period_conflict or "not entailed by the evidence")}[label]
    return {"label": label, "reason": reason, "entailment": round(entailment, 3),
            "contradiction": round(contradiction, 3),
            "numbers_grounded": numbers_grounded, "fact_check": facts_check, "derived_numbers": derived,
            "ungrounded_numbers": ungrounded, "best_premise": best_premise[:300]}


def verify_answer(answer, evidence, extra_premises=()):
    """
    answer: generated text with [n] citations; evidence: list of passages (dicts with "text").
    extra_premises: system-computed fact/inference sentences that may also support claims.
    A claim that its cited passages do not support is checked once more against ALL retrieved passages
    (so that a wrong citation number does not reject a correct claim); if that supports it, the claim
    is kept and marked "citation_corrected". A claim is never accepted without supporting evidence.
    Returns {"claims": [...], "supported_ratio": float, "decision": str}.
    """
    claims = split_claims(answer)
    results = []
    for claim in claims:
        if ABSTENTION_PATTERN.search(claim["claim"]):
            results.append({**claim, "label": "abstention", "reason": "statement about the evidence",
                            "entailment": None,
                            "contradiction": None, "numbers_grounded": None})
            continue
        cited_items = [evidence[n - 1] for n in claim["citations"] if 1 <= n <= len(evidence)]
        has_citation = bool(cited_items)
        result = check_claim(claim["claim"], cited_items if has_citation else list(evidence), extra_premises)
        corrected = False
        if has_citation and result["label"] != "supported" and len(cited_items) < len(evidence):
            fallback = check_claim(claim["claim"], list(evidence), extra_premises)
            if fallback["label"] == "supported":
                result, corrected = fallback, True
                result["reason"] = "supported by another retrieved passage (citation corrected)"
        results.append({**claim, **result, "cited": has_citation, "citation_corrected": corrected})
    return summarise(results)


def summarise(results):
    """Supported ratio and decision for a list of claim results."""
    factual = [r for r in results if r["label"] != "abstention"]
    supported = [r for r in factual if r["label"] == "supported"]
    ratio = len(supported) / len(factual) if factual else 0.0
    if not factual:
        decision = "abstain"
    elif ratio >= config.MIN_SUPPORTED_RATIO and not any(r["label"] == "contradicted" for r in factual):
        decision = "accept"
    elif ratio >= config.MIN_SUPPORTED_RATIO:
        # Most claims are verified but at least one is contradicted: show ONLY the verified
        # sentences as the answer and list the removed ones under "uncertainty".
        decision = "accept_filtered"
    else:
        decision = "retrieve_more"
    return {"claims": results, "supported_ratio": round(ratio, 3), "decision": decision}


def passage_supports(claim_text, passage):
    """True if ONE passage on its own supports the claim (no computed premises, no other passages)."""
    return check_claim(claim_text, [passage])["label"] == "supported"


def align_citations(verification, evidence):
    """
    Citation alignment (requirement E4). For every supported claim, each passage it cites is checked ON ITS
    OWN (entailment, numbers, and company / metric / period of any figure, via check_claim):
      correct     a cited passage supports the claim by itself; only those citations are kept
      corrected   no cited passage does, another passage does: the citation is replaced by the best one
      added       the claim had no citation and one passage supports it
      computed    the claim is supported only by the system's computed facts / analysis or by several
                  passages together: its citations are kept and marked as such
      not verified  the claim itself is not supported (it is withheld or flagged by the decision rules)
    Sets claim["citation_status"], claim["original_citations"], claim["citations"] (the displayed ones) and
    rewrites claim["sentence"] with the displayed citations. Returns the verification.
    """
    if verification is None:
        return verification
    for claim in verification["claims"]:
        original = [n for n in claim.get("citations", []) if 1 <= n <= len(evidence)]
        claim["original_citations"] = list(claim.get("citations", []))
        if claim["label"] == "abstention":
            claim["citation_status"] = "not a claim"
            continue
        if claim["label"] != "supported":
            claim["citation_status"] = "not verified"
            continue
        alone = [n for n in original if passage_supports(claim["claim"], evidence[n - 1])]
        if alone:
            status, shown = "correct", alone
        else:
            best, best_score = None, -1.0
            for n in range(1, len(evidence) + 1):
                if n in original:
                    continue
                result = check_claim(claim["claim"], [evidence[n - 1]])
                if result["label"] == "supported" and result["entailment"] > best_score:
                    best, best_score = n, result["entailment"]
            if best is not None:
                status, shown = ("corrected" if original else "added"), [best]
            else:
                status, shown = "computed", original
        claim["citation_status"], claim["citations"] = status, shown
        if shown != original:
            claim["sentence"] = re.sub(r"\s*" + CITATION_PATTERN.pattern, "", claim["sentence"]).rstrip() + " " + \
                "".join(f"[{n}]" for n in shown)
    return verification


def rewrite_citations(answer, verification, original_sentences):
    """The answer text with every re-cited sentence replaced by its aligned version."""
    if verification is None:
        return answer
    for claim, before in zip(verification["claims"], original_sentences):
        if claim["sentence"] != before and before in answer:
            answer = answer.replace(before, claim["sentence"], 1)
    return answer


# Verification outcomes shown to the user (the "decision" field keeps its meaning for the evaluation scripts)
STATUSES = ("VERIFIED", "PARTIALLY VERIFIED", "CONFLICTING EVIDENCE", "NOT VERIFIED", "INSUFFICIENT EVIDENCE")


def verification_status(verification, conflicts=False):
    """
    One outcome per answer:
      VERIFIED              the answer was accepted: every factual claim is supported
      CONFLICTING EVIDENCE  accepted, but the evidence analysis found a genuine contradiction
      PARTIALLY VERIFIED    contradicted / unverified sentences were removed (accept_filtered)
      NOT VERIFIED          declined because claims could not be verified, verification was off,
                            or the answer only holds system-computed statistics (computed_only)
      INSUFFICIENT EVIDENCE declined without any checkable claim, out of scope, or ambiguous
    """
    if verification is None:
        return "NOT VERIFIED"
    if verification.get("out_of_scope") or verification.get("ambiguous"):
        return "INSUFFICIENT EVIDENCE"
    if verification.get("computed_only"):
        return "NOT VERIFIED"
    decision = verification.get("decision")
    if decision == "accept":
        return "CONFLICTING EVIDENCE" if conflicts else "VERIFIED"
    if decision == "accept_filtered":
        return "PARTIALLY VERIFIED"
    factual = [c for c in verification.get("claims", []) if c.get("label") != "abstention"]
    return "NOT VERIFIED" if factual else "INSUFFICIENT EVIDENCE"


def apply_system_verdict(verification, verdict):
    """
    Conclusion sentences ("the note is therefore incorrect", "the claim is not supported")
    cannot be entailed by any document. They are checked against the system's own analysis
    instead: the contradiction module or the year-by-year changes computed from SEC figures.
    verdict: "negative" (inconsistency / claim false), "positive" (consistent / claim true) or None.
    Only sentences whose numbers are grounded are re-labelled.
    """
    if verdict is None or verification is None:
        return verification
    results = []
    for claim in verification["claims"]:
        text = claim["claim"]
        if claim["label"] != "supported" and claim["label"] != "abstention" and CONCLUSION_PATTERN.search(text) \
                and claim.get("numbers_grounded") is not False:
            polarity = "negative" if NEGATIVE_PATTERN.search(text) else "positive"
            claim = dict(claim)
            claim["label"] = "supported" if polarity == verdict else "contradicted"
            claim["reason"] = f"checked against the system analysis (verdict: {verdict})"
        results.append(claim)
    return summarise(results)


CONFLICT_CLAIM_PATTERN = re.compile(r"\b(conflict\w*|discrepanc\w*|contradict\w*|inconsisten\w*|disagree\w*|differs? from)\b", re.I)
NO_CONFLICT_PATTERN = re.compile(r"\b(no|not|without)\b[^.]{0,40}\b(conflict|discrepanc|contradict|inconsisten)", re.I)


def apply_conflict_check(verification, conflicts):
    """
    A sentence stating that sources conflict ("there is a conflict between the SEC figure and the
    analyst note") cannot be entailed by either document; it is a statement ABOUT the documents.
    It is checked against the contradiction module instead: supported if the module found a genuine
    contradiction involving a company named in the sentence (or any, if none is named), contradicted
    if it found none. Applied for every question, not only consistency questions.
    conflicts: list of genuine-contradiction pairs from the contradiction module.
    """
    if verification is None:
        return verification
    from finvest.retrieval.query_analysis import find_companies

    results = []
    for claim in verification["claims"]:
        text = claim["claim"]
        if claim["label"] != "abstention" and CONFLICT_CLAIM_PATTERN.search(text) \
                and claim.get("numbers_grounded") is not False:
            named = set(find_companies(text))
            relevant = [p for p in conflicts if not named or p["fact_a"]["ticker"] in named]
            asserts_conflict = not NO_CONFLICT_PATTERN.search(text)
            claim = dict(claim)
            claim["label"] = "supported" if bool(relevant) == asserts_conflict else "contradicted"
            claim["reason"] = "checked against the contradiction analysis"
        results.append(claim)
    return summarise(results)


def verify_claim(claim_text, premise_texts):
    """Verify a single claim against given evidence texts (used for the independent evaluation)."""
    evidence = [{"text": text} for text in premise_texts]
    citations = "".join(f"[{i + 1}]" for i in range(len(evidence)))
    result = verify_answer(f"{claim_text} {citations}", evidence)
    return result["claims"][0] if result["claims"] else None
