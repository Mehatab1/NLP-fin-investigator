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

Labels
    supported     numbers grounded AND entailment >= SUPPORT_THRESHOLD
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

CITATION_PATTERN = re.compile(r"\[(\d+)\]")
NUMBER_PATTERN = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
ABSTENTION_PATTERN = re.compile(r"(does not contain|not enough information|insufficient|no information|cannot be determined|not mentioned)", re.I)


def split_claims(answer):
    """Split the answer into sentences and read their citation numbers."""
    claims = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", answer):
        sentence = sentence.strip()
        if len(sentence) < 8:
            continue
        citations = sorted({int(n) for n in CITATION_PATTERN.findall(sentence)})
        text = CITATION_PATTERN.sub("", sentence).strip()
        if text:
            claims.append({"sentence": sentence, "claim": text, "citations": citations})
    return claims


def numbers_in(text):
    """Numbers that carry meaning (years and citation markers excluded)."""
    values = []
    for raw in NUMBER_PATTERN.findall(CITATION_PATTERN.sub("", text)):
        number = float(raw.replace(",", ""))
        if 1990 <= number <= 2035 and "." not in raw and "," not in raw:
            continue  # a year
        if number in (1, 2, 3, 4) and "." not in raw:
            continue  # quarter numbers, list markers
        values.append(number)
    return values


def number_is_grounded(number, evidence_numbers):
    candidates = []
    for value in evidence_numbers:
        candidates += [value, value / 1e9, value / 1e6, value / 1e3, value * 1e3]
    for candidate in candidates:
        reference = max(abs(candidate), abs(number), 1e-9)
        if abs(candidate - number) / reference <= 0.01:
            return True
    return False


def evidence_windows(texts):
    windows = []
    for text in texts:
        sentences = split_sentences(text)
        if len(sentences) == 1:
            windows.append(sentences[0])
        for i in range(len(sentences)):
            windows.append(" ".join(sentences[i:i + 2]))
    return windows


def verify_answer(answer, evidence, extra_premises=()):
    """
    answer: generated text with [n] citations; evidence: list of passages (dicts with "text").
    extra_premises: system-computed fact/inference sentences that may also support claims.
    Returns {"claims": [...], "supported_ratio": float, "decision": str}.
    """
    claims = split_claims(answer)
    results = []
    for claim in claims:
        if ABSTENTION_PATTERN.search(claim["claim"]):
            results.append({**claim, "label": "abstention", "entailment": None, "contradiction": None,
                            "numbers_grounded": None})
            continue
        cited = [evidence[n - 1]["text"] for n in claim["citations"] if 1 <= n <= len(evidence)]
        has_citation = bool(cited)
        if not has_citation:
            # Small LLMs sometimes forget citations. We still check the claim, but
            # against ALL context passages, and record that it was uncited
            # (this lowers citation precision in the evaluation).
            cited = [item["text"] for item in evidence]
        premises = evidence_windows(cited) + list(extra_premises)
        scores = nli_scores([(premise, claim["claim"]) for premise in premises])
        entailment = max(score["entailment"] for score in scores)
        contradiction = max(score["contradiction"] for score in scores)
        best_premise = premises[max(range(len(scores)), key=lambda i: scores[i]["entailment"])]

        evidence_numbers = numbers_in(" ".join(cited) + " " + " ".join(extra_premises))
        claim_numbers = numbers_in(claim["claim"])
        ungrounded = [n for n in claim_numbers if not number_is_grounded(n, evidence_numbers)]
        numbers_grounded = not ungrounded

        if numbers_grounded and entailment >= config.SUPPORT_THRESHOLD:
            label = "supported"
        elif contradiction >= 0.6 and entailment < 0.3:
            label = "contradicted"
        else:
            label = "unsupported"
        results.append({**claim, "label": label, "cited": has_citation, "entailment": round(entailment, 3),
                        "contradiction": round(contradiction, 3), "numbers_grounded": numbers_grounded,
                        "ungrounded_numbers": ungrounded, "best_premise": best_premise[:300]})

    factual = [r for r in results if r["label"] != "abstention"]
    supported = [r for r in factual if r["label"] == "supported"]
    ratio = len(supported) / len(factual) if factual else 0.0
    if not factual:
        decision = "abstain"
    elif ratio >= config.MIN_SUPPORTED_RATIO and not any(r["label"] == "contradicted" for r in factual):
        decision = "accept"
    else:
        decision = "retrieve_more"
    return {"claims": results, "supported_ratio": round(ratio, 3), "decision": decision}


def verify_claim(claim_text, premise_texts):
    """Verify a single claim against given evidence texts (used for the independent evaluation)."""
    evidence = [{"text": text} for text in premise_texts]
    citations = "".join(f"[{i + 1}]" for i in range(len(evidence)))
    result = verify_answer(f"{claim_text} {citations}", evidence)
    return result["claims"][0] if result["claims"] else None
