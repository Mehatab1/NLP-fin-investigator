"""
Evaluation metrics, written out explicitly so they can be explained.

Retrieval (binary relevance, ranked list of retrieved chunk ids):
  Precision@k  = relevant results in the top k / k
  Recall@k     = relevant DOCUMENTS found in the top k / all relevant documents
                 (document level, because one fact is often repeated in many chunks)
  Hit@k        = 1 if at least one relevant result is in the top k
  MRR          = 1 / rank of the first relevant result (0 if none), averaged over queries
  nDCG@k       = DCG / ideal DCG with DCG = sum_i rel_i / log2(i + 1)
                 rewards relevant results that appear early in the list

Answers:
  answer accuracy  every reference number (or, for non-numeric answers, at
                   least one answer key) appears in the final answer
  claim support    share of generated claims labelled "supported" by the verifier
  citation precision share of cited claims whose cited passages support them
"""

import math
import re

NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def precision_at_k(retrieved, relevant, k):
    top = retrieved[:k]
    return sum(1 for item in top if item in relevant) / k


def hit_at_k(retrieved, relevant, k):
    return 1.0 if any(item in relevant for item in retrieved[:k]) else 0.0


def recall_documents_at_k(retrieved_files, relevant_files, k):
    if not relevant_files:
        return 0.0
    found = {f for f in retrieved_files[:k] if f in relevant_files}
    return len(found) / len(relevant_files)


def reciprocal_rank(retrieved, relevant):
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = sum(1.0 / math.log2(rank + 1) for rank, item in enumerate(retrieved[:k], start=1) if item in relevant)
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0


def meaningful_numbers(text):
    """Numbers in a reference answer that the system answer must contain (years and small counters skipped)."""
    values = []
    for raw in NUMBER_PATTERN.findall(text):
        raw = raw.rstrip(",.")
        if not raw:
            continue
        number = float(raw.replace(",", ""))
        if 1990 <= abs(number) <= 2035 and "." not in raw:
            continue
        if abs(number) < 5 and "." not in raw:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        values.append((abs(number), decimals))
    return values


def number_present(number, text, reference_decimals=2):
    """
    Is 'number' (from the reference) stated in 'text', allowing unit scaling and
    rounding? Both sides may be rounded: "$0.09 billion" (reference) matches
    "$93.0 million" (answer), and "$54.2 billion" matches "$54.23 billion".
    """
    for raw in NUMBER_PATTERN.findall(text):
        raw = raw.rstrip(",.")
        if not raw:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        candidate = abs(float(raw.replace(",", "")))
        for scaled in (candidate, candidate / 1000, candidate / 1e6, candidate / 1e9, candidate * 1000):
            answer_rounding = 0.5 * 10 ** (-decimals) if scaled == candidate else 0.0
            reference_rounding = 0.5 * 10 ** (-reference_decimals)
            allowed = max(0.011 * number, answer_rounding, reference_rounding)
            if abs(scaled - number) <= allowed + 1e-9:
                return True
    return False


def answer_is_correct(query, answer):
    """
    Automatic correctness check (strict and conservative):
      - abstain queries: the answer must say the evidence is insufficient
      - numeric references: every number of the reference answer must appear
      - otherwise: at least one answer key must appear
    Percentages (e.g. "+15.7%") are optional because they are derived values.
    """
    lowered = answer.lower()
    abstained = bool(re.search(r"does not contain|not enough information|cannot fully answer|insufficient|"
                               r"no information|not available|cannot be determined", lowered))
    if query["expected"] == "abstain":
        return abstained
    reference = re.sub(r"[+-]?\d+(?:\.\d+)?%", "", query["reference_answer"])
    reference = re.sub(r"\((?:FY|fiscal )?\s?\d{4}\)", "", reference)
    numbers = meaningful_numbers(reference)
    if numbers:
        return all(number_present(number, answer, decimals) for number, decimals in numbers)
    return any(key.lower() in lowered for key in query["answer_keys"])
