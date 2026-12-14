"""
Automated cross-check of the reference answers against the RAW source documents (AI-assisted).

This does NOT replace the student's verification: it is a mechanical check that every number
and key phrase of a reference answer really occurs in the original source files of that company
(searching the full document text, independent of chunking and retrieval), and that derived
numbers (differences, percentage changes) are arithmetically correct. Results go to a separate
file, evaluation/results/reference_auto_check.csv; the student's verdict column in
verification_sheet.csv is not touched.

Status values
  confirmed   all numbers / key phrases found in the company's source documents
  review      something could not be confirmed automatically (shown in "notes")
"""

import csv
import json
import re
from pathlib import Path

from finvest import config
from finvest.ingestion.parsers import parse_document
from finvest.ingestion.preprocessing import clean_text

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load_sources():
    """Full text of every manifest document, grouped by ticker."""
    texts = {}
    with open(config.DATA_DIR / "manifest.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                text = clean_text(parse_document(config.DATA_DIR / row["file"]))
            except Exception:
                continue
            texts.setdefault(row["ticker"], []).append((Path(row["file"]).name, text))
    return texts


def numbers_of(text):
    """Numbers in a reference answer that should be found in the sources (years, days and % skipped)."""
    text = re.sub(r"[+-]?\d+(?:\.\d+)?%", "", text)
    text = re.sub(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2},? \d{4}", "", text)
    text = re.sub(r"\b\d+-K\b", "", text)
    values = []
    for raw in NUMBER.findall(text):
        raw = raw.rstrip(",.")
        value = float(raw.replace(",", ""))
        if (1990 <= value <= 2035 and "." not in raw) or (value < 5 and "." not in raw):
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        values.append((abs(value), decimals))
    return values


CONTEXT_WORDS = {
    "revenue": ["revenue", "net sales", "sales"], "net income": ["net income", "net loss", "net earnings"],
    "operating income": ["operating income", "operating loss"], "earnings per share": ["per share", "eps"],
    "research and development": ["research and development", "r&d"],
}


def context_words(query):
    """Words that must occur in the SAME sentence as a number for it to count (avoids coincidental matches)."""
    text = (query["question"] + " " + query["reference_answer"]).lower()
    words = [w for key, variants in CONTEXT_WORDS.items() if any(v in text for v in variants + [key]) for w in variants]
    words += [k.lower() for k in query["answer_keys"] if not re.search(r"\d", k)]
    return words or ["revenue", "income"]


def sentences(text):
    return re.split(r"(?<=[.!?])\s+|\n+", text)


def find_number(value, decimals, documents, words):
    """
    Search for the value in sentences that also mention the metric (e.g. "revenue"), allowing units
    (billion / million / raw USD) and the rounding of the written value.
    """
    tolerance = 0.5 * 10 ** (-decimals) + 1e-9
    for file_name, full_text in documents:
        for text in sentences(full_text):
            if not any(w in text.lower() for w in words):
                continue
            for raw in NUMBER.findall(text):
                raw = raw.rstrip(",.")
                try:
                    candidate = abs(float(raw.replace(",", "")))
                except ValueError:
                    continue
                for scaled in (candidate, candidate / 1e9, candidate / 1e6, candidate / 1e3, candidate * 1e3):
                    if abs(scaled - value) <= max(tolerance, 0.001 * value):
                        return file_name, text[:260]
    return None


def derived(value, decimals, found_values):
    """True if value is a difference or percentage change of two confirmed numbers."""
    tolerance = 0.5 * 10 ** (-decimals) + 1e-9
    for a in found_values:
        for b in found_values:
            if a != b and b and min(abs(abs(a - b) - value), abs(abs((a - b) / b * 100) - value)) <= tolerance:
                return True
    return False


def main():
    sources = load_sources()
    queries = json.loads((config.EVAL_DIR / "queries.json").read_text(encoding="utf-8"))
    rows = []
    for query in queries:
        documents = [doc for ticker in query["tickers"] for doc in sources.get(ticker, [])]
        notes, evidence = [], []
        if query["expected"] == "abstain":
            status = "review"
            if not query["tickers"]:
                status = "confirmed"
                notes.append("company not in the corpus (no documents)")
            else:
                year = re.search(r"\b(20\d\d)\b", query["question"])
                if year and int(year.group(1)) > 2025:
                    status = "confirmed"
                    notes.append(f"fiscal {year.group(1)} is after the corpus period")
                else:
                    notes.append("absence must be judged by a person (search the company's documents)")
        else:
            numbers = numbers_of(query["reference_answer"])
            missing, confirmed_values, words = [], [], context_words(query)
            for value, decimals in numbers:
                found = find_number(value, decimals, documents, words)
                if found:
                    evidence.append(f"{value:g} -> {found[0]}: {found[1]}")
                    confirmed_values.append(value)
                else:
                    missing.append((value, decimals))
            still_missing = []
            for value, decimals in missing:
                if derived(value, decimals, confirmed_values):
                    evidence.append(f"{value:g} = derived (difference / % change of confirmed figures)")
                else:
                    still_missing.append(value)
            missing = still_missing
            if not numbers:
                for key in query["answer_keys"]:
                    hit = next(((f, t) for f, t in documents if key.lower() in t.lower()), None)
                    if hit:
                        position = hit[1].lower().find(key.lower())
                        evidence.append(f"'{key}' -> {hit[0]}: ...{hit[1][max(0, position - 120):position + 120]}...".replace("\n", " "))
                        break
                if not evidence:
                    missing.append("no key phrase found")
            if missing:
                notes.append(f"not found directly (may be a derived difference/percentage or rounding): {missing}")
            status = "confirmed" if not missing else "review"
            if query["category"] in ("commentary",):
                status = "review"
                notes.append("paraphrased answer: a person should read the quoted passage")
        rows.append({"id": query["id"], "status": status, "question": query["question"],
                     "reference_answer": query["reference_answer"], "notes": "; ".join(notes),
                     "evidence": " || ".join(evidence[:4])})
    output = config.EVAL_DIR / "results" / "reference_auto_check.csv"
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    confirmed = sum(1 for r in rows if r["status"] == "confirmed")
    print(f"{confirmed} confirmed, {len(rows) - confirmed} to review")
    for r in rows:
        if r["status"] == "review":
            print(r["id"], "|", r["notes"][:160])


if __name__ == "__main__":
    main()
