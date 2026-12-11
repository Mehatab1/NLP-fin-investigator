"""
Relationship extraction (requirement A and task list C).

We extract typed relations (subject, relation, object) with linguistic rules
that are transparent and easy to check, which suits a small corpus:

  HAS_EXECUTIVE  company -> person      "said Jensen Huang, founder and CEO of NVIDIA"
  SUBSIDIARY_OF  subsidiary -> company  rows of a 10-K Exhibit 21 table
  INCORPORATED_IN subsidiary -> place   second column of Exhibit 21
  ACQUIRED       company -> target      "completed the acquisition of Xilinx"
  MENTIONS       company -> org         an organisation named in the company's document

Why rules instead of a trained relation model? There is no labelled relation
dataset for this corpus, and the patterns above cover the relations that the
investigation questions need with high precision. The evaluation reports the
precision of a sample of extracted relations (see docs/REPORT.md).
"""

import re

from finvest.nlp.entities import extract_entities, normalise_org

ROLE_PATTERN = re.compile(
    r"(chief executive officer|ceo|chief financial officer|cfo|president|chair(?:man|woman)?|"
    r"founder|executive vice president|chief operating officer|coo)",
    re.IGNORECASE,
)
ROLE_NORMALISATION = {
    "chief executive officer": "CEO", "ceo": "CEO",
    "chief financial officer": "CFO", "cfo": "CFO",
    "chief operating officer": "COO", "coo": "COO",
}
ACQUISITION_PATTERN = re.compile(
    r"(?:acquisition of|acquired|acquire|to buy)\s+([A-Z][A-Za-z0-9&.\- ]{2,60}?)(?=[,.;(]| for | in | from | and )"
)


def split_sentences(text):
    """A simple sentence splitter that is good enough for press releases."""
    parts = re.split(r"(?<=[.!?\"])\s+(?=[A-Z\"])|\n+", text)
    return [part.strip() for part in parts if len(part.strip()) > 20]


def executive_relations(text, document_ticker):
    relations = []
    for sentence in split_sentences(text[:60_000]):
        role_match = ROLE_PATTERN.search(sentence)
        if not role_match or "said" not in sentence.lower() and "," not in sentence:
            continue
        entities = extract_entities(sentence)
        people = [entity for entity in entities if entity["label"] == "PERSON"]
        if not people:
            continue
        # Use the person closest to the role word
        person = min(people, key=lambda entity: abs(entity["start"] - role_match.start()))
        if abs(person["start"] - role_match.start()) > 80:
            continue
        orgs = [entity for entity in entities if entity["label"] == "ORG" and entity.get("ticker")]
        company = orgs[0]["ticker"] if orgs else document_ticker
        role = ROLE_NORMALISATION.get(role_match.group(1).lower(), role_match.group(1).title())
        relations.append({"subject": company, "relation": "HAS_EXECUTIVE",
                          "object": person["text"], "detail": role, "evidence": sentence[:300]})
    return relations


def subsidiary_relations(text, document_ticker):
    """Exhibit 21 tables become 'Name | Jurisdiction' lines after HTML parsing."""
    relations = []
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.split("|") if cell.strip()]
        if len(cells) < 2 or len(cells[0]) < 4:
            continue
        name, place = cells[0], cells[-1]
        if name.lower().startswith(("name", "subsidiar", "entity")):
            continue  # header row
        relations.append({"subject": name, "relation": "SUBSIDIARY_OF", "object": document_ticker,
                          "detail": "", "evidence": line[:300]})
        relations.append({"subject": name, "relation": "INCORPORATED_IN", "object": place,
                          "detail": "", "evidence": line[:300]})
    return relations


def acquisition_relations(text, document_ticker):
    relations = []
    for sentence in split_sentences(text[:60_000]):
        for match in ACQUISITION_PATTERN.finditer(sentence):
            target = match.group(1).strip()
            if len(target.split()) > 6 or target.lower().startswith(("the ", "a ", "an ")):
                continue
            relations.append({"subject": document_ticker, "relation": "ACQUIRED", "object": target,
                              "detail": "", "evidence": sentence[:300]})
    return relations


def mention_relations(entities, document_ticker):
    """Organisations named in a company's document (used by graph retrieval)."""
    relations, seen = [], set()
    for entity in entities:
        if entity["label"] != "ORG":
            continue
        target = entity.get("ticker") or entity["text"]
        if target == document_ticker or target in seen or len(target) > 60:
            continue
        seen.add(target)
        relations.append({"subject": document_ticker, "relation": "MENTIONS", "object": target,
                          "detail": "", "evidence": ""})
    return relations


def extract_relations(text, document_ticker, doc_type, entities):
    """All relations for one document."""
    if document_ticker is None:
        document_ticker = "UNKNOWN"
    if doc_type == "subsidiary_list":
        return subsidiary_relations(text, document_ticker)
    relations = executive_relations(text, document_ticker)
    relations += acquisition_relations(text, document_ticker)
    relations += mention_relations(entities, document_ticker)
    return relations
