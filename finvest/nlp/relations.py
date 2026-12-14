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

from finvest.nlp.entities import extract_entities

ROLE_PATTERN = re.compile(
    r"\b(chief executive officer|ceo|chief financial officer|cfo|president|chair(?:man|woman)?|"
    r"founder|executive vice president|chief operating officer|coo)\b",
    re.IGNORECASE,
)
# When several roles are named ("chairman and chief executive officer") we keep the most specific
ROLE_PRIORITY = ["CEO", "CFO", "COO", "President", "Chairman", "Chair", "Executive Vice President", "Founder"]
TITLE_WORDS = {"treasurer", "chair", "chairman", "ceo", "cfo", "president", "executive", "vice", "founder", "dr.",
               "mr.", "ms."}
ROLE_NORMALISATION = {
    "chief executive officer": "CEO", "ceo": "CEO",
    "chief financial officer": "CFO", "cfo": "CFO",
    "chief operating officer": "COO", "coo": "COO",
}
ACQUISITION_PATTERN = re.compile(
    r"(?:acquisition of|acquired|acquire|to buy)\s+([A-Z][A-Za-z0-9&.\- ]{2,60}?)"
    r"(?=[,.;(]| for | in | from | and | which | to | completed| was | is )"
)


ABBREVIATIONS = ["Dr.", "Mr.", "Ms.", "Mrs.", "Inc.", "Corp.", "Ltd.", "Co.", "U.S.", "No.", "approx."]


def split_sentences(text):
    """
    A simple sentence splitter that is good enough for press releases:
    split after . ! ? (or a closing quote) followed by a capital letter, and at
    line breaks. Abbreviations such as "Dr." are protected first.
    """
    for abbreviation in ABBREVIATIONS:
        text = text.replace(abbreviation + " ", abbreviation.replace(".", "<DOT>") + " ")
    parts = re.split(r"(?<=[.!?\"])\s+(?=[A-Z\"])|\n+", text)
    parts = [part.replace("<DOT>", ".").strip() for part in parts]
    return [part for part in parts if len(part) > 20]


def clean_person_name(name):
    """Remove title words in front of a name ("Treasurer Jean Hu" -> "Jean Hu")."""
    words = name.split()
    while words and words[0].lower().strip(",") in TITLE_WORDS:
        words = words[1:]
    return " ".join(words)


def is_plausible_person(name):
    """A person name has at least two capitalised words and no digits (filters 'Ryzen', 'Instinct GPU')."""
    words = name.split()
    return (len(words) >= 2 and all(word[0].isupper() for word in words)
            and not any(character.isdigit() for character in name) and "GPU" not in name)


ROLE_SCOPE = re.compile(r"(?:Chief Executive Officer|CEO|President)\s*,\s*((?:[A-Z][\w'&.]*\.?)(?:\s+[A-Z][\w'&.]*)*)")


def role_scope(evidence, company_name):
    """
    The business unit a role belongs to, read from the relation's evidence sentence:
    "John Furner | ... President and Chief Executive Officer, Walmart U.S. effective ..." -> "Walmart U.S."
    Returns "" for a company-wide role ("President and CEO, Walmart").
    """
    base = (company_name or "").lower()
    if not base:
        return ""
    for match in ROLE_SCOPE.finditer(evidence or ""):
        phrase = re.sub(r"\s+(?:effective|since|from)\b.*$", "", match.group(1)).strip(" ,")
        phrase = re.sub(r"\s+(?:and|of)$", "", phrase)
        if not phrase.lower().startswith(base):
            continue          # "Executive Vice President, President and CEO, ..." -> look at the next role
        if phrase.lower().rstrip(".") in (base, base + " inc", base + " corporation"):
            return ""         # company-wide role
        return phrase
    return ""


def executive_relations(text, document_ticker):
    relations = []
    for sentence in split_sentences(text[:60_000]):
        role_matches = list(ROLE_PATTERN.finditer(sentence))
        if not role_matches:
            continue
        entities = extract_entities(sentence)
        people = [entity for entity in entities if entity["label"] == "PERSON"]
        for person in people:
            name = clean_person_name(person["text"])
            if not is_plausible_person(name):
                continue
            # Roles written within 80 characters after the name: "Lisa Su, AMD chair and CEO"
            nearby = [match for match in role_matches
                      if 0 <= match.start() - person["end"] <= 80      # "Lisa Su, AMD chair and CEO"
                      or 0 <= person["start"] - match.end() <= 25]     # "said AMD Chair and CEO Dr. Lisa Su"
            if not nearby:
                continue
            roles = [ROLE_NORMALISATION.get(m.group(1).lower(), m.group(1).title()) for m in nearby]
            role = min(roles, key=lambda r: ROLE_PRIORITY.index(r) if r in ROLE_PRIORITY else 99)
            orgs = [entity for entity in entities if entity["label"] == "ORG" and entity.get("ticker")]
            company = orgs[0]["ticker"] if orgs else document_ticker
            relations.append({"subject": company, "relation": "HAS_EXECUTIVE",
                              "object": name, "detail": role, "evidence": sentence[:300]})
    return relations


# "Target Brands, Inc. (MN)": a subsidiary name with a legal suffix, then the jurisdiction in brackets
PLAIN_SUBSIDIARY_LINE = re.compile(
    r"^(?P<name>[A-Z0-9][^()|]{2,120}?\b(?:Inc|LLC|L\.L\.C|Ltd|Limited|Corp|Corporation|Company|Co|L\.P|LP|"
    r"GmbH|B\.V|N\.V|S\.A|AG|plc|Pty)\.?)\s*\((?P<place>[A-Za-z][A-Za-z .&'-]{1,40})\)\s*$")


def subsidiary_relations(text, document_ticker):
    """Exhibit 21 tables become 'Name | Jurisdiction' lines after HTML parsing.

    Some companies (Target) list their subsidiaries as plain "Name, Inc. (MN)" lines;
    those are read only when the document has no table rows.
    """
    relations = table_subsidiary_relations(text, document_ticker)
    if relations:
        return relations
    for line in text.splitlines():
        match = PLAIN_SUBSIDIARY_LINE.match(line.strip())
        if not match:
            continue
        name, place = match.group("name").strip(), match.group("place").strip()
        relations.append({"subject": name, "relation": "SUBSIDIARY_OF", "object": document_ticker,
                          "detail": "", "evidence": line[:300]})
        relations.append({"subject": name, "relation": "INCORPORATED_IN", "object": place,
                          "detail": "", "evidence": line[:300]})
    return relations


def table_subsidiary_relations(text, document_ticker):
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
            lowered = sentence.lower()
            if "terminat" in lowered or "abandon" in lowered:
                status = "terminated"
            elif "complet" in lowered or "closed" in lowered:
                status = "completed"
            else:
                status = "announced/mentioned"
            relations.append({"subject": document_ticker, "relation": "ACQUIRED", "object": target,
                              "detail": status, "evidence": sentence[:300]})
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
