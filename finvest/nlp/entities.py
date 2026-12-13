"""
Named Entity Recognition (requirement A and task list C).

Two complementary extractors:
1. spaCy's statistical English model (en_core_web_sm) finds ORG, PERSON, GPE
   (countries/places), DATE, MONEY and PERCENT entities.
2. Domain rules (regular expressions) find what a general model misses or
   labels inconsistently in financial text: fiscal periods ("Q3 FY2024"),
   money amounts with scale words ("$26.0 billion") and our known companies by
   ticker or short name.

The two outputs are merged; rule-based entities win when spans overlap,
because they are more precise for the financial patterns they target.
"""

import re
from functools import lru_cache

from finvest import config

ENTITY_TYPES_KEPT = {"ORG", "PERSON", "GPE", "DATE", "MONEY", "PERCENT"}

MONEY_PATTERN = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:billion|million|thousand)?", re.IGNORECASE)
PERIOD_PATTERN = re.compile(
    r"\b(?:(?:first|second|third|fourth) quarter(?: of)?(?: fiscal(?: year)?)? ?(?:\d{4})?"
    r"|Q[1-4] (?:FY|fiscal )?'?\d{2,4}|fiscal(?: year)? \d{4}|FY ?\d{2,4})\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def load_spacy():
    """Load spaCy once (it takes a second) and reuse it."""
    import spacy
    return spacy.load(config.SPACY_MODEL, disable=["lemmatizer"])


# Company names whose first word is also an ordinary English word ("advanced packaging", "a target margin").
# They are recognised by their full name, and Target also by the capitalised word "Target".
AMBIGUOUS_FIRST_WORDS = {"advanced", "target"}
CASE_SENSITIVE_ALIASES = {"Target": "TGT"}


def company_aliases():
    """Map lower-case aliases ('nvidia', 'nvda') to tickers. Ambiguous first words are left out."""
    aliases = {}
    for ticker, info in config.COMPANIES.items():
        aliases[ticker.lower()] = ticker
        first_word = info["name"].split()[0].strip(",.").lower()
        if first_word not in AMBIGUOUS_FIRST_WORDS:
            aliases[first_word] = ticker
    aliases["advanced micro devices"] = "AMD"
    aliases["target corporation"] = "TGT"
    return aliases


def find_company_mentions(text):
    """(position, ticker) for every company mention in the text: whole words only, "Target" case-sensitive."""
    mentions = []
    lowered = text.lower()
    for alias, ticker in company_aliases().items():
        for match in re.finditer(rf"\b{re.escape(alias)}\b", lowered):
            mentions.append((match.start(), ticker))
    for alias, ticker in CASE_SENSITIVE_ALIASES.items():
        for match in re.finditer(rf"\b{re.escape(alias)}\b", text):
            mentions.append((match.start(), ticker))
    return sorted(mentions)


def rule_based_entities(text):
    entities = []
    for match in MONEY_PATTERN.finditer(text):
        entities.append({"text": match.group(0).strip(), "label": "MONEY", "start": match.start(), "end": match.end()})
    for match in PERIOD_PATTERN.finditer(text):
        entities.append({"text": match.group(0).strip(), "label": "FISCAL_PERIOD", "start": match.start(),
                         "end": match.end()})
    return entities


def normalise_org(name):
    """Return the ticker if an ORG mention refers to one of our companies."""
    lowered = name.lower()
    for alias, ticker in company_aliases().items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return ticker
    for alias, ticker in CASE_SENSITIVE_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", name):
            return ticker
    return None


def extract_entities(text, max_characters=100_000):
    """
    Return a list of entity dictionaries:
        {"text", "label", "start", "end", "ticker" (for ORGs of our companies)}
    """
    text = text[:max_characters]  # keeps very long documents fast
    rule_entities = rule_based_entities(text)
    taken = [(entity["start"], entity["end"]) for entity in rule_entities]

    def overlaps(start, end):
        return any(start < taken_end and end > taken_start for taken_start, taken_end in taken)

    model_entities = []
    for entity in load_spacy()(text).ents:
        if entity.label_ not in ENTITY_TYPES_KEPT or overlaps(entity.start_char, entity.end_char):
            continue
        clean = entity.text.strip().strip(".,;:")
        if len(clean) < 2:
            continue
        model_entities.append({"text": clean, "label": entity.label_,
                               "start": entity.start_char, "end": entity.end_char})

    entities = sorted(rule_entities + model_entities, key=lambda entity: entity["start"])
    for entity in entities:
        if entity["label"] == "ORG":
            entity["ticker"] = normalise_org(entity["text"])
    return entities
