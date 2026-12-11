"""
Text cleaning and chunking.

Design decisions (requirement A: "justify preprocessing"):
- We do NOT lower-case, remove stop words or stem the stored text. Transformer
  models (embeddings, NLI, the generator) were trained on natural text and work
  best with it, and exact figures/terms ("Q3 FY2024", "$26.0 billion") must stay
  intact for exact-terminology queries and for the numeric verifier.
- Lower-casing and simple tokenisation are applied only inside BM25 (see
  finvest/retrieval/bm25.py), where they help lexical matching.
- Whitespace is normalised and boiler-plate lines (forward-looking statement
  disclaimers, very short lines) are reduced, because they repeat in every press
  release and would otherwise dominate retrieval results.
- Documents are split into overlapping word windows ("chunks"). Overlap means a
  sentence cut at a chunk boundary still appears complete in one of the chunks.
"""

import re

# Legal disclaimer paragraphs repeat in every release. We keep them out of the index.
BOILERPLATE_MARKERS = [
    "forward-looking statements",
    "safe harbor",
    "this press release contains",
    "undue reliance",
]


def clean_text(text):
    """Normalise whitespace and drop empty or symbol-only lines."""
    text = text.replace("\xa0", " ").replace("’", "'").replace("“", '"').replace("”", '"')
    text = text.replace("—", " - ").replace("–", "-")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        # Skip lines without any letters or digits (decorations, lone symbols)
        if not re.search(r"[A-Za-z0-9]", line):
            continue
        lines.append(line)
    return "\n".join(lines)


def remove_boilerplate(text):
    """Drop paragraphs that are legal boiler-plate rather than content."""
    kept = []
    for paragraph in text.split("\n"):
        lowered = paragraph.lower()
        is_long_disclaimer = len(paragraph) > 300 and any(marker in lowered for marker in BOILERPLATE_MARKERS)
        if not is_long_disclaimer:
            kept.append(paragraph)
    return "\n".join(kept)


def split_into_chunks(text, chunk_size_words, overlap_words):
    """
    Split text into windows of 'chunk_size_words' words that overlap by
    'overlap_words' words. Returns a list of strings.

    Example with size 5 and overlap 2:
        words  a b c d e f g h
        chunk1 a b c d e
        chunk2       d e f g h
    """
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap must be smaller than the chunk size")

    # Line breaks are treated like spaces when counting words.
    words = text.split()
    chunks = []
    step = chunk_size_words - overlap_words
    for start in range(0, len(words), step):
        window = words[start:start + chunk_size_words]
        chunk_text = " ".join(window)
        if chunk_text:
            chunks.append(chunk_text)
        if start + chunk_size_words >= len(words):
            break
    return chunks


def preprocess(text):
    """Full cleaning pipeline used for every document before chunking."""
    return remove_boilerplate(clean_text(text))
