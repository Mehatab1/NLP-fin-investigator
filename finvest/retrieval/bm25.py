"""
BM25 lexical retrieval, implemented from scratch (requirement B).

Mathematical basis
------------------
BM25 ("Best Matching 25") scores a document D for a query Q = q1..qn as

    score(D, Q) = sum over query terms q of
                  IDF(q) * f(q, D) * (k1 + 1) / ( f(q, D) + k1 * (1 - b + b * |D| / avgdl) )

  f(q, D)  how often term q occurs in D (term frequency)
  |D|      length of D in tokens, avgdl the average length over the collection
  k1       controls term-frequency SATURATION (typical 1.2-2.0). The 5th
           occurrence of a word adds much less than the 1st: as f grows, the
           fraction approaches (k1 + 1), so repeated words cannot dominate.
  b        controls LENGTH NORMALISATION (0 = none, 1 = full). Long documents
           contain more words by chance, so their term counts are scaled down.

  IDF(q) = ln( (N - n(q) + 0.5) / (n(q) + 0.5) + 1 )
  N        number of documents (here: chunks), n(q) number containing q.
  Rare terms ("Xilinx", "FY2024") get a high weight, common terms ("company")
  a weight near zero. The "+1" inside the log keeps the IDF positive.

BM25 comes from the probabilistic relevance framework (Robertson & Zaragoza,
2009): it approximates the log-odds that a document is relevant given the
term counts, under a model in which term counts follow a mixture distribution
("eliteness"). k1 and b are the practical simplification of that model.

Why it matters here: exact-terminology queries ("Exhibit 21", "diluted EPS",
"Q3 fiscal 2025") need exact token matches, which dense embeddings blur.

Incremental updates: the index stores raw counts (postings and lengths), and
IDF and avgdl are computed at query time, so adding a document never requires
rebuilding the index.
"""

import math
import pickle
import re
from collections import Counter, defaultdict

STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with", "at", "from",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "as", "what", "which",
    "who", "how", "did", "do", "does", "has", "have", "had", "i", "me", "we", "our", "you",
}


def tokenize(text):
    """
    Lower-case and split into word tokens. Numbers with decimals stay whole
    ("26.0"), and tokens such as "fy2024" or "q3" are kept, because they carry
    meaning in financial text. Stop words are removed.
    """
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [token for token in tokens if token not in STOP_WORDS]


class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.postings = defaultdict(dict)   # term -> {chunk_id: term frequency}
        self.doc_lengths = {}               # chunk_id -> number of tokens
        self.total_length = 0

    # ----------------------------------------------------------- indexing
    def add(self, chunk_id, text):
        """Add one chunk. Cost is proportional to the chunk length only."""
        tokens = tokenize(text)
        for term, count in Counter(tokens).items():
            self.postings[term][chunk_id] = count
        self.doc_lengths[chunk_id] = len(tokens)
        self.total_length += len(tokens)

    @property
    def num_documents(self):
        return len(self.doc_lengths)

    @property
    def average_length(self):
        return self.total_length / max(self.num_documents, 1)

    def idf(self, term):
        n_containing = len(self.postings.get(term, {}))
        return math.log((self.num_documents - n_containing + 0.5) / (n_containing + 0.5) + 1)

    # ----------------------------------------------------------- searching
    def score_all(self, query):
        """Return {chunk_id: BM25 score} for every chunk sharing a term with the query."""
        scores = defaultdict(float)
        average_length = self.average_length
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            idf = self.idf(term)
            for chunk_id, term_frequency in self.postings[term].items():
                length_ratio = self.doc_lengths[chunk_id] / average_length
                denominator = term_frequency + self.k1 * (1 - self.b + self.b * length_ratio)
                scores[chunk_id] += idf * term_frequency * (self.k1 + 1) / denominator
        return scores

    def search(self, query, top_k=10, allowed_ids=None):
        """Return the top_k (chunk_id, score) pairs, best first."""
        scores = self.score_all(query)
        if allowed_ids is not None:
            scores = {cid: s for cid, s in scores.items() if cid in allowed_ids}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    # ----------------------------------------------------------- saving
    def save(self, path):
        with open(path, "wb") as handle:
            pickle.dump({"k1": self.k1, "b": self.b, "postings": dict(self.postings),
                         "doc_lengths": self.doc_lengths, "total_length": self.total_length}, handle)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        index = cls(data["k1"], data["b"])
        index.postings = defaultdict(dict, data["postings"])
        index.doc_lengths = data["doc_lengths"]
        index.total_length = data["total_length"]
        return index
