"""
Exact and near-duplicate detection (requirement A).

1. Exact duplicates: SHA-256 hash of the normalised text. Two documents with
   the same hash have identical content (the chance of a collision is
   negligible: 2^-256).

2. Near-duplicates: MinHash, implemented from scratch.

   Each document is represented by its set of "shingles" (all sequences of 5
   consecutive words). The similarity of two documents A and B is the Jaccard
   similarity of their shingle sets:

        J(A, B) = |A ∩ B| / |A ∪ B|

   Computing this exactly for every pair is expensive. MinHash estimates it:
   apply a random hash function h to every shingle and keep the minimum value.
   For a random hash function,

        P[ min h(A) == min h(B) ] = J(A, B)

   because the minimum of A ∪ B is equally likely to be any of its elements,
   and both minima are equal exactly when that element lies in A ∩ B.
   With n independent hash functions we get a "signature" of n minima, and the
   share of positions where two signatures agree is an unbiased estimate of J.
   The standard error is about sqrt(J(1-J)/n), so n = 128 gives roughly ±0.04.

   Hash functions are of the form h(x) = (a*x + b) mod p with a large prime p
   and random a, b (a universal hash family).
"""

import hashlib
import random
import re

MERSENNE_PRIME = (1 << 61) - 1   # a large prime, convenient for modular hashing
MAX_HASH = (1 << 32) - 1


def normalise_for_hashing(text):
    """Lower-case and collapse whitespace so formatting differences do not matter."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def exact_fingerprint(text):
    """SHA-256 hex digest of the normalised text."""
    return hashlib.sha256(normalise_for_hashing(text).encode("utf-8")).hexdigest()


def make_shingles(text, shingle_size=5):
    """Return the set of word 5-grams of a text."""
    words = re.findall(r"[a-z0-9$%.,]+", text.lower())
    if len(words) < shingle_size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + shingle_size]) for i in range(len(words) - shingle_size + 1)}


class MinHasher:
    """Computes MinHash signatures with 'num_permutations' random hash functions."""

    def __init__(self, num_permutations=128, seed=42):
        generator = random.Random(seed)  # fixed seed -> reproducible signatures
        self.num_permutations = num_permutations
        self.a_values = [generator.randint(1, MERSENNE_PRIME - 1) for _ in range(num_permutations)]
        self.b_values = [generator.randint(0, MERSENNE_PRIME - 1) for _ in range(num_permutations)]

    @staticmethod
    def _base_hash(shingle):
        """Map a shingle string to a 32-bit integer (stable across Python runs)."""
        digest = hashlib.md5(shingle.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "little")

    def signature(self, text):
        shingles = make_shingles(text)
        base_hashes = [self._base_hash(shingle) for shingle in shingles]
        signature = []
        for a, b in zip(self.a_values, self.b_values):
            if not base_hashes:
                signature.append(MAX_HASH)
                continue
            minimum = min(((a * x + b) % MERSENNE_PRIME) & MAX_HASH for x in base_hashes)
            signature.append(minimum)
        return signature

    @staticmethod
    def estimated_jaccard(signature_a, signature_b):
        """Share of positions where the two signatures agree."""
        matches = sum(1 for x, y in zip(signature_a, signature_b) if x == y)
        return matches / len(signature_a)


def exact_jaccard(text_a, text_b):
    """The true Jaccard similarity, used only in tests to check the estimate."""
    set_a, set_b = make_shingles(text_a), make_shingles(text_b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def find_near_duplicate(new_signature, existing_signatures, threshold):
    """
    Compare a new signature with all stored ones.
    existing_signatures: dict {doc_id: signature}
    Returns (doc_id, similarity) of the most similar document above the
    threshold, or (None, best_similarity).
    """
    best_id, best_similarity = None, 0.0
    for doc_id, signature in existing_signatures.items():
        similarity = MinHasher.estimated_jaccard(new_signature, signature)
        if similarity > best_similarity:
            best_id, best_similarity = doc_id, similarity
    if best_similarity >= threshold:
        return best_id, best_similarity
    return None, best_similarity
