"""
Natural Language Inference (NLI) and semantic similarity (task list C).

NLI decides for a pair (premise, hypothesis) whether the premise ENTAILS the
hypothesis, CONTRADICTS it, or is NEUTRAL. We use a cross-encoder
(cross-encoder/nli-deberta-v3-small, trained on SNLI + MultiNLI): premise and
hypothesis are fed TOGETHER through one transformer, so every word of the
claim can attend to every word of the evidence. This is slower than comparing
two separate embeddings but much more precise, which matters for verification.

Used by
  - the verifier (is a generated claim entailed by its cited evidence?)
  - contradiction detection (do two statements contradict each other?)

Semantic similarity uses the bi-encoder embeddings from retrieval/dense.py
(cosine similarity) and is used to pair related statements cheaply before the
expensive NLI step.
"""

from functools import lru_cache

import numpy as np

from finvest import config


@lru_cache(maxsize=1)
def load_nli_model():
    from sentence_transformers import CrossEncoder
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(config.NLI_MODEL, device=device)
    labels = [model.config.id2label[i].lower() for i in range(len(model.config.id2label))]
    return model, labels


def nli_scores(pairs, batch_size=32):
    """
    pairs: list of (premise, hypothesis).
    Returns a list of dicts {"entailment", "neutral", "contradiction"} with probabilities.
    """
    if not pairs:
        return []
    model, labels = load_nli_model()
    logits = model.predict(pairs, batch_size=batch_size, show_progress_bar=False, apply_softmax=False)
    logits = np.asarray(logits)
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return [dict(zip(labels, row.tolist())) for row in probabilities]


def best_support(claim, evidence_sentences):
    """
    Compare one claim with many evidence sentences/windows.
    Returns (best entailment prob, best contradiction prob, index of best entailing sentence).
    """
    if not evidence_sentences:
        return 0.0, 0.0, None
    results = nli_scores([(sentence, claim) for sentence in evidence_sentences])
    entailments = [r["entailment"] for r in results]
    contradictions = [r["contradiction"] for r in results]
    best_index = int(np.argmax(entailments))
    return entailments[best_index], max(contradictions), best_index


def cosine_similarity_matrix(embedder, texts_a, texts_b):
    """Semantic similarity between two lists of texts (vectors are normalised)."""
    vectors_a = embedder.encode_passages(texts_a)
    vectors_b = embedder.encode_passages(texts_b)
    return vectors_a @ vectors_b.T
