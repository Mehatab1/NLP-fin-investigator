"""
Dense (semantic) retrieval with sentence embeddings and FAISS (requirement B).

A sentence-transformer maps every chunk to a vector (384 numbers for
MiniLM). Texts with similar meaning get vectors pointing in similar
directions, even when they share no words ("profit" vs "net income").
Vectors are L2-normalised, so the inner product equals cosine similarity:

    cos(u, v) = u . v / (|u| |v|)  =  u . v   when |u| = |v| = 1

Two FAISS index types are compared in experiment G5:
    IndexFlatIP   exact search: compares the query with every vector, O(N)
    IndexHNSWFlat approximate search on a Hierarchical Navigable Small World
                  graph: about O(log N) per query, may miss some neighbours
Both are wrapped in IndexIDMap2 so that vectors carry our chunk ids and new
chunks can be added at any time (incremental indexing).
"""

from functools import lru_cache

import faiss
import numpy as np

from finvest import config

# Some embedding models expect a prefix telling them what the text is
QUERY_PREFIX = {"intfloat/e5-small-v2": "query: ",
                "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}
PASSAGE_PREFIX = {"intfloat/e5-small-v2": "passage: "}


@lru_cache(maxsize=4)
def load_embedder(model_name):
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(model_name, device=device)


class Embedder:
    def __init__(self, model_name=config.EMBEDDING_MODEL):
        self.model_name = model_name
        self.model = load_embedder(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def encode_passages(self, texts, batch_size=64):
        prefix = PASSAGE_PREFIX.get(self.model_name, "")
        vectors = self.model.encode([prefix + t for t in texts], batch_size=batch_size,
                                    normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")

    def encode_query(self, query):
        prefix = QUERY_PREFIX.get(self.model_name, "")
        vector = self.model.encode([prefix + query], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vector, dtype="float32")


class DenseIndex:
    def __init__(self, dimension, approximate=False):
        self.approximate = approximate
        if approximate:
            base = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
            base.hnsw.efSearch = 64
        else:
            base = faiss.IndexFlatIP(dimension)
        self.index = faiss.IndexIDMap2(base)

    def add(self, chunk_ids, vectors):
        self.index.add_with_ids(vectors, np.asarray(chunk_ids, dtype="int64"))

    def search(self, query_vector, top_k=10, allowed_ids=None):
        if allowed_ids is not None:
            return self.search_allowed(query_vector, top_k, allowed_ids)
        scores, ids = self.index.search(query_vector, max(top_k, 1))
        return [(int(chunk_id), float(score)) for chunk_id, score in zip(ids[0], scores[0]) if chunk_id != -1]

    def search_allowed(self, query_vector, top_k, allowed_ids):
        """Exact search restricted to the allowed chunks.

        Taking a global top-N and filtering it afterwards can miss allowed chunks that rank
        below the cut-off (or return nothing for a small filter), so every allowed chunk is
        scored instead: its stored vector times the query vector, the same inner product the
        flat index computes.
        """
        stored = self.stored_ids()
        candidates = sorted(int(chunk_id) for chunk_id in allowed_ids if int(chunk_id) in stored)
        if not candidates or top_k <= 0:
            return []
        vectors = np.vstack([self.index.reconstruct(chunk_id) for chunk_id in candidates])
        scores = vectors @ np.asarray(query_vector, dtype="float32")[0]
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(candidates[i], float(scores[i])) for i in order]

    def stored_ids(self):
        """Chunk ids held by the index (cached until vectors are added)."""
        cache = getattr(self, "_stored_ids", None)
        if cache is None or cache[0] != self.index.ntotal:
            ids = set(faiss.vector_to_array(self.index.id_map).tolist())
            self._stored_ids = cache = (self.index.ntotal, ids)
        return cache[1]

    def save(self, path):
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path, approximate=False):
        dense = cls.__new__(cls)
        dense.approximate = approximate
        dense.index = faiss.read_index(str(path))
        return dense
