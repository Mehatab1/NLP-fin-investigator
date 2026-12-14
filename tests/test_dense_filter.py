"""Filtered dense search must be exact: every allowed chunk is scored, not only a global top-N."""

import numpy as np

from finvest.retrieval.dense import DenseIndex


def make_index(approximate=False, n=600, dimension=8, seed=1):
    generator = np.random.default_rng(seed)
    vectors = generator.normal(size=(n, dimension)).astype("float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = DenseIndex(dimension, approximate=approximate)
    ids = list(range(1000, 1000 + n))
    index.add(ids, vectors)
    return index, dict(zip(ids, vectors))


def brute_force(vectors, query, top_k, allowed):
    scored = sorted(((float(vectors[i] @ query[0]), i) for i in allowed), key=lambda pair: -pair[0])
    return [i for _, i in scored[:top_k]]


def test_filtered_search_matches_brute_force():
    index, vectors = make_index()
    query = np.asarray([vectors[1000]])
    allowed = set(range(1300, 1340))
    result = index.search(query, 10, allowed)
    assert [i for i, _ in result] == brute_force(vectors, query, 10, allowed)
    assert all(i in allowed for i, _ in result)


def test_allowed_chunks_below_global_cutoff_are_found():
    index, vectors = make_index()
    query = np.asarray([vectors[1000]])
    # the 5 chunks least similar to the query: far below any global top-200
    worst = brute_force(vectors, -query, 5, vectors.keys())
    result = index.search(query, 5, set(worst))
    assert sorted(i for i, _ in result) == sorted(worst)


def test_filter_edge_cases():
    index, vectors = make_index()
    query = np.asarray([vectors[1000]])
    assert index.search(query, 5, set()) == []
    assert index.search(query, 5, {42, 43}) == []          # ids not in the index are ignored
    assert len(index.search(query, 5, {1001, 1002})) == 2   # fewer allowed chunks than top_k


def test_unfiltered_search_unchanged():
    index, vectors = make_index()
    query = np.asarray([vectors[1000]])
    result = index.search(query, 3)
    assert [i for i, _ in result] == brute_force(vectors, query, 3, vectors.keys())
    assert result[0][0] == 1000


def test_filtered_search_is_exact_for_hnsw_too():
    index, vectors = make_index(approximate=True)
    query = np.asarray([vectors[1000]])
    allowed = set(range(1500, 1520))
    assert [i for i, _ in index.search(query, 5, allowed)] == brute_force(vectors, query, 5, allowed)


def test_new_vectors_are_searchable_after_add():
    index, vectors = make_index(n=50)
    query = np.asarray([vectors[1000]])
    assert index.search(query, 1, {5000}) == []
    index.add([5000], query)
    assert index.search(query, 1, {5000})[0][0] == 5000
