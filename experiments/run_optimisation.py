"""
Resource-constrained optimisation experiments (requirement G).

All choices are made on the DEVELOPMENT queries (evaluation/dev_queries.json)
and, for retrieval, also reported on the test queries for transparency.

  G1  generator model size        Qwen2.5 0.5B / 1.5B / 7B   accuracy, latency, tokens/s, GPU memory
  G2  chunk size                  100 / 200 / 400 words       retrieval quality, number of chunks, build time
  G3  retrieval depth             k = 1, 3, 5, 10, 20          recall / hit rate
  G4  embedding model             MiniLM-L6 / bge-small / e5-small   retrieval quality, encode speed
  G5  exact vs approximate index  FAISS Flat vs HNSW           recall overlap, query latency (corpus + 200k synthetic)
  G6  context length              3 / 6 / 10 passages          accuracy, prompt tokens, latency
  G7  generation latency          measured inside G1 and G6

Run:  python -m experiments.run_optimisation [--only G2,G4]
Results: experiments/results/*.csv and optimisation_summary.json
"""

import argparse
import csv
import json
import shutil
import statistics
import time

import faiss
import numpy as np
import pandas as pd
import torch

from evaluation import metrics
from finvest import config
from finvest.investigation.investigator import Investigator
from finvest.nlp.intent import load_intent_classifier
from finvest.retrieval.dense import DenseIndex, Embedder
from finvest.retrieval.retrievers import Retriever
from finvest.storage.knowledge_base import KnowledgeBase

OUT = config.EXPERIMENTS_DIR / "results"
TMP = config.DATA_DIR / "experiment_indexes"


def load(name):
    return json.loads((config.EVAL_DIR / name).read_text())


def relevant_chunks(retriever, query):
    """Relevance computed for ANY chunking: chunk of a query company that contains an answer key."""
    relevant = set()
    for chunk_id, row in retriever.chunk_table().items():
        if row["ticker"] in query["tickers"] and any(k.lower() in row["text"].lower() for k in query["answer_keys"]):
            relevant.add(chunk_id)
    return relevant


def retrieval_quality(retriever, queries, strategy="hybrid", k=10):
    rows = []
    for query in queries:
        relevant = relevant_chunks(retriever, query)
        if not relevant:
            continue
        started = time.perf_counter()
        results, _ = retriever.retrieve(query["question"], strategy, k)
        latency = (time.perf_counter() - started) * 1000
        ids = [r["chunk_id"] for r in results]
        rows.append({"Hit@5": metrics.hit_at_k(ids, relevant, 5), "MRR": metrics.reciprocal_rank(ids, relevant),
                     "nDCG@10": metrics.ndcg_at_k(ids, relevant, 10), "latency_ms": latency})
    frame = pd.DataFrame(rows)
    return {**frame.mean().round(3).to_dict(), "queries_with_relevant": len(frame)}


def manifest_rows():
    with open(config.DATA_DIR / "manifest.csv") as handle:
        return list(csv.DictReader(handle))


def build_variant(name, chunk_size, embedding_model, approximate=False):
    folder = TMP / name
    if folder.exists():
        shutil.rmtree(folder)
    started = time.perf_counter()
    knowledge_base = KnowledgeBase(index_dir=folder, embedding_model=embedding_model, approximate_index=approximate,
                                   chunk_size=chunk_size, chunk_overlap=max(10, chunk_size // 5), run_nlp=False)
    for row in manifest_rows():
        knowledge_base.add_document(config.DATA_DIR / row["file"], hints=row)
    build_seconds = time.perf_counter() - started
    return knowledge_base, build_seconds


def g2_g4_chunking_and_embeddings(dev, test):
    rows = []
    variants = [("chunk100_minilm", 100, "sentence-transformers/all-MiniLM-L6-v2"),
                ("chunk200_minilm", 200, "sentence-transformers/all-MiniLM-L6-v2"),
                ("chunk400_minilm", 400, "sentence-transformers/all-MiniLM-L6-v2"),
                ("chunk200_bge", 200, "BAAI/bge-small-en-v1.5"),
                ("chunk200_e5", 200, "intfloat/e5-small-v2")]
    for name, size, model in variants:
        knowledge_base, seconds = build_variant(name, size, model)
        retriever = Retriever(knowledge_base, load_intent_classifier())
        for strategy in ["dense", "hybrid"]:
            for split, queries in [("dev", dev), ("test", test)]:
                quality = retrieval_quality(retriever, queries, strategy)
                rows.append({"variant": name, "chunk_size": size, "embedding_model": model.split("/")[-1],
                             "strategy": strategy, "split": split, "chunks": knowledge_base.bm25.num_documents,
                             "build_seconds": round(seconds, 1), **quality})
                print(rows[-1])
        del knowledge_base, retriever
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "G2_G4_chunk_size_and_embeddings.csv", index=False)
    return frame


def g3_depth(retriever, dev, test):
    rows = []
    for split, queries in [("dev", dev), ("test", test)]:
        for k in [1, 3, 5, 10, 20]:
            hits, recalls = [], []
            for query in queries:
                relevant = relevant_chunks(retriever, query)
                if not relevant:
                    continue
                results, _ = retriever.retrieve(query["question"], "adaptive", k)
                ids = [r["chunk_id"] for r in results]
                relevant_files = {retriever.chunk_table()[c]["file_name"] for c in relevant}
                files = list(dict.fromkeys(r["file_name"] for r in results))
                hits.append(metrics.hit_at_k(ids, relevant, k))
                recalls.append(metrics.recall_documents_at_k(files, relevant_files, k))
            rows.append({"split": split, "k": k, "Hit@k": round(statistics.mean(hits), 3),
                         "doc_recall@k": round(statistics.mean(recalls), 3)})
            print(rows[-1])
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "G3_retrieval_depth.csv", index=False)
    return frame


def g5_index(knowledge_base, dev):
    rows = []
    # (a) on our corpus: compare HNSW results with exact results
    exact = knowledge_base.dense
    vectors = exact.index.index.reconstruct_n(0, exact.index.ntotal) if False else None
    ids = faiss.vector_to_array(exact.index.id_map)
    flat = faiss.downcast_index(exact.index.index)
    vectors = flat.reconstruct_n(0, flat.ntotal)
    embedder = knowledge_base.embedder
    query_vectors = np.vstack([embedder.encode_query(q["question"]) for q in dev])

    def benchmark(name, base_vectors, base_ids, queries, ef_values):
        exact_index = faiss.IndexFlatIP(base_vectors.shape[1])
        exact_index.add(base_vectors)
        started = time.perf_counter()
        _, exact_neighbours = exact_index.search(queries, 10)
        exact_ms = (time.perf_counter() - started) * 1000 / len(queries)
        rows.append({"dataset": name, "index": "Flat (exact)", "vectors": len(base_vectors), "efSearch": None,
                     "recall@10_vs_exact": 1.0, "ms_per_query": round(exact_ms, 3), "build_s": 0.0})
        started = time.perf_counter()
        hnsw = faiss.IndexHNSWFlat(base_vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        hnsw.add(base_vectors)
        build = time.perf_counter() - started
        for ef in ef_values:
            hnsw.hnsw.efSearch = ef
            started = time.perf_counter()
            _, neighbours = hnsw.search(queries, 10)
            ms = (time.perf_counter() - started) * 1000 / len(queries)
            recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(neighbours, exact_neighbours)])
            rows.append({"dataset": name, "index": "HNSW M=32", "vectors": len(base_vectors), "efSearch": ef,
                         "recall@10_vs_exact": round(float(recall), 3), "ms_per_query": round(ms, 3), "build_s": round(build, 2)})
            print(rows[-1])

    faiss.omp_set_num_threads(1)   # single-thread timing is more comparable
    benchmark("corpus", vectors, ids, query_vectors, [16, 64, 128])
    generator = np.random.default_rng(0)
    synthetic = generator.standard_normal((200_000, vectors.shape[1])).astype("float32")
    synthetic /= np.linalg.norm(synthetic, axis=1, keepdims=True)
    synthetic_queries = synthetic[generator.choice(len(synthetic), 200, replace=False)] + \
        0.05 * generator.standard_normal((200, vectors.shape[1])).astype("float32")
    benchmark("synthetic_200k", synthetic, None, synthetic_queries.astype("float32"), [16, 64, 128])
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "G5_exact_vs_approximate.csv", index=False)
    return frame


def end_to_end(retriever, queries, model, max_context):
    investigator = Investigator(retriever, generator_model=model, max_context=max_context)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for query in queries:
        result = investigator.investigate(query["question"])
        generation = result["generation"]
        rows.append({"correct": metrics.answer_is_correct(query, result["final_answer"]),
                     "support": result["verification"]["supported_ratio"],
                     "latency_s": result["timings"]["total"], "generation_s": generation["generation_seconds"],
                     "prompt_tokens": generation["prompt_tokens"], "new_tokens": generation["new_tokens"]})
    frame = pd.DataFrame(rows)
    return {"model": model.split("/")[-1], "max_context": max_context, "accuracy": round(frame["correct"].mean(), 3),
            "claim_support": round(frame["support"].mean(), 3), "median_latency_s": round(frame["latency_s"].median(), 2),
            "median_generation_s": round(frame["generation_s"].median(), 2),
            "tokens_per_second": round(frame["new_tokens"].sum() / frame["generation_s"].sum(), 1),
            "mean_prompt_tokens": round(frame["prompt_tokens"].mean(), 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def g1_g6_generation(retriever, dev):
    from finvest.generation.generator import load_generator
    rows = []
    for model in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
        rows.append({"experiment": "G1_model_size", **end_to_end(retriever, dev, model, config.MAX_CONTEXT_CHUNKS)})
        print(rows[-1])
        load_generator.cache_clear()
        torch.cuda.empty_cache()
    for context in [3, 6, 10]:
        rows.append({"experiment": "G6_context_length", **end_to_end(retriever, dev, config.GENERATOR_MODEL, context)})
        print(rows[-1])
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "G1_G6_G7_generation.csv", index=False)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="G1,G2,G3,G4,G5,G6")
    args = parser.parse_args()
    selected = set(args.only.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    dev = load("dev_queries.json")
    test = [q for q in load("queries.json") if q["expected"] != "abstain"]
    knowledge_base = KnowledgeBase()
    retriever = Retriever(knowledge_base, load_intent_classifier())
    if "G3" in selected:
        g3_depth(retriever, dev, test)
    if "G5" in selected:
        g5_index(knowledge_base, dev)
    if "G1" in selected or "G6" in selected:
        g1_g6_generation(retriever, dev)
    if "G2" in selected or "G4" in selected:
        g2_g4_chunking_and_embeddings(dev, test)


if __name__ == "__main__":
    main()
