"""
Main evaluation (section 5 of the examination).

Part A  retrieval: every strategy + the router variants on the 64 answerable queries
Part B  intent classification on the 70 hand-written queries (rules vs TF-IDF vs DeBERTa)
Part C  end-to-end answers for all 70 queries with the full system, and the
        ablations "no decomposition" and "no verification"
Results go to evaluation/results/.

Run:  python -m evaluation.run_evaluation [--skip-generation]
"""

import argparse
import json
import pickle
import statistics
import time

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from evaluation import metrics
from finvest import config
from finvest.investigation.investigator import Investigator
from finvest.nlp.intent import load_intent_classifier
from finvest.retrieval.retrievers import Retriever, rule_based_intent
from finvest.storage.knowledge_base import KnowledgeBase

RESULTS = config.EVAL_DIR / "results"
K = 5


def load_queries():
    return json.loads((config.EVAL_DIR / "queries.json").read_text(encoding="utf-8"))


def retrieval_scores(ranked_ids, ranked_files, query):
    relevant = set(query["relevant_chunks"])
    relevant_files = set(query["relevant_files"])
    return {
        "P@5": metrics.precision_at_k(ranked_ids, relevant, K),
        "Recall@5(doc)": metrics.recall_documents_at_k(ranked_files, relevant_files, K),
        "Hit@5": metrics.hit_at_k(ranked_ids, relevant, K),
        "MRR": metrics.reciprocal_rank(ranked_ids, relevant),
        "nDCG@10": metrics.ndcg_at_k(ranked_ids, relevant, 10),
    }


def dedupe_files(results):
    files = []
    for item in results:
        if item["file_name"] not in files:
            files.append(item["file_name"])
    return files


def part_a_retrieval(retriever, queries):
    answerable = [q for q in queries if q["expected"] != "abstain"]
    rows = []
    variants = ["bm25", "dense", "hybrid", "temporal", "graph", "adaptive", "adaptive_rules", "adaptive_oracle"]
    for query in answerable:
        for variant in variants:
            started = time.perf_counter()
            if variant == "adaptive_rules":
                ranking, _ = retriever.adaptive(query["question"], 10, intent=rule_based_intent(query["question"]))
                results = [retriever.describe(c, s) for c, s in ranking]
            elif variant == "adaptive_oracle":
                ranking, _ = retriever.adaptive(query["question"], 10, intent=query["intent"])
                results = [retriever.describe(c, s) for c, s in ranking]
            else:
                results, _ = retriever.retrieve(query["question"], variant, 10)
            latency = time.perf_counter() - started
            scores = retrieval_scores([r["chunk_id"] for r in results], dedupe_files(results), query)
            rows.append({"id": query["id"], "intent": query["intent"], "strategy": variant,
                         "latency_ms": latency * 1000, **scores})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "retrieval_per_query.csv", index=False)
    overall = frame.groupby("strategy").mean(numeric_only=True).round(3)
    by_intent = frame.pivot_table(index="intent", columns="strategy", values="nDCG@10", aggfunc="mean").round(3)
    overall.to_csv(RESULTS / "retrieval_summary.csv")
    by_intent.to_csv(RESULTS / "retrieval_ndcg_by_intent.csv")
    print(overall, "\n", by_intent)
    return overall


def part_b_intent(queries):
    gold = [q["intent"] for q in queries]
    questions = [q["question"] for q in queries]
    predictions = {"rule_based": [rule_based_intent(q) for q in questions]}
    with open(config.MODELS_DIR / "intent_tfidf_baseline.pkl", "rb") as handle:
        predictions["tfidf_logreg"] = list(handle and pickle.load(handle).predict(questions))
    classifier = load_intent_classifier()
    predictions["deberta_v3_small_finetuned"] = [classifier.predict(q) for q in questions]
    results = {}
    for name, predicted in predictions.items():
        results[name] = {"accuracy": round(accuracy_score(gold, predicted), 3),
                         "macro_f1": round(f1_score(gold, predicted, average="macro"), 3),
                         "errors": [{"id": q["id"], "gold": g, "predicted": p}
                                    for q, g, p in zip(queries, gold, predicted) if g != p]}
        print(f"intent {name}: acc={results[name]['accuracy']} macro-F1={results[name]['macro_f1']}")
    (RESULTS / "intent_on_eval_queries.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def coverage(result, query):
    """Share of the query's companies for which relevant evidence was retrieved (multi-step ablation)."""
    relevant = set(query["relevant_chunks"])
    tickers = query["tickers"] or [None]
    found = {item["ticker"] for item in result["evidence"] if item["chunk_id"] in relevant}
    company_coverage = sum(1 for t in tickers if t in found) / len(tickers)
    if query["category"] == "contradiction":
        types = {item["doc_type"] for item in result["evidence"] if item["chunk_id"] in relevant}
        both_sources = float("analyst_note" in types and len(types - {"analyst_note"}) > 0)
        return company_coverage, both_sources
    return company_coverage, None


def run_system(retriever, queries, label, **options):
    investigator = Investigator(retriever, **options)
    rows = []
    for query in queries:
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        result = investigator.investigate(query["question"])
        verification = result["verification"]
        final = result["final_answer"] if verification else result["answer"]
        claims = verification["claims"] if verification else []
        factual = [c for c in claims if c["label"] != "abstention"]
        cited = [c for c in factual if c.get("cited", bool(c["citations"]))]
        company_coverage, both_sources = coverage(result, query)
        detected_conflict = len(result["contradictions"]["genuine_contradictions"]) > 0
        rows.append({
            "id": query["id"], "category": query["category"], "intent": query["intent"], "system": label,
            "predicted_intent": result["intent"], "sub_questions": len(result["sub_questions"]),
            "answer_correct": metrics.answer_is_correct(query, final),
            "claims": len(factual),
            "claim_support_rate": (sum(c["label"] == "supported" for c in factual) / len(factual)) if factual else None,
            "citation_precision": (sum(c["label"] == "supported" for c in cited) / len(cited)) if cited else None,
            "decision": verification["decision"] if verification else "no_verification",
            "company_coverage": company_coverage, "both_sources_found": both_sources,
            "conflict_detected": detected_conflict,
            "conflict_correct": (detected_conflict == (query["expected"] == "contradiction"))
            if query["category"] == "contradiction" else None,
            "latency_s": result["timings"]["total"], "generation_s": result["timings"].get("generation"),
            "prompt_tokens": result["generation"]["prompt_tokens"], "new_tokens": result["generation"]["new_tokens"],
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
            "final_answer": final, "raw_answer": result["answer"],
        })
        print(label, query["id"], rows[-1]["answer_correct"], rows[-1]["decision"], f"{rows[-1]['latency_s']:.1f}s")
    return rows


def summarise(frame):
    def mean(series):
        values = [v for v in series if v is not None and v == v]
        return round(statistics.mean(values), 3) if values else None
    summary = {}
    for system, group in frame.groupby("system"):
        answerable = group[group["category"] != "unanswerable"]
        unanswerable = group[group["category"] == "unanswerable"]
        multi = group[group["intent"] == "multi_hop"]
        answered = answerable[[not metrics.is_abstention(str(a)) for a in answerable["final_answer"].fillna("")]]
        summary[system] = {
            "answered_rate_answerable": round(len(answered) / len(answerable), 3) if len(answerable) else None,
            "precision_of_given_answers": mean(answered["answer_correct"].astype(float)),
            "wrong_answer_rate_answerable": round(float((~answered["answer_correct"].astype(bool)).sum()) / len(answerable), 3)
            if len(answerable) else None,
            "answer_accuracy_all": mean(group["answer_correct"].astype(float)),
            "answer_accuracy_answerable": mean(answerable["answer_correct"].astype(float)),
            "abstention_accuracy_unanswerable": mean(unanswerable["answer_correct"].astype(float)),
            "false_abstention_rate": mean((answerable["decision"] == "abstain").astype(float)),
            "filtered_answer_rate": mean((group["decision"] == "accept_filtered").astype(float)),
            "claim_support_rate": mean(group["claim_support_rate"]),
            "citation_precision": mean(group["citation_precision"]),
            "multi_hop_company_coverage": mean(multi["company_coverage"]),
            "contradiction_both_sources_found": mean(group["both_sources_found"]),
            "contradiction_detection_accuracy": mean(group["conflict_correct"]),
            "accuracy_by_category": {c: mean(g["answer_correct"].astype(float)) for c, g in group.groupby("category")},
            "median_latency_s": round(float(group["latency_s"].median()), 2),
            "p90_latency_s": round(float(group["latency_s"].quantile(0.9)), 2),
            "mean_prompt_tokens": round(float(group["prompt_tokens"].mean()), 1),
            "peak_gpu_gb": round(float(group["peak_gpu_gb"].max()), 2) if group["peak_gpu_gb"].notna().any() else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--rescore", action="store_true",
                        help="recompute correctness and summaries from the saved answers (no model runs)")
    args = parser.parse_args()
    if args.rescore:
        queries = {q["id"]: q for q in load_queries()}
        frame = pd.read_csv(RESULTS / "answers_per_query.csv")
        frame["answer_correct"] = [metrics.answer_is_correct(queries[i], str(a))
                                   for i, a in zip(frame["id"], frame["final_answer"].fillna(""))]
        frame.to_csv(RESULTS / "answers_per_query.csv", index=False)
        summary = summarise(frame)
        (RESULTS / "answer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    queries = load_queries()
    knowledge_base = KnowledgeBase()
    retriever = Retriever(knowledge_base, load_intent_classifier())

    part_a_retrieval(retriever, queries)
    part_b_intent(queries)
    if args.skip_generation:
        return

    rows = run_system(retriever, queries, "full_system")
    multi_queries = [q for q in queries if q["intent"] == "multi_hop"]
    rows += run_system(retriever, multi_queries, "no_decomposition", use_decomposition=False)
    rows += run_system(retriever, queries, "no_verification", use_verification=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "answers_per_query.csv", index=False)
    summary = summarise(frame)
    (RESULTS / "answer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
