"""
Robustness to rephrasing: every evaluation question has a hand-written
paraphrase (evaluation/paraphrase_queries.json) that keeps the meaning but
uses different words (synonyms, "FY23", "who runs ...", "bottom line").
For each retrieval strategy we compare Hit@5 / nDCG@10 of the original and
the paraphrased wording on the 64 answerable questions, and report what the
query analysis detected (companies, years, metrics).

Run:  python -m evaluation.paraphrase_test [--answers] [--tag NAME]
"""

import argparse
import json

import pandas as pd

from evaluation import metrics
from evaluation.run_evaluation import RESULTS, load_queries, retrieval_scores, dedupe_files, run_system
from finvest import config
from finvest.investigation.investigator import metrics_in
from finvest.nlp.intent import load_intent_classifier
from finvest.retrieval import query_analysis
from finvest.retrieval.normalise import normalise_query
from finvest.retrieval.retrievers import Retriever
from finvest.storage.knowledge_base import KnowledgeBase

STRATEGIES = ["bm25", "dense", "hybrid", "adaptive"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also run the full system on the paraphrases")
    parser.add_argument("--originals", action="store_true", help="also run the full system on the original wording (regression check)")
    parser.add_argument("--tag", default="before")
    parser.add_argument("--file", default="paraphrase_queries.json",
                        help="paraphrase set; paraphrase_queries_heldout.json was written after the rules and never used to tune them")
    parser.add_argument("--no-normalise", action="store_true", help="ablation: switch query normalisation off")
    args = parser.parse_args()
    paraphrases = json.loads((config.EVAL_DIR / args.file).read_text(encoding="utf-8"))
    normalise = normalise_query
    if args.no_normalise:   # ablation: the system as it was before normalisation
        import re
        from finvest.retrieval import retrievers
        from finvest.investigation import investigator
        retrievers.normalise_query = investigator.normalise_query = normalise = (lambda text: text)
        query_analysis.YEAR_PATTERN = re.compile(r"\b(20\d\d)\b")
    queries = load_queries()
    retriever = Retriever(KnowledgeBase(), load_intent_classifier())
    rows, analysis_rows = [], []
    for query in queries:
        variants = {"original": query["question"], "paraphrase": paraphrases[query["id"]]}
        for wording, text in variants.items():
            text_seen = normalise(text)   # what the system actually analyses
            a = query_analysis.analyse(text_seen)
            analysis_rows.append({"id": query["id"], "wording": wording, "text": text,
                                  "companies": a["companies"], "years": a["years"], "metrics": metrics_in(text_seen),
                                  "intent": retriever.predict_intent(text_seen), "normalised": text_seen})
            if query["expected"] == "abstain":
                continue
            for strategy in STRATEGIES:
                results, _ = retriever.retrieve(text, strategy, 10)
                scores = retrieval_scores([r["chunk_id"] for r in results], dedupe_files(results), query)
                rows.append({"id": query["id"], "category": query["category"], "wording": wording,
                             "strategy": strategy, **scores})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / f"paraphrase_retrieval_{args.tag}.csv", index=False)
    pd.DataFrame(analysis_rows).to_csv(RESULTS / f"paraphrase_analysis_{args.tag}.csv", index=False)
    table = frame.pivot_table(index="strategy", columns="wording", values=["Hit@5", "nDCG@10"]).round(3)
    print(table)
    # Questions where the paraphrase loses the evidence (adaptive)
    adaptive = frame[frame.strategy == "adaptive"].pivot_table(index="id", columns="wording", values="Hit@5")
    lost = adaptive[(adaptive["original"] == 1) & (adaptive["paraphrase"] == 0)]
    print("lost by paraphrase (adaptive Hit@5 1 -> 0):", list(lost.index))
    analysis = pd.DataFrame(analysis_rows).pivot(index="id", columns="wording")
    for qid, row in analysis.iterrows():
        diffs = [f"{field}: {row[(field, 'original')]} -> {row[(field, 'paraphrase')]}"
                 for field in ["companies", "years", "metrics", "intent"]
                 if str(row[(field, 'original')]) != str(row[(field, 'paraphrase')])]
        if diffs:
            print(qid, " | ".join(diffs))
    summary = {"retrieval": {s: {w: {m: round(float(frame[(frame.strategy == s) & (frame.wording == w)][m].mean()), 3)
                                       for m in ["Hit@5", "nDCG@10"]} for w in variants} for s in STRATEGIES},
               "lost_by_paraphrase": list(lost.index)}
    if args.answers:
        para_queries = [dict(q, question=paraphrases[q["id"]]) for q in queries]
        answer_rows = run_system(retriever, para_queries, "paraphrase")
        answers = pd.DataFrame(answer_rows)
        answers.to_csv(RESULTS / f"paraphrase_answers_{args.tag}.csv", index=False)
        answerable = answers[answers.category != "unanswerable"]
        summary["answers"] = {
            "accuracy_answerable": round(float(answerable.answer_correct.astype(float).mean()), 3),
            "abstention_unanswerable": round(float(answers[answers.category == "unanswerable"].answer_correct.astype(float).mean()), 3),
            "wrong": [i for i, c, f in zip(answerable.id, answerable.answer_correct, answerable.final_answer)
                      if not c and not metrics.is_abstention(str(f))],
            "abstained": [i for i, f in zip(answerable.id, answerable.final_answer) if metrics.is_abstention(str(f))],
        }
        print(json.dumps(summary["answers"], indent=1))
    if args.originals:
        original_rows = pd.DataFrame(run_system(retriever, queries, "original"))
        original_rows.to_csv(RESULTS / f"paraphrase_original_answers_{args.tag}.csv", index=False)
        answerable = original_rows[original_rows.category != "unanswerable"]
        summary["original_answers"] = {
            "accuracy_answerable": round(float(answerable.answer_correct.astype(float).mean()), 3),
            "abstention_unanswerable": round(float(original_rows[original_rows.category == "unanswerable"].answer_correct.astype(float).mean()), 3)}
        print(json.dumps(summary["original_answers"], indent=1))
    (RESULTS / f"paraphrase_summary_{args.tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
