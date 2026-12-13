"""
Retrieval metrics of the current code on the 70 test queries, written to reports/system_repairs/retrieval_<tag>/
(the historical files in evaluation/results/ are not touched). Usage: PYTHONPATH=. python reports/system_repairs/retrieval_check.py <tag>
"""
import sys
from pathlib import Path
import evaluation.run_evaluation as ev
from finvest.storage.knowledge_base import KnowledgeBase
from finvest.retrieval.retrievers import Retriever
from finvest.nlp.intent import load_intent_classifier

tag = sys.argv[1]
ev.RESULTS = Path(f"reports/system_repairs/retrieval_{tag}")
ev.RESULTS.mkdir(parents=True, exist_ok=True)
retriever = Retriever(KnowledgeBase(), load_intent_classifier())
ev.part_a_retrieval(retriever, ev.load_queries())
print(open(ev.RESULTS / "retrieval_summary.csv").read())
