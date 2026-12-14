"""Run the system on the development set and print diagnostics (debugging aid)."""
import json, sys
from evaluation import metrics
from finvest import config
from finvest.investigation.investigator import Investigator
from finvest.nlp.intent import load_intent_classifier
from finvest.retrieval.retrievers import Retriever
from finvest.storage.knowledge_base import KnowledgeBase

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 30
queries = json.loads((config.EVAL_DIR / "dev_queries.json").read_text(encoding="utf-8"))[:limit]
investigator = Investigator(Retriever(KnowledgeBase(), load_intent_classifier()))
correct = 0
for q in queries:
    r = investigator.investigate(q["question"])
    ok = metrics.answer_is_correct(q, r["final_answer"])
    correct += ok
    print(f"\n{q['id']} {ok} intent={r['intent']} | {q['question']} | ref {q['reference_answer']}")
    print("  evidence:", [e["file_name"] for e in r["context"]])
    print("  raw:", r["answer"][:250].replace("\n", " "))
    print("  claims:", [(c["label"], c.get("entailment"), c.get("numbers_grounded")) for c in r["verification"]["claims"]], r["verification"]["decision"])
print(f"\nDEV ACCURACY {correct}/{len(queries)}")
