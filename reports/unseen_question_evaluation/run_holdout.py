"""
Run the 30 frozen holdout questions through the application exactly as the Streamlit app does:
KnowledgeBase() -> Retriever(kb, load_intent_classifier()) -> Investigator(retriever),
investigate(question.strip(), strategy="adaptive"). Only the question text is passed to the
system; reference answers do not exist yet and nothing is tuned. Raw results -> raw_responses.jsonl.
"""
import json, subprocess, time, traceback, datetime
import pandas as pd, torch
from finvest import config
from finvest.storage.knowledge_base import KnowledgeBase
from finvest.retrieval.retrievers import Retriever
from finvest.nlp.intent import load_intent_classifier
from finvest.investigation.investigator import Investigator

D = "reports/unseen_question_evaluation/"
questions = pd.read_csv(D + "unseen_questions_30.csv")
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
setup_started = time.perf_counter()
kb = KnowledgeBase(); retriever = Retriever(kb, load_intent_classifier()); investigator = Investigator(retriever)
setup_seconds = time.perf_counter() - setup_started
meta = {"commit": commit, "started": datetime.datetime.now().isoformat(timespec="seconds"), "generator": config.GENERATOR_MODEL,
        "embedding": config.EMBEDDING_MODEL, "nli": config.NLI_MODEL, "top_k": config.TOP_K, "strategy": "adaptive",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "setup_seconds": round(setup_seconds, 1)}
records = []
with open(D + "raw_responses.jsonl", "w") as out:
    for _, q in questions.iterrows():
        record = {"id": q["id"], "question_submitted": q["question"].strip()}
        started = time.perf_counter()
        try:
            r = investigator.investigate(q["question"].strip(), strategy="adaptive")
            v = r.get("verification") or {}
            record.update({
                "final_answer": r.get("final_answer"), "raw_answer": r.get("answer"),
                "intent": r.get("intent"), "strategy": r.get("strategy"),
                "sub_questions": [{"question": s.get("question"), "retrieval": s.get("retrieval")} for s in r.get("sub_questions", [])],
                "evidence": [{k: e.get(k) for k in ("chunk_id", "file_name", "ticker", "document_date", "doc_type", "score")} for e in r.get("evidence", [])],
                "context_files": [c.get("file_name") for c in r.get("context", [])] if r.get("context") else None,
                "decision": v.get("decision"), "supported_ratio": v.get("supported_ratio"), "system_computed": v.get("system_computed", False),
                "claims": [{"claim": c.get("claim"), "label": c.get("label"), "citations": c.get("citations"), "reason": c.get("reason")} for c in v.get("claims", [])],
                "contradictions": {k: len(r.get("contradictions", {}).get(k, [])) for k in ("genuine_contradictions", "explained_differences", "consistent")},
                "graph_facts": [f"{g['subject']} {g['relation']} {g['object']}" for g in r.get("graph_facts", [])][:10],
                "missing": r.get("missing"), "rounds": r.get("rounds"),
                "generator": (r.get("generation") or {}).get("model"), "timings": r.get("timings"), "error": None})
        except Exception as error:
            record.update({"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        record["latency_s"] = round(time.perf_counter() - started, 2)
        out.write(json.dumps(record, default=str) + "\n"); out.flush()
        print(q["id"], record.get("decision"), record.get("strategy"), record["latency_s"], flush=True)
        records.append(record)
meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
json.dump(meta, open(D + "run_metadata.json", "w"), indent=2)
rows = []
for r in records:
    cites = sorted({n for c in r.get("claims") or [] for n in (c.get("citations") or [])})
    rows.append({"id": r["id"], "question_submitted": r["question_submitted"], "final_answer": r.get("final_answer"),
                 "raw_generated_answer": r.get("raw_answer"), "predicted_intent": r.get("intent"), "retrieval_strategy": r.get("strategy"),
                 "sub_question_strategies": "; ".join(f"{s['question']} -> {(s.get('retrieval') or {}).get('strategy')}" for s in r.get("sub_questions") or []),
                 "retrieved_documents": "; ".join(dict.fromkeys(e["file_name"] for e in r.get("evidence") or [])),
                 "citation_numbers_used": cites, "verification_decision": r.get("decision"), "supported_ratio": r.get("supported_ratio"),
                 "claim_labels": "; ".join(f"{c['label']}" for c in r.get("claims") or []),
                 "system_computed": r.get("system_computed"), "generator": r.get("generator"), "latency_s": r["latency_s"], "error": r.get("error")})
pd.DataFrame(rows).to_csv(D + "application_responses_30.csv", index=False)
print(json.dumps(meta))
