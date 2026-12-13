"""
Blind run of the frozen holdout questions (Stage 11). Only the question text reaches the system, exactly as in the
Streamlit app: KnowledgeBase -> Retriever -> Investigator.investigate(question, strategy="adaptive").
The SHA-256 of questions_frozen.json is checked against FROZEN.txt before the run.
"""
import datetime, hashlib, json, subprocess, time, traceback
import torch
from finvest import config
from finvest.storage.knowledge_base import KnowledgeBase
from finvest.retrieval.retrievers import Retriever
from finvest.nlp.intent import load_intent_classifier
from finvest.investigation.investigator import Investigator

D = "reports/holdout_evaluation/"
frozen = open(D + "FROZEN.txt").read()
digest = hashlib.sha256(open(D + "questions_frozen.json", "rb").read()).hexdigest()
assert digest in frozen, "questions_frozen.json changed after freezing"
questions = json.load(open(D + "questions_frozen.json"))
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
kb = KnowledgeBase(); investigator = Investigator(Retriever(kb, load_intent_classifier()))
meta = {"commit": commit, "questions_sha256": digest, "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "generator": config.GENERATOR_MODEL, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
with open(D + "raw_responses.jsonl", "w") as out:
    for q in questions:
        record = {"id": q["id"], "question": q["question"]}
        started = time.perf_counter()
        try:
            r = investigator.investigate(q["question"], strategy="adaptive")
            v = r.get("verification") or {}
            record.update({"final_answer": r.get("final_answer"), "raw_answer": r.get("answer"), "decision": v.get("decision"),
                           "strategy": r.get("strategy"), "intent": r.get("intent"),
                           "evidence": [e.get("file_name") for e in r.get("evidence", [])][:8],
                           "claims": [{"claim": c.get("claim"), "label": c.get("label"), "reason": c.get("reason")} for c in v.get("claims", [])],
                           "error": None})
        except Exception as error:
            record.update({"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        record["latency_s"] = round(time.perf_counter() - started, 2)
        out.write(json.dumps(record, default=str) + "\n"); out.flush()
        print(q["id"], record.get("decision"), record["latency_s"], flush=True)
meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
json.dump(meta, open(D + "run_metadata.json", "w"), indent=2)
print("HOLDOUT_DONE")
