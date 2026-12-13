"""Novelty check of the 30 holdout questions against every recorded question bank."""
import json, re, glob
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from finvest import config
D = "reports/unseen_question_evaluation/"
new = json.load(open(D + "questions_frozen.json"))
bank = []
for q in json.load(open("evaluation/queries.json")): bank.append(("eval70", q["id"], q["question"]))
for f, tag in [("evaluation/paraphrase_queries.json", "para1"), ("evaluation/paraphrase_queries_heldout.json", "para2")]:
    for k, v in json.load(open(f)).items(): bank.append((tag, k, v))
for q in json.load(open("evaluation/stress_test_questions.json")): bank.append(("stress18", q["id"], q["question"]))
for q in json.load(open("evaluation/dev_queries.json")): bank.append(("dev30", q["id"], q["question"]))
for q in json.load(open("evaluation/planted_cases.json")): bank.append(("planted", q["file"], q["sentence"]))
for f in ["data/intent/train.json", "data/intent/validation.json"]:
    for i, q in enumerate(json.load(open(f))): bank.append(("intent_" + f.split("/")[-1][:-5], str(i), q["query"]))
# questions asked in chat / demos (recorded in the conversation summary and app tests)
chat = ["What was Apple's total revenue in fiscal 2023?", "Compare Intel and AMD revenue.", "Does the analyst note about Intel contradict the filings?",
        "Which companies in the dataset reported a net loss?", "How did Microsoft's risk disclosures change between its 2022 and 2024 annual filings?",
        "Identify financial figures that appear inconsistent across reporting periods.", "What were Microsoft's profits in FY2024?", "Who runs Nvidia?"]
for i, q in enumerate(chat): bank.append(("chat_demo", str(i), q))
texts = [b[2] for b in bank]
nq = [q["question"] for q in new]
tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts + nq)
S_tf = (tf.transform(nq) @ tf.transform(texts).T).toarray()
model = SentenceTransformer(config.EMBEDDING_MODEL)
E_b = model.encode(["query: " + t for t in texts], normalize_embeddings=True, batch_size=128)
E_n = model.encode(["query: " + t for t in nq], normalize_embeddings=True)
S_em = E_n @ E_b.T
rows = []
for i, q in enumerate(new):
    j = int(S_em[i].argmax()); k = int(S_tf[i].argmax())
    em, tfv = float(S_em[i, j]), float(S_tf[i, k])
    status = "Unseen (no close match in recorded banks)" if (em < 0.90 and tfv < 0.6) else "Review"
    rows.append({"id": q["id"], "max_embedding_cosine": round(em, 3), "closest_by_embedding": f"{bank[j][0]}:{bank[j][1]} | {bank[j][2]}",
                 "max_tfidf_cosine": round(tfv, 3), "closest_by_tfidf": f"{bank[k][0]}:{bank[k][1]} | {bank[k][2]}", "auto_status": status})
out = pd.DataFrame(rows); out.to_csv(D + "novelty_check.csv", index=False)
print("bank size", len(bank)); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(out[["id", "max_embedding_cosine", "max_tfidf_cosine", "auto_status", "closest_by_embedding"]].to_string())
