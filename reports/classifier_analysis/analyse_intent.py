"""Read-only analysis of the intent classifiers on the 70 test queries (P2.5). Prints JSON."""
import json, collections
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

R = json.load(open("evaluation/results/intent_on_eval_queries.json"))
queries = json.load(open("evaluation/queries.json"))
train = json.load(open("data/intent/train.json")); val = json.load(open("data/intent/validation.json"))
gold = {q["id"]: q["intent"] for q in queries}
labels = sorted(set(gold.values()))
text_key = next(k for k in train[0] if k in ("text", "question", "query"))
label_key = next(k for k in train[0] if k in ("label", "intent"))
out = {"test_class_counts": dict(collections.Counter(gold.values())),
       "train_class_counts": dict(collections.Counter(x[label_key] for x in train)),
       "validation_class_counts": dict(collections.Counter(x[label_key] for x in val))}
for system, result in R.items():
    predicted = dict(gold)
    for e in result["errors"]:
        predicted[e["id"]] = e["predicted"]
    confusion = collections.Counter((gold[i], predicted[i]) for i in gold)
    per_class = {c: f"{sum(confusion[(c, c)] for _ in [0])}/{sum(v for (g, p), v in confusion.items() if g == c)}" for c in labels}
    out[system] = {"accuracy": result["accuracy"], "macro_f1": result["macro_f1"], "per_class_correct": per_class,
                   "confusions": {f"{g}->{p}": v for (g, p), v in sorted(confusion.items()) if g != p}}
both = {}
for system in R:
    both[system] = {e["id"] for e in R[system]["errors"]}
out["errors_only_deberta"] = sorted(both["deberta_v3_small_finetuned"] - both["rule_based"])
out["errors_only_rules"] = sorted(both["rule_based"] - both["deberta_v3_small_finetuned"])
out["errors_both"] = sorted(both["rule_based"] & both["deberta_v3_small_finetuned"])
# leakage / distribution shift: nearest training question for each test question
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([x[text_key] for x in train + val] + [q["question"] for q in queries])
train_matrix = vectorizer.transform([x[text_key] for x in train + val])
test_matrix = vectorizer.transform([q["question"] for q in queries])
similarity = cosine_similarity(test_matrix, train_matrix).max(axis=1)
out["nearest_train_cosine"] = {"max": round(float(similarity.max()), 3), "mean": round(float(similarity.mean()), 3),
                               "test_questions_above_0.9": int((similarity > 0.9).sum()),
                               "exact_duplicates": int(sum(q["question"].strip().lower() in {x[text_key].strip().lower() for x in train + val} for q in queries))}
by_id = {q["id"]: q["question"] for q in queries}
out["examples_only_deberta_wrong"] = [(i, gold[i], next(e["predicted"] for e in R["deberta_v3_small_finetuned"]["errors"] if e["id"] == i), by_id[i]) for i in out["errors_only_deberta"]]
out["examples_only_rules_wrong"] = [(i, gold[i], next(e["predicted"] for e in R["rule_based"]["errors"] if e["id"] == i), by_id[i]) for i in out["errors_only_rules"]]
out["train_examples"] = {c: [x[text_key] for x in train if x[label_key] == c][:3] for c in labels}
print(json.dumps(out, indent=1))
