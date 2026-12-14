"""
Fine-tune DeBERTa-v3-small for query-intent classification and compare it with
two baselines on the held-out validation templates.

    1. rule-based router (hand-written keyword rules)
    2. TF-IDF (word 1-2 grams + character 3-5 grams) + logistic regression
    3. fine-tuned DeBERTa-v3-small (this script)

Training setup: AdamW, learning rate 3e-5, batch size 16, 4 epochs, linear
warm-up/decay, max length 64 tokens, seed 42. Validation = templates never seen
in training (see scripts/make_intent_data.py).

Run:  python -m scripts.train_intent
"""

import json
import random
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from finvest import config
from finvest.retrieval.retrievers import rule_based_intent

SEED = 42
LABELS = config.INTENT_LABELS


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scores(true_labels, predicted):
    return {"accuracy": accuracy_score(true_labels, predicted),
            "macro_f1": f1_score(true_labels, predicted, average="macro"),
            "per_class": classification_report(true_labels, predicted, output_dict=True, zero_division=0)}


def tfidf_baseline():
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    return Pipeline([("features", features), ("logreg", LogisticRegression(max_iter=3000, C=5))])


def fine_tune(train, validation, epochs=4, learning_rate=3e-5, batch_size=16):
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.INTENT_BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.INTENT_BASE_MODEL, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)}).to(device)

    def collate(batch):
        encoded = tokenizer([item["query"] for item in batch], padding=True, truncation=True,
                            max_length=64, return_tensors="pt")
        encoded["labels"] = torch.tensor([LABELS.index(item["intent"]) for item in batch])
        return encoded

    loader = DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    history = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch in loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            loss = model(**batch).loss          # cross-entropy between softmax(logits) and the true intent
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += loss.item()
        predictions = predict(model, tokenizer, [item["query"] for item in validation], device)
        validation_f1 = f1_score([item["intent"] for item in validation], predictions, average="macro")
        history.append({"epoch": epoch + 1, "train_loss": running_loss / len(loader), "validation_macro_f1": validation_f1})
        print(history[-1])
    return model, tokenizer, history


@torch.no_grad()
def predict(model, tokenizer, queries, device):
    model.eval()
    predictions = []
    for start in range(0, len(queries), 64):
        encoded = tokenizer(queries[start:start + 64], padding=True, truncation=True, max_length=64,
                            return_tensors="pt").to(device)
        predictions += [LABELS[i] for i in model(**encoded).logits.argmax(-1).tolist()]
    return predictions


def main():
    data_dir = config.DATA_DIR / "intent"
    train = json.loads((data_dir / "train.json").read_text(encoding="utf-8"))
    validation = json.loads((data_dir / "validation.json").read_text(encoding="utf-8"))
    validation_queries = [item["query"] for item in validation]
    validation_labels = [item["intent"] for item in validation]
    results = {}

    results["rule_based"] = scores(validation_labels, [rule_based_intent(q) for q in validation_queries])

    baseline = tfidf_baseline().fit([item["query"] for item in train], [item["intent"] for item in train])
    results["tfidf_logreg"] = scores(validation_labels, baseline.predict(validation_queries))
    import pickle
    config.MODELS_DIR.mkdir(exist_ok=True)
    with open(config.MODELS_DIR / "intent_tfidf_baseline.pkl", "wb") as handle:
        pickle.dump(baseline, handle)

    started = time.perf_counter()
    model, tokenizer, history = fine_tune(train, validation)
    training_seconds = time.perf_counter() - started
    device = next(model.parameters()).device
    results["deberta_v3_small_finetuned"] = scores(validation_labels, predict(model, tokenizer, validation_queries, device))
    results["deberta_v3_small_finetuned"]["history"] = history
    results["deberta_v3_small_finetuned"]["training_seconds"] = round(training_seconds, 1)
    model.save_pretrained(config.INTENT_MODEL_DIR)
    tokenizer.save_pretrained(config.INTENT_MODEL_DIR)

    output = config.EVAL_DIR / "results" / "intent_classifier.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, result in results.items():
        print(f"{name:30s} accuracy={result['accuracy']:.3f} macro-F1={result['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
