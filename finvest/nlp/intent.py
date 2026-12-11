"""
Query-intent classification: the fine-tuned transformer component (requirement C).

The predicted intent drives the adaptive retrieval router (requirement B).

Model: microsoft/deberta-v3-small (6 layers, hidden size 768, ~44M backbone
parameters + a large embedding table). Why this architecture?
  - Intent depends on how words relate inside the whole question ("compare A
    and B" vs "A's revenue"), which self-attention models directly: every token
    attends to every other token.
  - DeBERTa's disentangled attention represents content and relative position
    separately, which helps with short, word-order-sensitive inputs, and the
    small version trains in about a minute on one GPU.
  - A [CLS]-style pooled representation + one linear layer + softmax gives
    probabilities for the 5 intents; we fine-tune ALL weights with
    cross-entropy loss (full fine-tuning is affordable at this size, so
    parameter-efficient methods such as LoRA are not needed).

Baseline: TF-IDF word/character n-grams + logistic regression (see
scripts/train_intent.py), plus the hand-written rule router in retrievers.py.
"""

from functools import lru_cache

import torch

from finvest import config


class IntentClassifier:
    def __init__(self, model_dir=config.INTENT_MODEL_DIR):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.no_grad()
    def predict_proba(self, query):
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=64).to(self.device)
        probabilities = torch.softmax(self.model(**inputs).logits, dim=-1)[0].cpu().tolist()
        return dict(zip(self.labels, probabilities))

    def predict(self, query):
        probabilities = self.predict_proba(query)
        return max(probabilities, key=probabilities.get)


@lru_cache(maxsize=1)
def load_intent_classifier():
    """Return the fine-tuned classifier, or None if it has not been trained yet."""
    if not (config.INTENT_MODEL_DIR / "config.json").exists():
        return None
    return IntentClassifier()
