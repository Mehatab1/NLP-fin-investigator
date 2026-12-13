"""
Automatic document classification (requirement A).

Classes: earnings_release, subsidiary_list, financial_facts, analyst_note, risk_factors.

Model: TF-IDF features (word 1-2 grams) + logistic regression.
TF-IDF weighs a word by how often it appears in a document (TF) times how
rare it is across documents (IDF), so distinctive words such as "subsidiary",
"jurisdiction" or "quarter" dominate. Logistic regression then learns one
weight per feature and class. This is fast, needs few examples and every
decision can be explained by its top-weighted words, which is enough for
document types that differ strongly in vocabulary and layout.
"""

import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from finvest import config

CLASSIFIER_PATH = config.MODELS_DIR / "document_classifier.pkl"
CHARACTERS_USED = 4000  # the beginning of a document is enough to see its type


def build_classifier():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000, sublinear_tf=True)),
        ("logreg", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def train(texts, labels):
    classifier = build_classifier()
    classifier.fit([text[:CHARACTERS_USED] for text in texts], labels)
    return classifier


def save(classifier, path=CLASSIFIER_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(classifier, handle)


def load(path=CLASSIFIER_PATH):
    if not path.exists():
        return None
    with open(path, "rb") as handle:
        return pickle.load(handle)


def predict(classifier, text):
    if classifier is None:
        return None
    return classifier.predict([text[:CHARACTERS_USED]])[0]
