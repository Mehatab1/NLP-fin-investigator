"""
Independent evaluation of risk classification.

Gold labels: the companies' OWN section headers in Item 1A, where a header maps to exactly
one category (e.g. "CYBERSECURITY, DATA PRIVACY, AND PLATFORM ABUSE RISKS" -> cybersecurity).
Generic or mixed headers ("General Risks", "Economic and Strategic Risks") are excluded.
The labels were written by the companies, not by us, so they are independent of the system.
Caveat: a header describes a group, so an individual risk factor inside it may legitimately
fit another category as well (label noise is expected).

Systems: zero-shot NLI classifier, keyword baseline, majority-class baseline.

Run:  python -m evaluation.risk_eval
"""

import json
from collections import Counter

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from finvest import config
from finvest.nlp.risk import CATEGORIES
from finvest.storage.database import Database


def main():
    risks = Database().risks()
    labelled = [r for r in risks if r["header_category"]]
    gold = [r["header_category"] for r in labelled]
    majority = Counter(gold).most_common(1)[0][0]
    systems = {"zero_shot_nli": [r["category"] for r in labelled],
               "keyword_baseline": [r["keyword_category"] for r in labelled],
               "majority_baseline": [majority] * len(labelled)}
    results = {"risk_factors_total": len(risks), "labelled_by_company_headers": len(labelled),
               "label_distribution": dict(Counter(gold)),
               "predicted_distribution_all": dict(Counter(r["category"] for r in risks))}
    labels = list(CATEGORIES)
    for name, predicted in systems.items():
        results[name] = {
            "accuracy": round(accuracy_score(gold, predicted), 3),
            "macro_f1": round(f1_score(gold, predicted, average="macro", labels=sorted(set(gold))), 3),
            "per_class": classification_report(gold, predicted, labels=sorted(set(gold)), output_dict=True, zero_division=0),
        }
        print(f"{name:20s} accuracy={results[name]['accuracy']} macro-F1={results[name]['macro_f1']}")
    results["confusion_zero_shot"] = {"labels": labels,
                                      "matrix": confusion_matrix(gold, systems["zero_shot_nli"], labels=labels).tolist()}
    output = config.EVAL_DIR / "results" / "risk_classification.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
