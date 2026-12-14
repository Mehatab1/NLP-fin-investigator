"""
Independent evaluation of the claim verifier (requirement F).

The verifier is evaluated on its own labelled claim set, separate from the
end-to-end answers, so its quality is measured without depending on the LLM.

Claim set (built automatically from the SEC XBRL facts, so labels are exact):
  supported      paraphrase of a fact with the value rounded ("$391.0 billion")
  wrong_number   same sentence, value changed by 8-35 %          -> unsupported
  wrong_period   same value, fiscal year shifted by one          -> unsupported
  wrong_entity   same value, attributed to another company       -> unsupported
Each claim is checked against two passages: the true source passage and one
distractor passage of the same company (as after retrieval).

Systems compared
  ours           NLI entailment AND numeric grounding (finvest/generation/verifier.py)
  nli_only       NLI entailment >= threshold
  numbers_only   numeric grounding only
  lexical        token overlap (Jaccard) >= 0.5
  facts_only     structured fact matching only
  llm_self_check the generator LLM (Qwen2.5-7B) asked "is the claim supported? yes/no"
  ours_and_llm   ours AND the LLM judge must both accept
                 (the approach the examination says is not sufficient on its own)

Run:  python -m evaluation.verifier_eval
"""

import json
import random
import re
import time

import pandas as pd
import torch

from finvest import config
from finvest.generation import verifier
from finvest.generation.generator import load_generator
from finvest.investigation.facts import extract_facts
from finvest.storage.database import Database

METRIC_TEXT = {"revenue": "total revenue", "net_income": "net income", "operating_income": "operating income",
               "diluted_eps": "diluted earnings per share", "research_and_development": "research and development expense"}
SHORT = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel",
         "QCOM": "Qualcomm", "WMT": "Walmart", "TGT": "Target"}


def money(value, unit):
    if unit == "USD/share":
        return f"${value:.2f} per share"
    return f"${value / 1e9:.1f} billion"


def claim_text(ticker, metric, year, value, unit):
    return f"In fiscal {year}, {SHORT[ticker]}'s {METRIC_TEXT[metric]} amounted to {money(value, unit)}."


def build_claims(seed=11, per_type=40):
    generator = random.Random(seed)
    database = Database()
    chunks = [c for c in database.all_chunks() if c["doc_type"] == "financial_facts"]
    facts = []
    for chunk in chunks:
        for fact in extract_facts(chunk):
            if fact["fiscal_year"] and abs(fact["value"]) > 0:
                facts.append((fact, chunk))
    by_ticker = {}
    for fact, chunk in facts:
        by_ticker.setdefault(fact["ticker"], []).append(chunk)

    claims = []
    sample = generator.sample(facts, per_type)
    for fact, chunk in sample:
        distractor = generator.choice([c for c in by_ticker[fact["ticker"]] if c["chunk_id"] != chunk["chunk_id"]])
        evidence = [chunk["text"], distractor["text"]]
        t, m, y, v, u = fact["ticker"], fact["metric"], fact["fiscal_year"], fact["value"], fact["unit"]
        claims.append({"type": "supported", "label": "supported", "claim": claim_text(t, m, y, v, u), "evidence": evidence})
        factor = generator.choice([generator.uniform(1.08, 1.35), generator.uniform(0.65, 0.92)])
        claims.append({"type": "wrong_number", "label": "unsupported", "claim": claim_text(t, m, y, v * factor, u), "evidence": evidence})
        claims.append({"type": "wrong_period", "label": "unsupported", "claim": claim_text(t, m, y + generator.choice([-1, 1]), v, u), "evidence": evidence})
        other = generator.choice([x for x in SHORT if x != t])
        claims.append({"type": "wrong_entity", "label": "unsupported", "claim": claim_text(other, m, y, v, u), "evidence": evidence})
    return claims


def lexical_support(claim, evidence):
    tokens = lambda text: set(re.findall(r"[a-z0-9.]+", text.lower()))
    claim_tokens = tokens(claim)
    best = max(len(claim_tokens & tokens(e)) / len(claim_tokens | tokens(e)) for e in evidence)
    overlap = max(len(claim_tokens & tokens(e)) / len(claim_tokens) for e in evidence)
    return overlap >= 0.8 or best >= 0.5


@torch.no_grad()
def llm_self_check(claim, evidence, model_name=config.GENERATOR_MODEL):
    tokenizer, model = load_generator(model_name)
    prompt = ("Evidence:\n" + "\n".join(evidence) + f"\n\nClaim: {claim}\n\n"
              "Is the claim fully supported by the evidence? Answer only 'yes' or 'no'.")
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=3, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).lower()
    return answer.strip().startswith("yes")


def scores(frame, column):
    """Treat 'unsupported' as the positive class: the verifier's job is to catch bad claims."""
    truth = frame["label"] == "unsupported"
    flagged = ~frame[column]
    tp = int((truth & flagged).sum()); fp = int((~truth & flagged).sum()); fn = int((truth & ~flagged).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = float(((frame[column]) == (frame["label"] == "supported")).mean())
    per_type = {t: round(float((g[column] == (g["label"] == "supported")).mean()), 3) for t, g in frame.groupby("type")}
    return {"accuracy": round(accuracy, 3), "precision_unsupported": round(precision, 3),
            "recall_unsupported": round(recall, 3), "f1_unsupported": round(f1, 3), "accuracy_by_type": per_type}


def main():
    claims = build_claims()
    rows = []
    for item in claims:
        started = time.perf_counter()
        result = verifier.verify_claim(item["claim"], item["evidence"])
        ours_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        self_check = llm_self_check(item["claim"], item["evidence"])
        llm_ms = (time.perf_counter() - started) * 1000
        rows.append({**{k: item[k] for k in ("type", "label", "claim")},
                     "ours": result["label"] == "supported",
                     "nli_only": result["entailment"] >= config.SUPPORT_THRESHOLD,
                     "numbers_only": bool(result["numbers_grounded"]),
                     "facts_only": result["fact_check"] == "match",
                     "ours_and_llm": (result["label"] == "supported") and self_check,
                     "lexical": lexical_support(item["claim"], item["evidence"]),
                     "llm_self_check": self_check,
                     "entailment": result["entailment"], "ours_ms": ours_ms, "llm_ms": llm_ms})
    frame = pd.DataFrame(rows)
    output = config.EVAL_DIR / "results"
    frame.to_csv(output / "verifier_claims.csv", index=False)
    summary = {name: scores(frame, name) for name in ["ours", "nli_only", "numbers_only", "facts_only", "lexical", "llm_self_check", "ours_and_llm"]}
    summary["claims"] = len(frame)
    summary["mean_ms_per_claim"] = {"ours": round(frame["ours_ms"].mean(), 1), "llm_self_check": round(frame["llm_ms"].mean(), 1)}
    (output / "verifier_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
