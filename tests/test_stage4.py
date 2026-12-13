"""Stage 4-5 repairs: claim splitting (RC20), citation fallback (RC9), conflict check (RC10), coverage (RC12),
insufficiency check (RC8), magnitude verdicts (RC11), explained abstention (RC15)."""
from finvest.generation import verifier
from finvest.investigation.investigator import Investigator
from finvest.retrieval import query_analysis


def test_split_citation_starting_sentence():
    claims = verifier.split_claims("Revenue was $10 billion in 2023. [1] Net income was $2 billion. [2]")
    assert [c["citations"] for c in claims] == [[1], [2]]
    assert all("[" not in c["claim"] for c in claims)


def test_split_keeps_plain_sentences():
    claims = verifier.split_claims("Revenue rose in 2023 [1]. Net income fell [2].")
    assert [c["citations"] for c in claims] == [[1], [2]]


def test_citation_fallback(monkeypatch):
    def fake_scores(pairs):
        return [{"entailment": 0.95 if "ten" in p else 0.01, "contradiction": 0.0} for p, _ in pairs]
    monkeypatch.setattr(verifier, "nli_scores", fake_scores)
    evidence = [{"text": "Something unrelated about stores."}, {"text": "The company reported ten new stores."}]
    result = verifier.verify_answer("The company opened ten new stores. [1]", evidence)
    claim = result["claims"][0]
    assert claim["label"] == "supported" and claim["citation_corrected"]


def test_no_fallback_when_nothing_supports(monkeypatch):
    monkeypatch.setattr(verifier, "nli_scores", lambda pairs: [{"entailment": 0.01, "contradiction": 0.0} for _ in pairs])
    evidence = [{"text": "The company sells products in many stores."}, {"text": "The company has many employees worldwide."}]
    claim = verifier.verify_answer("The company opened ten new stores. [1]", evidence)["claims"][0]
    assert claim["label"] != "supported" and not claim["citation_corrected"]


def test_conflict_check_applies_to_supported_claims():
    verification = verifier.summarise([{"claim": "The figures conflict between the two filings.", "sentence": "x",
                                        "citations": [1], "label": "supported", "numbers_grounded": True}])
    checked = verifier.apply_conflict_check(verification, [])
    assert checked["claims"][0]["label"] != "supported"


def test_metric_acronyms_are_not_companies():
    assert "EPS" not in query_analysis.find_unknown_companies("What was Apple's EPS in 2023?")


def test_corpus_entity(monkeypatch):
    monkeypatch.setattr(query_analysis.corpus_entity_names, "cache", {"mellanox technologies, ltd"}, raising=False)
    assert query_analysis.is_corpus_entity("Mellanox")
    assert not query_analysis.is_corpus_entity("Samsung")


FACTS = [{"ticker": "NVDA", "metric": "revenue", "fiscal_year": y, "value": v, "doc_type": "financial_facts",
          "period_type": "full_year", "segment": None} for y, v in ((2022, 26.97e9), (2023, 26.97e9), (2024, 60.92e9))]


def test_magnitude_doubled_true():
    assert Investigator.magnitude_verdict("Is it true that NVIDIA's revenue more than doubled from 2023 to 2024?", FACTS) == "positive"


def test_magnitude_tripled_false():
    assert Investigator.magnitude_verdict("Is it true that NVIDIA's revenue tripled from 2023 to 2024?", FACTS) == "negative"


def test_threshold():
    assert Investigator.magnitude_verdict("Did NVIDIA's revenue exceed $50 billion in 2024?", FACTS) == "positive"
    assert Investigator.magnitude_verdict("Did NVIDIA's revenue exceed $70 billion in 2024?", FACTS) == "negative"


def test_no_magnitude_claim():
    assert Investigator.magnitude_verdict("Did NVIDIA's revenue increase from 2023 to 2024?", FACTS) is None


def test_insufficiency_claim_contradicted():
    verification = verifier.summarise([{"claim": "The evidence does not contain NVIDIA's revenue for fiscal 2024.",
                                        "sentence": "x", "citations": [], "label": "abstention"}])
    analysis = {"companies": ["NVDA"], "years": [2024]}
    checked = Investigator.check_insufficiency_claims(verification, FACTS, analysis, ["revenue"])
    assert checked["claims"][0]["label"] == "contradicted"


def test_insufficiency_claim_kept_when_fact_missing():
    verification = verifier.summarise([{"claim": "The evidence does not contain NVIDIA's revenue for fiscal 2021.",
                                        "sentence": "x", "citations": [], "label": "abstention"}])
    checked = Investigator.check_insufficiency_claims(verification, FACTS, {"companies": ["NVDA"], "years": [2021]}, ["revenue"])
    assert checked["claims"][0]["label"] == "abstention"


def test_explained_abstention():
    verification = {"decision": "reject", "claims": [{"sentence": "s", "claim": "c", "label": "unsupported",
                                                      "reason": "not entailed by the evidence"}]}
    text = Investigator.final_answer("x", verification, [{"file_name": "NVDA_10K_2024.htm"}], ["No 2021 figure."])
    assert "Why:" in text and "NVDA_10K_2024.htm" in text and "Missing:" in text
