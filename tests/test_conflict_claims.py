from finvest.generation.verifier import apply_conflict_check, summarise


def claim(text, label="contradicted"):
    return {"claim": text, "sentence": text, "label": label, "numbers_grounded": None, "citations": []}


def test_conflict_statement_supported_by_contradiction_module():
    conflicts = [{"fact_a": {"ticker": "INTC"}, "fact_b": {"ticker": "INTC"}}]
    verification = summarise([claim("Intel's net loss was $18.76 billion.", "supported"),
                              claim("There is a conflict between the official SEC figure and the analyst note.")])
    result = apply_conflict_check(verification, conflicts)
    assert result["decision"] == "accept"


def test_conflict_statement_rejected_without_detected_conflict():
    result = apply_conflict_check(summarise([claim("Intel's filings conflict with the note.")]), [])
    assert result["claims"][0]["label"] == "contradicted"
