from finvest.generation.verifier import summarise
from finvest.investigation.investigator import Investigator


def test_mostly_verified_answer_is_shown_without_the_contradicted_sentence():
    claims = [{"claim": "a", "sentence": "Intel lost $18.76 billion [1].", "label": "supported"},
              {"claim": "b", "sentence": "Official figures take precedence.", "label": "supported"},
              {"claim": "c", "sentence": "Wrong statement.", "label": "contradicted"}]
    verification = summarise(claims)
    assert verification["decision"] == "accept_filtered"
    answer = Investigator.final_answer("x", verification)
    assert "Intel lost" in answer and "Wrong statement" not in answer
