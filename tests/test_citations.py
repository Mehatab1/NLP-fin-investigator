from finvest.generation.verifier import numbers_in, split_claims


def test_comma_separated_citations_are_parsed_and_not_read_as_numbers():
    claims = split_claims("AMD acquired Pensando Systems [3,4]. Revenue was $5.3 billion [1, 2].")
    assert claims[0]["citations"] == [3, 4]
    assert claims[1]["citations"] == [1, 2]
    assert 34.0 not in numbers_in("AMD acquired Pensando Systems [3,4].")
