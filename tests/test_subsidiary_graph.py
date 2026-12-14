"""Subsidiary lists written as plain lines, and subsidiaries named by one word of their legal name."""

from types import SimpleNamespace

import networkx as nx

from finvest.nlp.relations import subsidiary_relations
from finvest.retrieval.retrievers import Retriever

TARGET_EXHIBIT = """EX-21.1
Exhibit 21.1
Target Corporation
(A Minnesota Corporation)
List of Significant Subsidiaries
(As of February 3, 2024)
Target Brands, Inc. (MN)
Target Enterprise, Inc. (MN)
Target General Merchandise, Inc. (MN)
Pursuant to Item 601(b)(21)(ii) of Regulation S-K, the names of other subsidiaries are omitted."""


def test_plain_exhibit_21_lines_become_relations():
    relations = subsidiary_relations(TARGET_EXHIBIT, "TGT")
    owned = [r["subject"] for r in relations if r["relation"] == "SUBSIDIARY_OF"]
    assert owned == ["Target Brands, Inc.", "Target Enterprise, Inc.", "Target General Merchandise, Inc."]
    assert all(r["object"] == "TGT" for r in relations if r["relation"] == "SUBSIDIARY_OF")
    assert {r["object"] for r in relations if r["relation"] == "INCORPORATED_IN"} == {"MN"}


def test_table_rows_still_take_precedence():
    text = "Name | Jurisdiction\nMellanox Technologies, Ltd. | Israel\nSome Holding, Inc. (DE)"
    relations = subsidiary_relations(text, "NVDA")
    assert [r["subject"] for r in relations if r["relation"] == "SUBSIDIARY_OF"] == ["Mellanox Technologies, Ltd."]


def test_lines_without_a_legal_suffix_are_ignored():
    text = "Target Corporation\n(A Minnesota Corporation)\nRetail operations (US)\nNotes (see below)"
    assert subsidiary_relations(text, "TGT") == []


def make_retriever():
    graph = nx.MultiDiGraph()
    edges = [("Mellanox Technologies, Ltd.", "NVDA"), ("Mellanox Technologies Japan K.K", "NVDA"),
             ("NVIDIA Singapore Pte. Ltd.", "NVDA"), ("Xilinx, Inc.", "AMD"),
             ("Intel Technologies Ltd.", "INTC"), ("AMD Technologies Ltd.", "AMD")]
    for subject, parent in edges:
        graph.add_edge(subject, parent, relation="SUBSIDIARY_OF", detail="", doc_id=1, evidence=subject)
    retriever = Retriever.__new__(Retriever)
    retriever.kb = SimpleNamespace(graph=graph)
    return retriever


def test_subsidiary_found_by_distinctive_word():
    facts = make_retriever().graph_facts("Which company owns Mellanox?")
    assert {(f["subject"], f["object"]) for f in facts} == {("Mellanox Technologies, Ltd.", "NVDA"),
                                                          ("Mellanox Technologies Japan K.K", "NVDA")}


def test_word_shared_by_several_parents_is_not_used():
    # "technologies" occurs in subsidiaries of NVIDIA, Intel and AMD, so it identifies nothing
    assert make_retriever().subsidiaries_named_by_word("who owns technologies") == []


def test_partial_names_only_for_ownership_questions():
    assert make_retriever().graph_facts("What was Mellanox revenue?") == []


def test_full_subsidiary_name_still_matches():
    facts = make_retriever().graph_facts("Is Xilinx, Inc. a subsidiary?")
    assert [(f["subject"], f["object"]) for f in facts] == [("Xilinx, Inc.", "AMD")]
