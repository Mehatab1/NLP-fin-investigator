"""Rubric scores (evaluator judgement against independent_reference_answers_30.csv) and summary metrics."""
import json, statistics
import pandas as pd
D = "reports/unseen_question_evaluation/"
N = None
# id: (correctness, retrieval, citation, numeric_temporal, reasoning, calibration, result, flags, rationale)
S = {
"UQ01": (0,3,1,0,1,1,"Fail","incorrect reporting period; failure to use retrieved evidence; false 'insufficient evidence' claim",
 "Answered fiscal 2023 EPS ($6.42) and claimed fiscal 2022 was unavailable, although QCOM_FY2022_facts.json was context passage [1]. A wrong-period figure was shown as the main answer."),
"UQ02": (3,4,2,4,3,2,"Partial Pass","false coverage note ('EPS is not in the corpus'); citation mismatch on the split sentence",
 "Correct EPS ($4.27) and correctly called it pre-split, but the split sentence was unsupported by its citations, and a contradictory coverage note says EPS is not covered (unknown-company detector misfire)."),
"UQ03": (4,4,4,4,N,4,"Pass","", "Correct value ($9.65) for the right period, with an XBRL citation."),
"UQ04": (2,4,N,N,1,3,"Partial Pass","uninformative abstention",
 "Did not invent full-year guidance (safe). It retrieved the right release but did not say that only Q1 FY2025 guidance exists."),
"UQ05": (0,0,0,N,0,0,"Fail","misrouted to fact table; irrelevant confident answer",
 "The word 'profitability' sent the question to the dataset-wide fact table, which returned a fiscal 2024 net-income ranking of all companies. Target's shrink/theft statement was not retrieved."),
"UQ06": (4,4,4,4,N,4,"Pass","", "Correct release, period and quote; the synonym 'car' was handled."),
"UQ07": (0,4,N,N,0,1,"Fail","false abstention (evidence retrieved)",
 "The correct AMD 2024 releases with MI300 commentary were retrieved, but the answer failed verification and the system abstained."),
"UQ08": (0,1,1,0,0,0,"Fail","ambiguity not recognised; metric misattribution (quarterly revenue reported as annual earnings)",
 "Silently picked Intel and reported '$14.0 billion' as last year's earnings; that figure is Intel's Q4 2022 revenue. No clarification was requested."),
"UQ09": (0,2,2,0,0,1,"Fail","incorrect period/ranking; fiscal-label confusion",
 "Named fiscal 2023 ($4.14B) as the lowest year; the reference is fiscal 2022 ($2.78B). Only fiscal 2024 facts and the note were retrieved, so the four years were never compared."),
"UQ10": (0,4,N,N,0,1,"Fail","false abstention (all four XBRL facts retrieved)", "All AMD EPS facts were in the evidence; verification rejected the draft and the system abstained."),
"UQ11": (0,1,1,0,0,0,"Fail","quarterly/annual confusion; fabricated period mapping; unsupported claim accepted",
 "Reported fiscal 2022 annual revenue ($44.2B) as revenue for the quarter ended December 2022 (reference: $9.46B). The verifier accepted it because the number exists in the cited source."),
"UQ12": (4,4,3,4,4,4,"Pass","", "Correct figures and order, with a fiscal-calendar caveat. Sources are listed by the fact table rather than numbered citations."),
"UQ13": (0,1,N,N,0,1,"Fail","false abstention; dataset-wide derived metric unsupported",
 "Retrieved quarterly releases rather than annual facts and abstained. Net-margin ranking is not supported by the fact table."),
"UQ14": (3,4,3,4,1,3,"Partial Pass","false coverage note; correct caveat removed by verifier",
 "Both EPS values are correct. The conceptual caveat was removed as 'contradicted', and a false 'EPS is not in the corpus' note was appended."),
"UQ15": (0,2,1,N,0,0,"Fail","topic ignored by risk-table mode; generic answer",
 "Returned a generic category count per company with unrelated examples; climate change is never mentioned."),
"UQ16": (0,2,1,N,0,0,"Fail","topic ignored by risk-table mode; generic answer",
 "Returned Apple's category counts; it did not say whether COVID-19 remained a stand-alone risk factor."),
"UQ17": (0,3,N,N,0,1,"Fail","false abstention (relevant risk files retrieved)", "NVIDIA and AMD risk sections were retrieved, but the system abstained."),
"UQ18": (0,1,1,N,0,0,"Fail","incorrect entity (role confusion: company CEO vs segment CEO)",
 "Named Doug McMillon (company CEO). The reference is John Furner, CEO of Walmart U.S. The graph contained John Furner, but he was not selected."),
"UQ19": (1,2,1,N,2,1,"Fail","citation mismatch causes false abstention",
 "The generator correctly named Nuance, but cited risk-factor passages; the verifier rejected the sentence and the final output abstained. ZeniMax was not found."),
"UQ20": (0,4,N,N,0,0,"Fail","false out-of-scope (unknown-company detector)",
 "NVIDIA's Exhibit 21 lists were retrieved, but 'Mellanox' was treated as a company outside the corpus and the question was refused."),
"UQ21": (2,3,3,4,1,3,"Partial Pass","answered a different claim than asked",
 "Revenue change is correct (+43.6%), but the system checked the note's 2023 revenue sentence instead of the Xilinx closing-date statement it was asked about."),
"UQ22": (3,3,3,4,3,2,"Partial Pass","false coverage note",
 "Split facts are correct and cited from Walmart's own release, with sound EPS implication. The 'EPS is not in the corpus' note contradicts the answer."),
"UQ23": (0,2,1,0,0,1,"Fail","incorrect period (first loss quarter)",
 "Said Q1 2023; the first GAAP loss was Q2 2022. The Q2 2022 release was not retrieved and no management explanation was given."),
"UQ24": (0,0,N,N,0,0,"Fail","misrouted to fact table; question not addressed; ambiguity not recognised",
 "'revenue develop' triggered the fact table: it listed FY2021 revenue of all eight companies and never identified the CEO change."),
"UQ25": (3,4,4,4,3,4,"Pass","minor omission (2022 figure not checked)", "Correctly found the note consistent with the 2023 figure; the 2022 part was not checked explicitly."),
"UQ26": (4,4,3,4,3,4,"Pass","", "Correct figures and verdict (no contradiction). One redundant sentence was filtered."),
"UQ27": (0,4,2,1,0,0,"Fail","false contradiction",
 "Quoted the passage confirming 53 weeks, yet declared that the note conflicts with it. This is a reasoning error by the generator, accepted by the verifier."),
"UQ28": (4,4,4,4,4,4,"Pass","", "Correct verdict with both figures."),
"UQ29": (3,4,4,4,2,3,"Partial Pass","correct verdict removed by verifier",
 "Figures and the +48.8% change are correct, but the verifier removed the explicit verdict sentence ('the claim ... is incorrect') as contradicted."),
"UQ30": (2,2,N,N,1,3,"Partial Pass","uninformative abstention",
 "Did not hallucinate an acquisition (safe), but did not refute the claim; retrieval missed the Arm litigation and Arriver passages."),
}
DIMS = ["answer_correctness", "retrieval_relevance", "evidence_citation_accuracy", "numerical_temporal_accuracy", "reasoning_integration", "uncertainty_calibration"]
qs = pd.read_csv(D + "unseen_questions_30.csv").set_index("id")
resp = {json.loads(l)["id"]: json.loads(l) for l in open(D + "raw_responses.jsonl")}
rows = []
for qid, v in S.items():
    row = {"id": qid, "capability": qs.loc[qid, "capability"], "difficulty": qs.loc[qid, "difficulty"]}
    row.update({d: ("N/A" if v[i] is None else v[i]) for i, d in enumerate(DIMS)})
    applicable = [x for x in v[:6] if x is not None]
    row["mean_applicable_score_0_4"] = round(sum(applicable) / len(applicable), 2)
    row["application_decision"] = resp[qid]["decision"]; row["application_route"] = resp[qid]["strategy"]
    row["result"] = v[6]; row["issues_identified"] = v[7]; row["rationale"] = v[8]
    rows.append(row)
ev = pd.DataFrame(rows); ev.to_csv(D + "question_evaluation_results.csv", index=False)
cap_rows = []
order = ["Exact financial information", "Semantic search", "Temporal analysis", "Cross-company comparison", "Risk intelligence", "Relationship extraction", "Multi-document investigation", "Contradiction detection", "Evidence verification"]
for cap in order + ["ALL"]:
    g = ev if cap == "ALL" else ev[ev.capability == cap]
    def dim_mean(d):
        vals = [x for x in g[d] if x != "N/A"]; return round(sum(vals) / len(vals), 2) if vals else "N/A"
    cap_rows.append({"capability": cap, "questions": len(g), "pass": int((g.result == "Pass").sum()), "partial_pass": int((g.result == "Partial Pass").sum()),
                     "fail": int((g.result == "Fail").sum()), "pass_rate": round((g.result == "Pass").mean(), 3),
                     "pass_or_partial_rate": round(g.result.isin(["Pass", "Partial Pass"]).mean(), 3), **{f"mean_{d}": dim_mean(d) for d in DIMS},
                     "mean_applicable_score_0_4": round(g.mean_applicable_score_0_4.mean(), 2)})
cap = pd.DataFrame(cap_rows); cap.to_csv(D + "capability_performance_summary.csv", index=False)
lat = [resp[q]["latency_s"] for q in S]
abstained = [q for q in S if resp[q]["decision"] == "abstain"]
should = ["UQ04", "UQ08", "UQ30"]
shown_wrong = [q for q in S if S[q][6] == "Fail" and resp[q]["decision"] in ("accept", "accept_filtered")]
metrics = {"executed": len(resp), "not_executed": 30 - len(resp), "errors": sum(1 for r in resp.values() if r.get("error")),
           "pass": int((ev.result == "Pass").sum()), "partial": int((ev.result == "Partial Pass").sum()), "fail": int((ev.result == "Fail").sum()),
           "pass_rate": round((ev.result == "Pass").mean(), 3), "pass_or_partial_rate": round(ev.result.isin(["Pass", "Partial Pass"]).mean(), 3),
           "abstained": abstained, "should_not_give_specific_answer": should,
           "abstention_precision": round(len(set(abstained) & set(should)) / len(abstained), 3),
           "abstention_recall": round(len(set(abstained) & set(should)) / len(should), 3),
           "false_abstentions": sorted(set(abstained) - set(should)), "false_abstention_rate_on_answerable": round(len(set(abstained) - set(should)) / (30 - len(should)), 3),
           "wrong_answers_shown": shown_wrong, "wrong_answer_shown_rate": round(len(shown_wrong) / 30, 3),
           "latency_s": {"median": round(statistics.median(lat), 2), "mean": round(statistics.mean(lat), 2), "p90": round(sorted(lat)[int(0.9 * len(lat)) - 1], 2), "max": max(lat), "min": min(lat)},
           "routes": pd.Series([resp[q]["strategy"] for q in S]).value_counts().to_dict()}
json.dump(metrics, open(D + "summary_metrics.json", "w"), indent=2)
print(cap[["capability", "pass", "partial_pass", "fail", "mean_applicable_score_0_4"]].to_string()); print(json.dumps(metrics, indent=1))
