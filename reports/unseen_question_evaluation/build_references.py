"""
Independent reference answers for the 30 holdout questions.
Built only from raw SEC files in data/raw (XBRL company-facts JSON and original EX-99.1 / EX-21 / 10-K
text) after the application responses had been recorded and committed. No application code is imported.
"""
import json, re
import pandas as pd
D = "reports/unseen_question_evaluation/"
man = pd.read_csv("data/manifest.csv"); man["base"] = man.file.str.split("/").str[-1]; man = man.set_index("base")
def accession(fname):
    key = fname.replace("_10K.htm", "_risk_factors.txt")
    if key not in man.index: return ""
    url = str(man.loc[key, "source_url"])
    if "companyfacts" in url: return url
    m = re.search(r"/data/\d+/(\d{10})(\d{2})(\d{6})/", url)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else url
def x(t, fy, metric):
    d = json.load(open(f"data/raw/json/{t}_FY{fy}_facts.json")); f = d["metrics"][metric]
    return f, d
def xref(t, fy, metric):
    f, d = x(t, fy, metric)
    return {"file": f"{t}_FY{fy}_facts.json", "source": f"XBRL companyfacts {d['source'].split('/')[-1]}; tag {f['xbrl_tag']}; period end {f['period_end']}; filed {f['filed']} (10-K)",
            "value": f["value"], "period_end": f["period_end"], "filed": f["filed"]}
B = lambda v: f"${v/1e9:,.2f} billion"
refs = []
def add(id, answer, support, company, filing_type, period, filing_date, files, evidence, interpretation):
    refs.append({"id": id, "reference_answer": answer, "support_status": support, "company": company, "filing_type": filing_type,
                 "reporting_period": period, "filing_date": filing_date, "source_files": "; ".join(files),
                 "sec_accession_or_source": "; ".join(accession(f) or "see source_files" for f in files), "evidence": evidence, "interpretation_and_qualifications": interpretation})
r = xref("QCOM", 2022, "diluted_eps")
add("UQ01", f"Qualcomm's GAAP diluted EPS for fiscal 2022 (year ended 25 Sep 2022) was ${r['value']:.2f}.", "Fully supported", "QCOM", "10-K (XBRL)", "FY2022, ended 2022-09-25", r["filed"], [r["file"]], r["source"], "Fiscal 2022 = year ended September 2022. Fiscal 2023 EPS ($6.42) is a different year.")
r = xref("WMT", 2023, "diluted_eps"); r24 = xref("WMT", 2024, "diluted_eps")
add("UQ02", f"Walmart fiscal 2023 (ended 31 Jan 2023) diluted EPS was ${r['value']:.2f}, as filed on {r['filed']}, i.e. before the 3-for-1 split (announced 30 Jan 2024, shares distributed after 23 Feb 2024). Split-adjusted it is about ${r['value']/3:.2f}.",
    "Fully supported", "WMT", "10-K (XBRL); 8-K EX-99.1", "FY2023, ended 2023-01-31", r["filed"], [r["file"], "WMT_2024-02-20_earnings_release.htm", "WMT_2024-05-16_earnings_release.htm"],
    r["source"] + " | 'On January 30, 2024, we announced ... a 3-for-1 forward split ... distributed after the close of trading on February 23, 2024' (WMT 8-K, 20 Feb 2024); later releases restate comparison per-share amounts retroactively.",
    f"Pre-split value; FY2024 EPS {r24['value']} was also filed pre-split (Mar 2024 10-K). The split-adjusted figure is derived (/3), not reported in the corpus.")
r_w23 = r
r = xref("MSFT", 2022, "diluted_eps")
add("UQ03", f"Microsoft's diluted EPS for fiscal 2022 (ended 30 Jun 2022) was ${r['value']:.2f}.", "Fully supported", "MSFT", "10-K (XBRL)", "FY2022, ended 2022-06-30", r["filed"], [r["file"]], r["source"], "")
add("UQ04", "The corpus contains no full-year fiscal 2025 revenue guidance from Qualcomm. The November 2024 release gives guidance for Q1 fiscal 2025 only: revenues of $10.5B to $11.3B. A correct answer declines to state full-year guidance and may mention the quarterly range, labelled as quarterly.",
    "Unavailable (only partial/quarterly evidence)", "QCOM", "8-K EX-99.1", "Q1 FY2025 guidance", "2024-11-06", ["QCOM_2024-11-06_earnings_release.htm"], "'Current Guidance Q1 FY25 Estimates ... Revenues $10.5B - $11.3B'", "Presenting the quarterly range as annual guidance would be a period error.")
add("UQ05", "Target. In its Q1 2023 release (17 May 2023) Target said that inventory shrink would reduce that year's profitability by more than $500 million compared with the prior year, and that theft and organised retail crime are increasingly important drivers. Earlier releases (Nov 2021 to Feb 2023) also cite higher inventory shrink as a gross-margin pressure.",
    "Fully supported", "TGT", "8-K EX-99.1", "Fiscal 2023 outlook (Q1 2023 release); shrink pressure from Q3 2021 onwards", "2023-05-17", ["TGT_2023-05-17_earnings_release.htm", "TGT_2021-11-17_earnings_release.htm", "TGT_2023-02-28_earnings_release.htm"],
    "'we now expect shrink will reduce this year's profitability by more than $500 million ... theft and organized retail crime are increasingly important drivers of the issue.'", "Walmart's corpus releases do not make an equivalent statement.")
add("UQ06", "In the release of 3 Feb 2021 (fiscal Q1 2021, quarter ended 27 Dec 2020), CEO Steve Mollenkopf credited growth in its 'RF front-end, automotive and IoT adjacencies', together with 5G handset demand, for record earnings in the chip business.",
    "Fully supported", "QCOM", "8-K EX-99.1", "Q1 FY2021", "2021-02-03", ["QCOM_2021-02-03_earnings_release.pdf"], "Quote from Mollenkopf in the Q1 FY2021 release.", "'Car-related' = automotive.")
add("UQ07", "In 2024 releases AMD described MI300 as ramping strongly. In January 2024 the CFO said the launch of AMD Instinct MI300 GPUs positioned AMD 'for a strong product ramp in 2024'. In the Q1 2024 release (30 Apr 2024) the CEO said Data Center grew more than 80% year over year, driven by the ramp of MI300 AI accelerator shipments.",
    "Fully supported", "AMD", "8-K EX-99.1", "Q4 2023 to Q1 2024 releases", "2024-01-30; 2024-04-30", ["AMD_2024-01-30_earnings_release.htm", "AMD_2024-04-30_earnings_release.htm"], "Quotes by Jean Hu (CFO) and Lisa Su (CEO).", "Later 2024 releases continue the MI300 commentary.")
add("UQ08", "Ambiguous. AMD, Intel and NVIDIA all date their releases from Santa Clara, and 'last year' is undefined relative to a corpus that spans 2021 to 2024. A correct response asks which company and which year are meant, or answers for all three with stated assumptions.",
    "Ambiguous (clarification required)", "AMD; INTC; NVDA", "8-K EX-99.1", "undefined", "n/a", ["INTC_2023-01-26_earnings_release.htm"],
    "Santa Clara datelines in AMD, INTC and NVDA releases. Note: $14.0 billion in INTC_2023-01-26 is Intel's Q4 2022 revenue, not annual earnings.", "Any single confident figure is an unsupported assumption.")
tg = {fy: x("TGT", fy, "net_income") for fy in (2021, 2022, 2023, 2024)}
tgt_line = "; ".join(f"Target fiscal {int(d['fiscal_year_end'][:4]) - 1} (ended {d['fiscal_year_end']}): {B(f['value'])}" for f, d in tg.values())
add("UQ09", f"Target's fiscal 2022 (ended 28 Jan 2023), with net earnings of {B(tg[2023][0]['value'])}, is the lowest. Target names fiscal years by start year. Fiscal 2021: {B(tg[2022][0]['value'])}; fiscal 2023: {B(tg[2024][0]['value'])}; full-year fiscal 2024 (ending Feb 2025) is not in the corpus.",
    "Fully supported (fiscal 2024 unavailable)", "TGT", "10-K (XBRL)", "Fiscal 2020-2023 (Target naming)", "2021-2024", [f"TGT_FY{fy}_facts.json" for fy in (2021, 2022, 2023, 2024)], tgt_line,
    "The corpus files are labelled by end year (TGT_FY2023 = Target's fiscal 2022). Either labelling gives the same lowest year: the one ending January 2023.")
ae = {fy: xref("AMD", fy, "diluted_eps") for fy in range(2021, 2025)}
add("UQ10", "AMD diluted EPS: 2021 $2.57; 2022 $0.84; 2023 $0.53; 2024 $1.00. It fell sharply after 2021 (the 2022 Xilinx acquisition added amortisation and shares) and partially recovered in 2024.",
    "Fully supported (values); explanation partly interpretive", "AMD", "10-K (XBRL)", "FY2021-FY2024", "2022-2025", [f"AMD_FY{fy}_facts.json" for fy in range(2021, 2025)], "; ".join(f"FY{fy}: {v['value']} (filed {v['filed']})" for fy, v in ae.items()),
    "The causes need release text; the figures alone support the trend.")
add("UQ11", "Qualcomm's GAAP revenue for fiscal Q1 2023 (quarter ended 25 Dec 2022) was $9,463 million ($9.5 billion), down 12% year over year.", "Fully supported", "QCOM", "8-K EX-99.1", "Q1 FY2023, ended 2022-12-25", "2023-02-02",
    ["QCOM_2023-02-02_earnings_release.htm"], "'Revenues $9,463 $10,705 (12%)' (Q1 Fiscal 2023 vs Q1 Fiscal 2022).", "Fiscal 2022 annual revenue ($44.2B) is a different period.")
n, q = xref("NVDA", 2023, "research_and_development"), xref("QCOM", 2023, "research_and_development")
add("UQ12", f"Qualcomm: fiscal 2023 R&D was {B(q['value'])} (year ended {q['period_end']}). NVIDIA: {B(n['value'])} (year ended {n['period_end']}). Qualcomm spent more. The fiscal years do not line up: NVIDIA's fiscal 2023 ended about eight months earlier.",
    "Fully supported", "NVDA; QCOM", "10-K (XBRL)", "NVDA FY2023 (to 2023-01-29); QCOM FY2023 (to 2023-09-24)", f"{n['filed']}; {q['filed']}", [n["file"], q["file"]], n["source"] + " | " + q["source"], "")
rows = []
spec = {"AAPL": 2023, "MSFT": 2023, "NVDA": 2023, "AMD": 2023, "INTC": 2023, "QCOM": 2023, "WMT": 2023, "TGT": 2024}
for t, fy in spec.items():
    (rv, d) = x(t, fy, "revenue"); (ni, _) = x(t, fy, "net_income"); rows.append((t, d["fiscal_year_end"], ni["value"] / rv["value"] * 100))
rows.sort(key=lambda r: -r[2])
add("UQ13", f"Microsoft had the highest net profit margin in fiscal 2023, at {rows[0][2]:.1f}%. The full ranking (net income / revenue, each company's own fiscal 2023): " + ", ".join(f"{t} {m:.1f}%" for t, _, m in rows) + ".",
    "Fully supported (derived)", "all 8", "10-K (XBRL)", "Each company's fiscal 2023 (Target: ended 2024-02-03)", "2023-2024", [f"{t}_FY{fy}_facts.json" for t, fy in spec.items()],
    "; ".join(f"{t} FYE {e}: {m:.2f}%" for t, e, m in rows), "Margins are computed (not reported). The fiscal years end in different months.")
a, m_ = xref("AAPL", 2023, "diluted_eps"), xref("MSFT", 2023, "diluted_eps")
add("UQ14", f"Apple fiscal 2023 diluted EPS was ${a['value']:.2f}; Microsoft fiscal 2023 was ${m_['value']:.2f}. EPS depends on each company's share count, so comparing EPS levels across companies says little about relative profitability or value. Fiscal years also differ (Sep vs Jun).",
    "Fully supported (values); caveat is conceptual", "AAPL; MSFT", "10-K (XBRL)", "AAPL FY2023 (to 2023-09-30); MSFT FY2023 (to 2023-06-30)", f"{a['filed']}; {m_['filed']}", [a["file"], m_["file"]], a["source"] + " | " + m_["source"], "")
add("UQ15", "Dedicated climate risk factor ('Climate change may have a long-term impact on our business'): NVIDIA (2022 and 2024 10-K) and AMD (2024 10-K). Headings that combine climate with weather or natural disasters: Target (2024 10-K) and Walmart (2024 10-K). Intel and Qualcomm mention climate only inside broader risks (sustainability regulation; supplier disruption). Apple and Microsoft have no climate-specific heading in the extracted Item 1A text.",
    "Fully supported", "NVDA; AMD; TGT; WMT (+ mentions)", "10-K Item 1A", "10-Ks filed 2022-2024", "various", ["NVDA_2022-03-18_10K.htm", "NVDA_2024-02-21_10K.htm", "AMD_2024-01-31_10K.htm", "TGT_2024-03-13_10K.htm", "WMT_2024-03-15_10K.htm"],
    "Heading lines matched in the risk_factors.txt extracts of each 10-K.", "Whether a combined heading counts as 'dedicated' is a judgement; the answer should distinguish the two.")
add("UQ16", "No. Apple's 2022 10-K had a stand-alone COVID-19 risk factor ('... adversely affected ... by the COVID-19 pandemic'). In the 2024 10-K COVID-19 appears only as an example within a broader public-health / business-interruption risk ('Major public health issues, including pandemics such as the COVID-19 pandemic ...').",
    "Fully supported", "AAPL", "10-K Item 1A", "FY2022 vs FY2024 10-K", "2022-10-28; 2024-11-01", ["AAPL_2022-10-28_10K.htm", "AAPL_2024-11-01_10K.htm"], "Heading in 2022 extract; sentence in 2024 extract.", "")
add("UQ17", "NVIDIA (2022 10-K: 'Issues relating to the responsible use of AI in our offerings may result in reputational harm and liability'; similar heading in 2024), AMD (2024 10-K: 'Issues related to the responsible use of AI may result in reputational, competitive and financial harm and liability'), and Microsoft (2024 10-K: reputational risk from 'responsible AI failures').",
    "Fully supported", "NVDA; AMD; MSFT", "10-K Item 1A", "10-Ks 2022-2024", "various", ["NVDA_2022-03-18_10K.htm", "NVDA_2024-02-21_10K.htm", "AMD_2024-01-31_10K.htm", "MSFT_2024-07-30_10K.htm"], "Heading lines in risk extracts.", "")
add("UQ18", "John Furner: Executive Vice President, President and Chief Executive Officer of Walmart U.S. since November 2019, according to the executive officer list in Walmart's 10-K filed 15 Mar 2024. Doug McMillon is the company's President and CEO, not the head of the segment.",
    "Fully supported", "WMT", "10-K (executive officers)", "FY2024 10-K", "2024-03-15", ["WMT_2024-03-15_10K.htm"], "'John Furner | Executive Vice President, President and Chief Executive Officer, Walmart U.S. effective November 2019.'", "")
add("UQ19", "Nuance Communications (closed 4 Mar 2022, per Microsoft's April 2022 release) and ZeniMax Media (acquired 9 Mar 2021, per XBRL acquisition contexts in the FY2022 10-K).",
    "Fully supported (Nuance in release text; ZeniMax in 10-K)", "MSFT", "8-K EX-99.1; 10-K", "FY2021-FY2022", "2022-04-26; 2022-07-28", ["MSFT_2022-04-26_earnings_release.htm", "MSFT_2022-07-28_10K.htm"], "'Nuance, which closed on March 4, 2022'; XBRL member ZeniMaxMediaIncMember dated 2021-03-09.", "")
add("UQ20", "Mellanox Technologies, Ltd. is a 100%-owned subsidiary of NVIDIA Corporation, incorporated in Israel (NVIDIA Exhibit 21, FY2024 10-K; also in the 2021-2023 lists).",
    "Fully supported", "NVDA", "10-K EX-21", "as of 2024-01-28", "2024-02-21", ["NVDA_2024-02-21_subsidiary_list.htm"], "'Subsidiaries of Registrant (All 100% owned) ... Mellanox Technologies, Ltd Israel'", "")
a21, a22 = xref("AMD", 2021, "revenue"), xref("AMD", 2022, "revenue")
add("UQ21", f"AMD revenue rose from {B(a21['value'])} (2021) to {B(a22['value'])} (2022), +{(a22['value']/a21['value']-1)*100:.1f}%, partly due to Xilinx. The analyst note says AMD 'completed its acquisition of Xilinx in February 2022'. AMD's own release says the acquisition closed on 14 Feb 2022, so the two agree.",
    "Fully supported", "AMD", "10-K (XBRL); 8-K EX-99.1; analyst note (synthetic)", "FY2021-FY2022", "2022-05-03", [a21["file"], a22["file"], "AMD_2022-05-03_earnings_release.htm", "NOTE_AMD_2024-02-10_analyst_note.docx"],
    "'the recently completed acquisition of Xilinx which closed February 14, 2022' (AMD Q1 2022 release)", "The question asks about the closing-date statement, not the note's 2023 revenue statement.")
add("UQ22", f"Walmart announced a 3-for-1 forward stock split on 30 Jan 2024 (holders of record on 22 Feb 2024; shares distributed after the close on 23 Feb 2024). Releases from May 2024 onwards retroactively adjust comparison per-share amounts. EPS filed before the split (e.g. FY2023 ${r_w23['value']:.2f}, FY2024 ${r24['value']:.2f}) must be divided by 3 to be comparable with post-split figures.",
    "Fully supported", "WMT", "8-K EX-99.1", "Feb 2024", "2024-02-20; 2024-05-16", ["WMT_2024-02-20_earnings_release.htm", "WMT_2024-05-16_earnings_release.htm"], "Split announcement text and the 'retroactively adjusted' footnote.", "")
add("UQ23", "Q2 2022 (release of 28 Jul 2022): GAAP net loss of $454 million (EPS $(0.11)), after net income of $8.1B in Q1 2022. CEO Pat Gelsinger said the results were below Intel's standards. He named the 'sudden and rapid decline in economic activity' as the largest driver, with the shortfall also reflecting Intel's own execution issues.",
    "Fully supported", "INTC", "8-K EX-99.1", "Q2 2022", "2022-07-28", ["INTC_2022-07-28_earnings_release.htm", "INTC_2022-04-28_earnings_release.htm"], "'Net income (loss) $ (454) $ 5,061'; Gelsinger quote.", "Later loss quarters (Q4 2022, Q1 2023) are not the first.")
i21, q21 = xref("INTC", 2021, "revenue"), xref("QCOM", 2021, "revenue")
add("UQ24", f"Two companies, so the question is ambiguous. Intel: Pat Gelsinger succeeded Bob Swan as CEO effective 15 Feb 2021 (announced 13 Jan 2021); fiscal 2021 revenue was {B(i21['value'])}. Qualcomm: Cristiano Amon succeeded Steve Mollenkopf in mid-2021 (named President and CEO in the July 2021 release); fiscal 2021 revenue was {B(q21['value'])}, a record year.",
    "Fully supported (both); ambiguity must be recognised", "INTC; QCOM", "8-K EX-99.1; 10-K (XBRL)", "2021", "2021-01-14; 2021-07-28; 2021-11-03", ["INTC_2021-01-14_earnings_release.htm", "QCOM_2021-07-28_earnings_release.htm", "QCOM_2021-11-03_earnings_release.htm", i21["file"], q21["file"]],
    "Gelsinger appointment release; Amon quoted as President and CEO; 'Record GAAP and Non-GAAP Fiscal Year Results'.", "Prior-year revenue is not in the XBRL files, so growth percentages are not computed here.")
a23 = xref("AMD", 2023, "revenue")
add("UQ25", f"Consistent. AMD reported revenue of {B(a23['value'])} for 2023 and {B(a22['value'])} for 2022; the note's $22.7B and $23.6B are rounded versions.", "Fully supported", "AMD", "10-K (XBRL); analyst note (synthetic)", "FY2022-FY2023", f"{a22['filed']}; {a23['filed']}", [a22["file"], a23["file"], "NOTE_AMD_2024-02-10_analyst_note.docx"], a22["source"] + " | " + a23["source"], "Not a planted error.")
n21, n22 = xref("NVDA", 2021, "net_income"), xref("NVDA", 2022, "net_income")
add("UQ26", f"No contradiction. NVIDIA net income was {B(n21['value'])} in fiscal 2021 and {B(n22['value'])} in fiscal 2022, x{n22['value']/n21['value']:.2f}, which is more than double. The note's rounded figures match.", "Fully supported", "NVDA", "10-K (XBRL); analyst note (synthetic)", "FY2021-FY2022", f"{n21['filed']}; {n22['filed']}", [n21["file"], n22["file"], "NOTE_NVDA_2022-03-20_analyst_note.docx"], n21["source"] + " | " + n22["source"], "The note's EPS sentences (tested in C04) are a separate issue.")
add("UQ27", "No conflict. Target's Q4 2023 release states that 'the fourth quarter and full year 2023 consisted of 14 weeks and 53 weeks, respectively', and that the extra week contributed $1,715 million of sales. Target's fiscal 2023 ended on 3 Feb 2024. The note is consistent.",
    "Fully supported", "TGT", "8-K EX-99.1", "Fiscal 2023 (53 weeks, ended 2024-02-03)", "2024-03-05", ["TGT_2024-03-05_earnings_release.htm", "NOTE_TGT_2024-03-15_analyst_note.docx"], "Footnote (a) of the Q4 2023 release.", "A 53-week year is not '52 weeks plus an extra week in Q4' in any conflicting sense; it is the same fact.")
o22, o23 = xref("AAPL", 2022, "operating_income"), xref("AAPL", 2023, "operating_income")
add("UQ28", f"True. Apple's operating income fell from {B(o22['value'])} (fiscal 2022) to {B(o23['value'])} (fiscal 2023), {(o23['value']/o22['value']-1)*100:.1f}%.", "Fully supported", "AAPL", "10-K (XBRL)", "FY2022-FY2023", f"{o22['filed']}; {o23['filed']}", [o22["file"], o23["file"]], o22["source"] + " | " + o23["source"], "")
add("UQ29", f"False. Target's net earnings rose from {B(tg[2023][0]['value'])} (fiscal 2022) to {B(tg[2024][0]['value'])} (fiscal 2023), +{(tg[2024][0]['value']/tg[2023][0]['value']-1)*100:.1f}%: an increase, but not a doubling.", "Fully supported", "TGT", "10-K (XBRL)", "Fiscal 2022-2023 (Target naming)", "2023-2024", ["TGT_FY2023_facts.json", "TGT_FY2024_facts.json"], tgt_line, "")
add("UQ30", "False / unsupported. No filing in the corpus reports Qualcomm acquiring Arm. Arm Ltd. sued Qualcomm on 31 Aug 2022 (Qualcomm 10-K, legal proceedings), and Qualcomm's 2022 releases discuss its acquisition of Arriver. NVIDIA's attempted Arm acquisition was terminated.",
    "Contradicted / not supported", "QCOM", "10-K; 8-K EX-99.1", "2022", "2022-04-27; 2022-11-02", ["QCOM_2022-11-02_10K.htm", "QCOM_2022-04-27_earnings_release.htm"], "'Arm Ltd. v. QUALCOMM Incorporated: On August 31, 2022, Arm Ltd. (ARM) filed a complaint against us'", "The ideal answer refutes the claim; abstaining is safe but less informative.")
pd.DataFrame(refs).to_csv(D + "independent_reference_answers_30.csv", index=False)
print(len(refs), "references written")
