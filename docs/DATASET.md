# Dataset: provenance, scope and limitations

## Source and legal basis
| Item | Details |
|---|---|
| Original source | U.S. Securities and Exchange Commission, EDGAR system (https://www.sec.gov/edgar) |
| Licence / lawful use | EDGAR filings are public U.S. government records, free to access and reuse. SEC "fair access" rules apply to automated downloads: at most 10 requests/second and a User-Agent naming the requester; our script uses 5 requests/second and reads the User-Agent from `.env`. |
| Personal data | None beyond the names of corporate executives as published in public filings. No private individuals. |
| Acquisition | `python -m scripts.download_edgar` (submissions API → filing index pages → exhibits; XBRL companyfacts API) |
| Download date | 11 December 2026 |

## Scope
* **Companies (8):** Apple, Microsoft, NVIDIA, AMD, Intel, Qualcomm (technology / semiconductors), Walmart, Target (retail).
* **Period:** filings dated 2021-01-01 to 2024-12-31.
* **Document types and formats:**

| Type | Source | Format | Count |
|---|---|---|---|
| Earnings press releases (8-K Item 2.02, Exhibit 99.1) | SEC EDGAR | HTML | 105 |
| Earnings press releases converted for format diversity | derived from EDGAR HTML | PDF 8, TXT 8 | 16 |
| Lists of subsidiaries (10-K Exhibit 21) | SEC EDGAR | HTML | 29 |
| Annual financial facts (XBRL companyfacts, one file per fiscal year) | SEC XBRL API, restructured | JSON | 32 |
| Analyst notes with planted errors | **SYNTHETIC**, written for this project | DOCX | 8 |
| Risk Factors sections (10-K Item 1A) of the 10-Ks filed in 2022 and 2024 — added after the audit | SEC EDGAR, section extracted | TXT | 15 |
| **Total in manifest** | | 5 formats | **205** |
| Duplicate test files (3 exact copies, 3 edited copies) | derived | HTML / TXT | 6 |

Every file, its source URL and origin are listed in `data/manifest.csv`.
After de-duplication 203 documents are indexed (two consecutive Apple Exhibit 21
lists are near-duplicates of an earlier one), giving 4,183 chunks and 5,958 relations.
The 15 risk-factor sections contain 406 individual risk factors (segmented and classified
by `scripts/build_risks.py`). Before the audit the corpus had 188 indexed documents and 2,960
chunks; the evaluation in the report states which corpus each result used.

### Current counts (from `data/manifest.csv` and `data/index/finvest.sqlite`)
| | Count |
|---|---|
| Files in the manifest | 205 |
| Duplicate test files (EXACTCOPY0-2, NEARCOPY0-2) | 6 |
| Documents ingested | 211 |
| Skipped as exact duplicates (the 3 EXACTCOPY files) | 3 |
| Skipped as near duplicates (3 NEARCOPY files + Apple Exhibit 21 of 2022-10-28 and 2023-11-03) | 5 |
| **Indexed documents** | **203** |
| — earnings releases / financial facts / subsidiary lists / risk factors / analyst notes | 121 / 32 / 27 / 15 / 8 |
| Chunks | 4,183 |
| Relations: MENTIONS / SUBSIDIARY_OF / INCORPORATED_IN / HAS_EXECUTIVE / ACQUIRED | 4,268 / 689 / 689 / 277 / 35 |
| **Relations total** | **5,958** |
| Entity mentions (rows of the entities table) | 51,125 |
| Individual risk factors | 406 |

The Target Exhibit 21 lists (4 files) are plain "Name (STATE)" lines, not tables, so the
current index holds no SUBSIDIARY_OF relations for Target (see the limitations in REPORT.md).

## Preprocessing
1. Parsing per format (finvest/ingestion/parsers.py); HTML tables become "cell | cell" lines.
2. Whitespace/Unicode normalisation; removal of long legal disclaimer paragraphs.
3. Chunking into 200-word windows with 40-word overlap.
4. The XBRL JSON is rewritten as one sentence per metric, naming the company's own fiscal-year label.

## Synthetic data (clearly separated)
The 8 analyst notes in `data/raw/docx/` are **not real documents**. Each states in its
text that it is synthetic. They contain correct statements, planted contradictions
(e.g. a wrong net income), and planted non-contradictions (period label, stock split,
GAAP vs non-GAAP). The planted cases are listed in `evaluation/planted_cases.json`.
They exist to test requirement E in a controlled way.

## Splits
| Set | Size | Use |
|---|---|---|
| Intent training (templates) | 892 | fine-tuning the intent classifier |
| Intent validation (unseen templates) | 281 | model selection for the classifier |
| Development queries (automatic, XBRL) | 30 | debugging and optimisation experiments (G1–G6) |
| **Test queries (hand-written)** | **70** | final evaluation; from 12 Dec also a regression set (REPORT 12-14) |
| Paraphrases of the test queries | 2 x 70 | robustness to rewording (REPORT 12.6) |
| Stress questions | 18 | self-audit; guided the REPORT 12 fixes |
| Former "unseen" questions (UQ) | 30 | blind run 13 Dec; regression set from the 13 Dec repairs |
| Holdout (generated from raw files) | 57 | two blind runs 13 Dec; development set from 14 Dec (REPORT 14) |
| Fresh holdout (XBRL facts) | 42 | single first-contact run (code f721bdd, before the intent retrain); references verified by hand by the author (reports/fresh_holdout/) |

The test queries were written by hand, not generated from the intent templates. Correction (REPORT section 15): the
independence audit (reports/evaluation_independence/) found that the template filling nevertheless produced three of
them verbatim (R01, R11, U02 in data/intent/train.json), and that seven test queries share a (company, metric, year)
with the development set (M03, M04, M07, M08, T09; T07 and C05 under Target's fiscal-year naming). The three
queries were later removed from data/intent/train.json and the intent model was retrained; the affected results
are reported separately in REPORT section 15.

## Limitations
* Risk factors: Walmart's 10-K filed in 2022 is not in EDGAR's recent-filings list, so Walmart
  has a 2024 risk section only (15 of 16 sections). Item 1A is located with heading rules;
  for Intel, whose 10-K has a non-standard layout, a stand-alone "Risk Factors" heading is used.
* Walmart has only 6 earnings releases and 1 subsidiary list, and Target's Exhibit 21 uses a layout from which no subsidiary relations were extracted: EDGAR's "recent filings"
  list for Walmart is dominated by other filing types, so older 8-Ks are not in it.
* Press-release tables are parsed as text rows; numbers inside tables are not used by
  the fact extractor (only sentences are), so some facts are only available from the XBRL files.
* XBRL values are taken from the first 10-K that reported them; later restatements are ignored.
  Walmart's fiscal 2024 EPS is reported split-adjusted (after the 2024 3-for-1 split).
* The XBRL "revenue" tag for Walmart is net sales, not total revenues; no test query relies on it.
* English only; 8 companies; 4 years — results do not necessarily generalise to other sectors.

## Reproduction
```bash
cp .env.example .env                 # add your name + email (SEC requirement)
python -m scripts.download_edgar     # ~10 min
python -m scripts.prepare_corpus     # derived PDF/TXT, synthetic notes, duplicate tests
python -m scripts.download_risk_factors   # 10-K Item 1A sections (added after the audit)
python -m scripts.build_index --fresh
python -m scripts.build_risks        # segment and classify the risk factors
```
Filings can be re-downloaded at any time; amended filings published after
11 Dec 2026 could change the XBRL values slightly.
