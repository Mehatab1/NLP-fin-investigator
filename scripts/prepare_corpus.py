"""
Prepare the final corpus from the downloaded SEC documents.

1. Format diversity: for every company, one 2021 earnings release is converted
   to PDF and another one to plain TXT. The converted file REPLACES the HTML
   original in the corpus (so it is not a duplicate). This exercises the PDF
   and TXT parsers on real content. Clearly marked as "derived" in the manifest.
2. Synthetic analyst notes (DOCX): short notes written for this project that
   mix correct statements with planted errors and period/scope differences.
   They are the controlled test cases for contradiction detection
   (requirement E). Every planted case is listed in evaluation/planted_cases.json.
   They are labelled SYNTHETIC in the manifest and in the document text.
3. Duplicate test files: 3 exact copies and 3 lightly edited versions of real
   releases, used to test exact and near-duplicate detection.

Run from the project root:  python -m scripts.prepare_corpus
"""

import csv
import json
import random
import shutil

import docx
import pymupdf

from finvest import config
from finvest.ingestion.parsers import parse_html
from finvest.ingestion.preprocessing import clean_text

RAW = config.RAW_DIR

# ---------------------------------------------------------------------------
# Synthetic analyst notes. Figures are taken from the SEC XBRL facts in
# data/raw/json; the "planted" list records which sentence is wrong and why.
# ---------------------------------------------------------------------------
ANALYST_NOTES = [
    {
        "file": "NOTE_AAPL_2024-11-15_analyst_note.docx", "ticker": "AAPL", "date": "2024-11-15",
        "title": "Apple Inc. - fiscal 2024 review (SYNTHETIC analyst note)",
        "sentences": [
            "Apple reported total revenue of $391.0 billion for fiscal 2024, which ended on September 28, 2024.",
            "Fiscal 2024 revenue was higher than the $383.3 billion reported for fiscal 2023.",
            "Apple's net income for fiscal 2024 rose to $101.2 billion.",
            "Research and development expense reached $31.4 billion in fiscal 2024.",
        ],
        "planted": [{"sentence": 3, "type": "genuine_contradiction",
                     "explanation": "XBRL facts report fiscal 2024 net income of $93.7 billion; the note says $101.2 billion."}],
    },
    {
        "file": "NOTE_MSFT_2024-09-10_analyst_note.docx", "ticker": "MSFT", "date": "2024-09-10",
        "title": "Microsoft Corporation - fiscal year 2024 summary (SYNTHETIC analyst note)",
        "sentences": [
            "Microsoft's revenue for fiscal year 2024, which ended June 30, 2024, was $245.1 billion.",
            "Operating income for fiscal year 2024 was $88.5 billion.",
            "Net income for fiscal year 2024 was $88.1 billion.",
        ],
        "planted": [{"sentence": 2, "type": "genuine_contradiction",
                     "explanation": "$88.5 billion is fiscal 2023 operating income; fiscal 2024 operating income was $109.4 billion."}],
    },
    {
        "file": "NOTE_INTC_2025-02-05_analyst_note.docx", "ticker": "INTC", "date": "2025-02-05",
        "title": "Intel Corporation - 2024 results commentary (SYNTHETIC analyst note)",
        "sentences": [
            "Intel's revenue for fiscal 2024 was $53.1 billion, slightly below the $54.2 billion of fiscal 2023.",
            "Intel reported net income of $1.7 billion for fiscal 2024.",
            "Research and development spending stayed above $16 billion in both years.",
        ],
        "planted": [{"sentence": 2, "type": "genuine_contradiction",
                     "explanation": "Intel reported a net LOSS of $18.8 billion for fiscal 2024; $1.7 billion was fiscal 2023 net income."}],
    },
    {
        "file": "NOTE_NVDA_2022-03-20_analyst_note.docx", "ticker": "NVDA", "date": "2022-03-20",
        "title": "NVIDIA Corporation - earnings per share history (SYNTHETIC analyst note)",
        "sentences": [
            "NVIDIA's diluted earnings per share were $6.90 for fiscal 2021.",
            "NVIDIA's diluted earnings per share were $3.85 for fiscal 2022.",
            "NVIDIA's net income more than doubled from $4.3 billion in fiscal 2021 to $9.8 billion in fiscal 2022.",
        ],
        "planted": [{"sentence": 1, "type": "scope_difference",
                     "explanation": "The fall in EPS reflects NVIDIA's four-for-one stock split in July 2021 (per-share basis changed), not lower profit: net income rose."}],
    },
    {
        "file": "NOTE_TGT_2024-03-15_analyst_note.docx", "ticker": "TGT", "date": "2024-03-15",
        "title": "Target Corporation - fiscal 2023 recap (SYNTHETIC analyst note)",
        "sentences": [
            "Target's total revenue for fiscal 2023 was $107.4 billion.",
            "Fiscal 2023 at Target ended on February 3, 2024 and contained 53 weeks.",
            "Net earnings for fiscal 2023 were $4.1 billion.",
        ],
        "planted": [{"sentence": 0, "type": "period_label_difference",
                     "explanation": "Target names a fiscal year after the calendar year in which it starts; the same period appears in our XBRL file named by its end date (2024). Not a contradiction."}],
    },
    {
        "file": "NOTE_QCOM_2023-12-01_analyst_note.docx", "ticker": "QCOM", "date": "2023-12-01",
        "title": "QUALCOMM Incorporated - fiscal 2023 overview (SYNTHETIC analyst note)",
        "sentences": [
            "Qualcomm's revenue grew in fiscal 2023 to $46.0 billion.",
            "Diluted earnings per share for fiscal 2023 were $6.42.",
            "Research and development expense was $8.8 billion in fiscal 2023.",
        ],
        "planted": [{"sentence": 0, "type": "genuine_contradiction",
                     "explanation": "Fiscal 2023 revenue fell to $35.8 billion from $44.2 billion in fiscal 2022."}],
    },
    {
        "file": "NOTE_AMD_2024-02-10_analyst_note.docx", "ticker": "AMD", "date": "2024-02-10",
        "title": "Advanced Micro Devices - 2023 overview (SYNTHETIC analyst note)",
        "sentences": [
            "AMD's revenue for 2023 was $22.7 billion, compared with $23.6 billion in 2022.",
            "AMD completed its acquisition of Xilinx in February 2022.",
            "AMD's 2023 operating income was $401 million, much lower than its non-GAAP operating income.",
        ],
        "planted": [{"sentence": 2, "type": "terminology_difference",
                     "explanation": "GAAP and non-GAAP operating income measure different things; different values are not a contradiction."}],
    },
    {
        "file": "NOTE_WMT_2024-06-01_analyst_note.docx", "ticker": "WMT", "date": "2024-06-01",
        "title": "Walmart Inc. - fiscal 2024 snapshot (SYNTHETIC analyst note)",
        "sentences": [
            "Walmart's total revenues for fiscal 2024, which ended January 31, 2024, were $642.6 billion.",
            "Walmart's consolidated net income attributable to Walmart for fiscal 2024 was $15.5 billion.",
            "Walmart completed a three-for-one stock split in February 2024, so per-share figures reported afterwards are split-adjusted.",
        ],
        "planted": [],
    },
]


def write_docx(note, path):
    document = docx.Document()
    document.add_heading(note["title"], level=1)
    document.add_paragraph(f"Date: {note['date']}. This note was written for an NLP examination project "
                           "and is SYNTHETIC: it intentionally contains errors for testing.")
    for sentence in note["sentences"]:
        document.add_paragraph(sentence)
    document.save(path)


def write_pdf(text, path):
    """Render plain text into a simple multi-page A4 PDF."""
    pdf = pymupdf.open()
    lines = text.splitlines()
    for start in range(0, len(lines), 55):
        page = pdf.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(40, 40, 555, 810), "\n".join(lines[start:start + 55]),
                            fontsize=8, fontname="helv")
    pdf.save(path)


def main():
    with open(config.DATA_DIR / "manifest.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    # 1) Derived formats: first two 2021 releases per company become PDF and TXT
    (RAW / "pdf").mkdir(exist_ok=True)
    (RAW / "txt").mkdir(exist_ok=True)
    for ticker in config.COMPANIES:
        releases = sorted([r for r in rows if r["ticker"] == ticker and r["doc_type"] == "earnings_release"],
                          key=lambda r: r["filing_date"])
        for row, target in zip(releases[:2], ["pdf", "txt"]):
            if row["file"].startswith("raw/html/") is False:
                continue  # already converted in an earlier run
            text = clean_text(parse_html(config.DATA_DIR / row["file"]))
            new_path = RAW / target / (row["file"].split("/")[-1].rsplit(".", 1)[0] + "." + target)
            if target == "pdf":
                write_pdf(text, new_path)
            else:
                new_path.write_text(text, encoding="utf-8")
            row["file"] = str(new_path.relative_to(config.DATA_DIR))
            row["origin"] = f"derived: {target.upper()} rendered from SEC EDGAR HTML"
            print("converted", new_path.name)

    # 2) Synthetic analyst notes
    (RAW / "docx").mkdir(exist_ok=True)
    rows = [r for r in rows if r["doc_type"] != "analyst_note"]
    planted_cases = []
    for note in ANALYST_NOTES:
        path = RAW / "docx" / note["file"]
        write_docx(note, path)
        rows.append({"file": str(path.relative_to(config.DATA_DIR)), "ticker": note["ticker"], "form": "NOTE",
                     "doc_type": "analyst_note", "filing_date": note["date"], "period_end": "",
                     "source_url": "", "origin": "SYNTHETIC (written for this project)"})
        for case in note["planted"]:
            planted_cases.append({"file": note["file"], "ticker": note["ticker"],
                                  "sentence": note["sentences"][case["sentence"]],
                                  "type": case["type"], "explanation": case["explanation"]})
    config.EVAL_DIR.mkdir(exist_ok=True)
    (config.EVAL_DIR / "planted_cases.json").write_text(json.dumps(planted_cases, indent=2), encoding="utf-8")

    with open(config.DATA_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 3) Duplicate test files (not part of the manifest; used by tests/evaluation)
    duplicate_dir = RAW / "duplicates"
    duplicate_dir.mkdir(exist_ok=True)
    generator = random.Random(7)
    html_releases = sorted(r["file"] for r in rows if r["file"].startswith("raw/html/") and r["doc_type"] == "earnings_release")
    for index, file in enumerate(generator.sample(html_releases, 3)):
        shutil.copy(config.DATA_DIR / file, duplicate_dir / f"EXACTCOPY{index}_{file.split('/')[-1]}")
    for index, file in enumerate(generator.sample(html_releases, 3)):
        text = clean_text(parse_html(config.DATA_DIR / file))
        lines = text.splitlines()
        # Edit about 5% of the lines: this simulates an amended / re-formatted version
        for position in generator.sample(range(len(lines)), max(1, len(lines) // 20)):
            lines[position] = lines[position] + " (revised)"
        edited = "AMENDED VERSION\n" + "\n".join(lines)
        (duplicate_dir / f"NEARCOPY{index}_{file.split('/')[-1].rsplit('.', 1)[0]}.txt").write_text(
            edited, encoding="utf-8")
    print("documents in manifest:", len(rows))


if __name__ == "__main__":
    main()
