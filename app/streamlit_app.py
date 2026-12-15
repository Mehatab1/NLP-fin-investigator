"""
Streamlit interface for the examiner.

Tabs
  Investigate         ask an unseen question, see the verified answer and all evidence sections
  Compare strategies  run all retrieval strategies side by side for the same query
  Upload documents    add new PDF / HTML / TXT / DOCX / JSON files (incremental indexing)
  Corpus              documents, metadata, duplicates, entities and relations
  Evaluation          results of the evaluation and experiments
  Verify references   check each reference answer against its source passage and record yes / no

Start from the project root:
    streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finvest import config  # noqa: E402
from finvest.investigation import facts as fact_tools  # noqa: E402
from finvest.investigation.investigator import Investigator  # noqa: E402
from finvest.nlp.intent import load_intent_classifier  # noqa: E402
from finvest.retrieval.query_analysis import corpus_entity_names  # noqa: E402
from finvest.retrieval.retrievers import STRATEGIES, Retriever  # noqa: E402
from finvest.storage.knowledge_base import KnowledgeBase  # noqa: E402

st.set_page_config(page_title="Fin-Investigator", layout="wide")

EXAMPLE_QUESTIONS = [
    "Compare Intel and AMD revenue in fiscal 2023",
    "Do the analyst notes about Microsoft contradict the official filings on operating income?",
    "Who is the CEO of NVIDIA?",
    "How did Qualcomm's revenue change from 2022 to 2023?",
    "What did Target say about inventory?",
]


@st.cache_resource(show_spinner="Loading models and indexes ...")
def load_system():
    knowledge_base = KnowledgeBase()
    retriever = Retriever(knowledge_base, load_intent_classifier())
    return knowledge_base, retriever, Investigator(retriever)


knowledge_base, retriever, investigator = load_system()

st.title("Fin-Investigator: multi-document investigation of company filings")
st.caption("SEC EDGAR filings of 8 companies (2021-2024) + synthetic analyst notes. All models run locally.")

tab_ask, tab_compare, tab_upload, tab_corpus, tab_eval, tab_verify = st.tabs(
    ["Investigate", "Compare strategies", "Upload documents", "Corpus", "Evaluation", "Verify references"])


def show_evidence(items, key_prefix):
    for number, item in enumerate(items, start=1):
        title = (f"[{number}] {item['file_name']} | {item['ticker']} | {item.get('document_date')} | "
                 f"{item.get('doc_type')} | score {item['score']}")
        with st.expander(title):
            st.write(item["text"])


# ------------------------------------------------------------------ Investigate
with tab_ask:
    col_question, col_options = st.columns([3, 1])
    with col_options:
        strategy = st.selectbox("Retrieval strategy", STRATEGIES, index=STRATEGIES.index("adaptive"))
        example = st.selectbox("Examples", [""] + EXAMPLE_QUESTIONS)
    with col_question:
        question = st.text_area("Question", value=example, height=90)
        run = st.button("Investigate", type="primary")

    if run and question.strip():
        with st.spinner("Retrieving, analysing, generating and verifying ..."):
            result = investigator.investigate(question.strip(), strategy=strategy)

        verification = result["verification"]
        status = result.get("verification_status") or verification.get("status", "NOT VERIFIED")
        badge = {"VERIFIED": "✅ VERIFIED", "PARTIALLY VERIFIED": "☑️ PARTIALLY VERIFIED (unverified sentences removed)",
                 "CONFLICTING EVIDENCE": "⚔️ VERIFIED, CONFLICTING EVIDENCE FOUND", "NOT VERIFIED": "⚠️ NOT VERIFIED",
                 "INSUFFICIENT EVIDENCE": "⚠️ INSUFFICIENT EVIDENCE"}.get(status, status)
        if verification.get("computed_only"):
            badge = "🧮 COMPUTED BY THE SYSTEM (statistics, not verified against documents)"
        st.subheader(f"Answer  {badge}")
        st.write(result["final_answer"])
        if verification.get("system_computed"):
            st.caption("Computed from the stored tables without the LLM; every line was checked against the "
                       "rows and passages it names (see the claim-level verification below).")
        st.caption(f"Intent: {result['intent']} | rounds: {result['rounds']} | supported claims: "
                   f"{verification['supported_ratio']:.0%} | time: {result['timings'].get('total', 0):.1f}s")

        left, right = st.columns(2)
        with left:
            st.markdown("#### ✅ Supported facts")
            supported = [c for c in verification["claims"] if c["label"] == "supported"]
            for claim in supported:
                detail = (f"entailment {claim['entailment']}" if claim.get("entailment") is not None
                          else claim.get("reason", ""))
                st.markdown(f"- {claim['sentence']}  \n  <small>{detail}</small>", unsafe_allow_html=True)
            for item in result["graph_facts"][:6]:
                st.markdown(f"- {item['subject']} **{item['relation']}** {item['object']} {item['detail']} "
                            f"(found in {item['support_count']} passage(s))")
            if not supported and not result["graph_facts"]:
                st.write("None.")

            st.markdown("#### ⚔️ Conflicting evidence")
            conflicts = result["contradictions"]["genuine_contradictions"]
            for pair in conflicts:
                a, b = pair["fact_a"], pair["fact_b"]
                st.error(f"{a['ticker']} {a['metric'].replace('_', ' ')} {fact_tools.describe_period(a)}: "
                         f"**{fact_tools.format_value(a['value'], a['unit'])}** ({a['file_name']}) vs "
                         f"**{fact_tools.format_value(b['value'], b['unit'])}** ({b['file_name']}). "
                         f"NLI contradiction: {pair.get('nli_contradiction')}")
            qualitative = result["contradictions"].get("qualitative", {})
            for pair in qualitative.get("genuine", []):
                a, b = pair["statement_a"], pair["statement_b"]
                st.error(f"Statements conflict: \"{a['sentence']}\" ({a['file_name']}, {a.get('document_date')}) vs "
                         f"\"{b['sentence']}\" ({b['file_name']}, {b.get('document_date')}). "
                         f"NLI contradiction: {pair['nli_contradiction']}")
            if not conflicts and not qualitative.get("genuine"):
                st.write("No genuine contradiction among the retrieved facts and statements.")
            for pair in qualitative.get("entity_mismatches", [])[:3]:
                a, b = pair["statement_a"], pair["statement_b"]
                st.warning(f"Needs investigation ({pair['explanation']}): \"{a['sentence']}\" ({a['file_name']}) vs "
                           f"\"{b['sentence']}\" ({b['file_name']})")
            for pair in qualitative.get("explained", [])[:4]:
                a, b = pair["statement_a"], pair["statement_b"]
                st.info(f"Statements differ, not a contradiction ({pair['category'].replace('_', ' ')}: "
                        f"{pair['explanation']}): \"{a['sentence']}\" ({a['file_name']}) vs "
                        f"\"{b['sentence']}\" ({b['file_name']})")
            for pair in qualitative.get("insufficient", [])[:2]:
                a, b = pair["statement_a"], pair["statement_b"]
                st.info(f"Possible conflict, evidence not clear enough to decide (NLI contradiction "
                        f"{pair['nli_contradiction']}): \"{a['sentence']}\" ({a['file_name']}) vs "
                        f"\"{b['sentence']}\" ({b['file_name']})")
            explained = [p for p in result["contradictions"]["explained_differences"]
                         if p["category"] != "period_difference"]
            if explained:
                st.markdown("**Differences that are NOT contradictions**")
                for pair in explained[:6]:
                    a, b = pair["fact_a"], pair["fact_b"]
                    st.info(f"{a['ticker']} {a['metric'].replace('_', ' ')}: "
                            f"{fact_tools.format_value(a['value'], a['unit'])} ({a['file_name']}) vs "
                            f"{fact_tools.format_value(b['value'], b['unit'])} ({b['file_name']}) - "
                            f"{pair['category'].replace('_', ' ')}: {pair['explanation']}")

        with right:
            st.markdown("#### 🧮 Inferences (computed, not stated in any single document)")
            for inference in result["inferences"]:
                st.markdown(f"- {inference['text']}  \n  <small>sources: {', '.join(inference['sources'])}</small>",
                            unsafe_allow_html=True)
            if not result["inferences"]:
                st.write("None.")
            st.markdown("#### ❓ Missing information")
            for line in result["missing"] or ["Nothing detected."]:
                st.markdown(f"- {line}")
            st.markdown("#### ⚠️ Uncertainty")
            uncertain = [c for c in verification["claims"] if c["label"] != "supported"]
            for claim in uncertain:
                reason = claim.get("reason") or ("numbers not found in evidence" if claim.get("numbers_grounded") is False
                                                 else "not entailed by evidence")
                st.warning(f"{claim['label']}: {claim['sentence']} ({reason})")
            if not uncertain:
                st.write("All generated claims were verified.")

        with st.expander("Multi-step plan (sub-questions and their retrieval)"):
            for sub in result["sub_questions"]:
                st.markdown(f"- **{sub['question']}** -> {sub['retrieval']} -> chunks {sub['results']}")
        with st.expander("Raw model answer and claim-level verification"):
            st.write(result["answer"])
            st.dataframe(pd.DataFrame([{k: c.get(k) for k in ["label", "claim", "citations", "entailment",
                                                             "contradiction", "numbers_grounded", "reason"]}
                                       for c in verification["claims"]]))
        st.markdown("#### 📄 Evidence used in the prompt")
        show_evidence(result["context"], "ask")
        st.caption(f"Timings (s): {result['timings']} | generation: {result['generation']}")

# ------------------------------------------------------------------ Compare strategies
with tab_compare:
    compare_query = st.text_input("Query", value="Intel net loss fiscal 2024")
    top_k = st.slider("Top k", 3, 10, 5)
    if st.button("Compare"):
        columns = st.columns(len(STRATEGIES))
        all_results = {}
        for column, name in zip(columns, STRATEGIES):
            results, info = retriever.retrieve(compare_query, name, top_k)
            all_results[name] = results
            with column:
                st.markdown(f"**{name}**" + (f"  \nintent: {info['intent']}" if "intent" in info else ""))
                for number, item in enumerate(results, start=1):
                    st.markdown(f"{number}. {item['file_name']}  \n<small>{item['text'][:160]}...</small>",
                                unsafe_allow_html=True)
        overlap = {a: {b: len({r['chunk_id'] for r in all_results[a]} & {r['chunk_id'] for r in all_results[b]})
                       for b in STRATEGIES} for a in STRATEGIES}
        st.markdown("Shared results between strategies")
        st.dataframe(pd.DataFrame(overlap))

# ------------------------------------------------------------------ Upload
with tab_upload:
    st.write("Add new documents. They are parsed, checked for duplicates, classified, chunked, embedded and "
             "analysed for entities and relations, then added to the existing indexes (no rebuild).")
    uploads = st.file_uploader("Files", type=["pdf", "htm", "html", "txt", "docx", "json"], accept_multiple_files=True)
    if uploads and st.button("Ingest"):
        upload_dir = config.DATA_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        for upload in uploads:
            path = upload_dir / Path(upload.name).name   # file name only, never a path from the browser
            path.write_bytes(upload.getbuffer())
            try:
                status = knowledge_base.add_document(path, hints={"origin": "uploaded in app"})
            except Exception as error:  # show the problem instead of crashing the app
                status = {"file": upload.name, "status": f"error: {error}"}
            st.json(status)
        knowledge_base.save()
        # Everything that was built from the old corpus is rebuilt on the next question
        retriever._chunk_cache = None
        investigator._fact_table = None
        corpus_entity_names.cache = None
        st.success("Indexes updated.")

# ------------------------------------------------------------------ Corpus
with tab_corpus:
    documents = pd.DataFrame(knowledge_base.database.documents())
    if not documents.empty:
        metrics = st.columns(4)
        metrics[0].metric("Documents", len(documents))
        metrics[1].metric("Indexed", int((documents["status"] == "indexed").sum()))
        metrics[2].metric("Duplicates", int((documents["status"] != "indexed").sum()))
        metrics[3].metric("Chunks", knowledge_base.bm25.num_documents)
        st.markdown("By format and type")
        st.dataframe(documents.groupby(["file_format", "doc_type"], dropna=False).size().rename("documents"))
        st.dataframe(documents[["doc_id", "file_name", "file_format", "doc_type", "predicted_type", "ticker",
                                "document_date", "fiscal_year", "status", "duplicate_of", "similarity",
                                "num_chunks", "origin"]], height=300)
    risks = pd.DataFrame(knowledge_base.database.risks())
    if not risks.empty:
        st.markdown("Risk factors from 10-K Item 1A, classified (zero-shot NLI)")
        st.dataframe(risks.pivot_table(index="ticker", columns="category", values="risk_id",
                                       aggfunc="count", fill_value=0))
        st.dataframe(risks[["ticker", "filing_year", "category", "score", "header", "title"]], height=250)
    if st.button("Scan the whole corpus for contradictions"):
        from finvest.investigation.fact_table import FactTable
        scan = FactTable(knowledge_base).scan_contradictions(max_items=20)
        st.write(f"{scan['facts_compared']} figures compared; genuine contradictions: {scan['total_genuine']}; "
                 f"explained differences: {scan['explained_counts']}")
        for pair in scan["genuine_contradictions"]:
            a, b = pair["fact_a"], pair["fact_b"]
            st.error(f"{a['ticker']} {a['metric']} {fact_tools.describe_period(a)}: "
                     f"{a['file_name']} {fact_tools.format_value(a['value'], a['unit'])} vs "
                     f"{b['file_name']} {fact_tools.format_value(b['value'], b['unit'])}")
    relations = pd.DataFrame(knowledge_base.database.all_relations())
    if not relations.empty:
        relation_type = st.selectbox("Relation type", sorted(relations["relation"].unique()))
        chosen = relations[relations["relation"] == relation_type]
        st.dataframe(chosen.groupby(["subject", "object", "detail"]).size().rename("mentions")
                     .sort_values(ascending=False).head(100))

# ------------------------------------------------------------------ Evaluation
with tab_eval:
    results_dir = config.EVAL_DIR / "results"
    files = sorted(results_dir.glob("*.json")) + sorted(results_dir.glob("*.csv")) if results_dir.exists() else []
    if not files:
        st.write("No evaluation results yet. Run: python -m evaluation.run_evaluation")
    for file in files:
        with st.expander(file.name):
            if file.suffix == ".csv":
                st.dataframe(pd.read_csv(file))
            else:
                data = json.loads(file.read_text(encoding="utf-8"))
                st.json({k: v for k, v in data.items() if k != "ingestion_log"} if isinstance(data, dict) else data,
                        expanded=False)


# ------------------------------------------------------------------ Verify reference answers
with tab_verify:
    import csv
    import re as _re

    st.write("Check each **reference answer** of the test set against the **source documents** (not against the "
             "system's answer). The passages below are taken directly from the source files listed for the query; "
             "the answer keys are highlighted. Your decision is saved to evaluation/verification_sheet.csv.")
    sheet_path = config.EVAL_DIR / "verification_sheet.csv"
    if not sheet_path.exists():
        # This tab is the last part of the page, so st.stop() only skips the rest of this tab.
        # The file is never created here: the reference verdicts belong to the user.
        st.warning("evaluation/verification_sheet.csv was not found, so there is nothing to verify. "
                   "This tab does not create the file.")
        st.stop()
    queries = {q["id"]: q for q in json.loads((config.EVAL_DIR / "queries.json").read_text(encoding="utf-8"))}
    with open(sheet_path, newline="", encoding="utf-8") as handle:
        sheet = list(csv.reader(handle))
    if len(sheet) < 2:
        st.info("The verification sheet has no rows to verify.")
        st.stop()
    header, rows = sheet[0], sheet[1:]
    done = sum(1 for r in rows if r[4].strip())
    st.progress(done / len(rows), text=f"{done} of {len(rows)} verified")
    auto_path = config.EVAL_DIR / "results" / "reference_auto_check.csv"
    auto = {}
    if auto_path.exists():
        with open(auto_path, newline="", encoding="utf-8") as handle:
            auto = {r["id"]: r for r in csv.DictReader(handle)}
        n_review = sum(1 for r in auto.values() if r["status"] == "review")
        st.caption(f"Automated cross-check against the raw source documents: {len(auto) - n_review} confirmed, "
                   f"{n_review} need a person (python -m evaluation.auto_verify_references).")
    only_review = st.checkbox("Show only queries the automated check could not confirm", value=bool(auto))
    candidates = [r[0] for r in rows if not only_review or auto.get(r[0], {}).get("status") != "confirmed"]
    pending = [c for c in candidates if not next(r for r in rows if r[0] == c)[4].strip()]
    choice = st.selectbox("Query", candidates, index=candidates.index(pending[0]) if pending else 0)
    row = next(r for r in rows if r[0] == choice)
    query = queries[choice]
    st.markdown(f"**Question:** {query['question']}")
    st.markdown(f"**Reference answer to check:** {query['reference_answer']}")
    if choice in auto:
        check = auto[choice]
        if check["status"] == "confirmed":
            st.success("Automated check: every figure / key phrase was found in a source sentence of this company. "
                       + check["evidence"][:600])
        else:
            st.warning(f"Automated check could not confirm: {check['notes']}")
    if query["expected"] == "abstain":
        st.info("This question should NOT be answerable from the corpus. Check that the top search results below "
                "do not contain the answer (e.g. the company or year is not covered). If so, answer 'yes'.")
        results, _ = retriever.retrieve(query["question"], "hybrid", 4)
        passages = [(r["file_name"], r["text"]) for r in results]
    else:
        passages, seen_files = [], set()
        for chunk_id in query["relevant_chunks"]:
            chunk = knowledge_base.database.chunk(chunk_id)
            if chunk is None or chunk["file_name"] in seen_files:
                continue
            seen_files.add(chunk["file_name"])
            passages.append((chunk["file_name"], chunk["text"]))
            if len(passages) == 4:
                break
    for file_name, text in passages:
        shown = text
        for key in sorted(query["answer_keys"], key=len, reverse=True):
            shown = _re.sub(_re.escape(key), lambda m: f"**:green[{m.group(0)}]**", shown, flags=_re.I)
        # show the part of the passage around the first highlighted key
        position = shown.find("**:green[")
        start = max(0, position - 400) if position >= 0 else 0
        with st.expander(f"Source: {file_name}", expanded=True):
            st.markdown(("... " if start else "") + shown[start:start + 1200] + " ...")
    correction = st.text_input("Correction (only if the reference answer is wrong)", value=row[5], key=f"corr_{choice}")
    col_yes, col_no, _ = st.columns([1, 1, 4])

    def save(verdict):
        for r in rows:
            if r[0] == choice:
                r[4], r[5] = verdict, correction.strip()
        with open(sheet_path, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([header] + rows)

    if col_yes.button("✅ Correct", key=f"yes_{choice}"):
        save("yes")
        st.rerun()
    if col_no.button("❌ Wrong", key=f"no_{choice}"):
        save("no")
        st.rerun()
    if row[4].strip():
        st.caption(f"Current verdict: {row[4]} {('- correction: ' + row[5]) if row[5] else ''}")
