"""
The investigator: multi-step retrieval, evidence aggregation, contradiction
analysis, generation and verification (requirements D, E and F).

investigate(question) runs:

  1. intent       fine-tuned classifier (or rules) decides the query type
  2. decompose    multi-hop questions -> sub-questions (decomposer.py)
  3. retrieve     one retrieval operation per sub-question (adaptive router)
  4. aggregate    merge evidence, extract structured facts, graph facts
  5. analyse      contradictions vs explained differences, computed inferences,
                  missing information
  6. generate     local LLM writes a cited answer
  7. verify       claim-level NLI + numeric grounding
  8. decide       accept / retrieve more and regenerate once / abstain

The output keeps SUPPORTED FACTS, CONFLICTS, INFERENCES, MISSING INFORMATION
and UNCERTAINTY in separate sections, each with source references.
"""

import re
import time

from finvest.retrieval.normalise import normalise_query
from finvest import config
from finvest.generation import generator, verifier
from finvest.investigation import contradictions, decomposer, facts as fact_tools
from finvest.investigation.fact_table import LEAD_SENTENCE, FactTable, scan_answer_items, verify_scan_items
from finvest.investigation import risk_answers
from finvest.retrieval import query_analysis

OFFICIAL_TYPES = {"earnings_release", "financial_facts", "subsidiary_list"}
# "Which company lists X as a subsidiary?", "Which company owns X?", "parent company of X"
PARENT_QUESTION = re.compile(r"\b(?:which|what) compan\w*\b[^?]*\b(?:lists?|owns?)\b|\bparent (?:company )?of\b|"
                             r"\bwho owns\b|\bsubsidiary of which\b", re.I)
METRIC_KEYWORDS = {"revenue": "revenue", "sales": "revenue", "net income": "net_income", "net loss": "net_income",
                   "operating income": "operating_income", "eps": "diluted_eps", "earnings per share": "diluted_eps",
                   "r&d": "research_and_development", "research and development": "research_and_development"}


SHORT_NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel",
               "QCOM": "Qualcomm", "WMT": "Walmart", "TGT": "Target"}


def metrics_in(question):
    lowered = question.lower()
    return sorted({metric for word, metric in METRIC_KEYWORDS.items() if word in lowered})


class Investigator:
    def __init__(self, retriever, generator_model=config.GENERATOR_MODEL, use_decomposition=True,
                 use_verification=True, top_k=config.TOP_K, max_context=config.MAX_CONTEXT_CHUNKS,
                 align_citations=True):
        self.retriever = retriever
        self.align_citations = align_citations
        self.generator_model = generator_model
        self.use_decomposition = use_decomposition
        self.use_verification = use_verification
        self.top_k = top_k
        self.max_context = max_context

    # ------------------------------------------------------------------ retrieval
    def allowed_chunks(self, ticker=None, source_filter=None):
        if ticker is None and source_filter is None:
            return None
        allowed = set()
        for chunk_id, row in self.retriever.chunk_table().items():
            if ticker and row["ticker"] != ticker:
                continue
            if source_filter == "official" and row["doc_type"] not in OFFICIAL_TYPES:
                continue
            if source_filter == "analyst_note" and row["doc_type"] != "analyst_note":
                continue
            allowed.add(chunk_id)
        return allowed

    def retrieve_for(self, sub, strategy):
        """One retrieval operation for one sub-question."""
        if sub.get("source_filter") or (strategy == "adaptive" and sub.get("ticker") and sub.get("year") is None
                                        and self.retriever.predict_intent(sub["question"]) != "relationship"):
            allowed = self.allowed_chunks(sub.get("ticker"), sub.get("source_filter"))
            ranking = self.retriever.hybrid(sub["question"], self.top_k, allowed)
            results = [self.retriever.describe(cid, score) for cid, score in ranking]
            return results, {"strategy": "hybrid+filter", "intent": None}
        return self.retriever.retrieve(sub["question"], strategy, self.top_k)

    @property
    def fact_table(self):
        if getattr(self, "_fact_table", None) is None:
            self._fact_table = FactTable(self.retriever.kb)
        return self._fact_table

    def answer_from_fact_table(self, question, intent, started):
        """
        Dataset-wide questions are answered from the table of annual SEC figures (or the
        dataset-wide contradiction scan) instead of top-k retrieval. Returns a result dict or None.
        """
        computed, mode = None, "risk_table"
        import re as _re
        disclosure_question = (_re.search(r"\bdisclos\w*|\bdiscuss\w*", question, _re.I)
                               and _re.search(r"which compan|what compan|compan\w* (?:that|which)", question, _re.I)
                               and any(_re.search(p, question, _re.I) for p in risk_answers.CATEGORY_WORDS.values()))
        if risk_answers.is_risk_question(question) or disclosure_question:
            computed = risk_answers.answer_with_items(self.retriever.kb.database, question)
        if computed is None:
            computed = self.fact_table.answer(question)
            mode = "fact_table"
        if computed is None:
            computed = scan_answer_items(self.fact_table, question)
            mode = "contradiction_scan"
        if computed is None:
            return None
        text, rows = computed[0], computed[1]
        items = computed[2] if len(computed) > 2 else None
        context, seen = [], set()
        for row in rows:
            if row.get("chunk_id") and row["chunk_id"] not in seen:
                seen.add(row["chunk_id"])
                context.append(self.retriever.describe(row["chunk_id"], 1.0))
        if items is not None:
            # Risk-table and scan answers: every line is checked against the stored rows / passages it names
            # (no automatic acceptance); count and method sentences are marked as computed, not verified.
            database = self.retriever.kb.database
            claims = (risk_answers.verify_items(items, database) if mode == "risk_table"
                      else verify_scan_items(items, database))
            claims, text = self.cite_claims(claims, context)
            verification = self.summarise_computed(claims)
        elif mode == "fact_table" and context:
            verification = verifier.verify_answer(text, context[:20], [row["sentence"] for row in rows])
            # Sentences without figures (the computed order, fiscal-calendar notes) are produced by code
            claims = []
            for claim in verification["claims"]:
                if claim["label"] != "supported" and not verifier.numbers_in(claim["claim"]):
                    claim = {**claim, "label": "abstention", "reason": "computed by the system (no figures to verify)"}
                elif claim["label"] != "supported" and LEAD_SENTENCE.match(claim["claim"]) \
                        and claim.get("numbers_grounded"):
                    # "Walmart had the highest revenue ... ($605.88 billion)": the ranking is computed from the
                    # table rows below it, and its figure is one of those verified figures
                    claim = {**claim, "label": "supported",
                             "reason": "ranking computed by the system from the verified figures"}
                claims.append(claim)
            verification = verifier.summarise(claims)
            if verification["decision"] != "accept":
                verification["decision"] = "abstain"
        else:
            # A fact-table answer without any passage cannot be verified: it is not shown as verified.
            verification = {"claims": [{"sentence": text, "claim": text, "citations": [], "label": "unsupported",
                                        "reason": "no source passage to verify the figures against"}],
                            "supported_ratio": 0.0, "decision": "abstain"}
        verification["system_computed"] = True
        analysis = query_analysis.analyse(question)
        report = {"genuine_contradictions": [], "explained_differences": [], "consistent": []}
        verification["status"] = verifier.verification_status(verification)
        return {
            "question": question, "intent": intent, "strategy": mode, "sub_questions": [
                {"question": f"{mode.replace('_', ' ')} over the whole corpus", "retrieval": {"strategy": mode},
                 "results": [c["chunk_id"] for c in context]}],
            "evidence": context, "facts": rows, "graph_facts": [], "contradictions": report, "inferences": [],
            "missing": self.find_missing(question, [], rows, context or [{}], []),
            "answer": text, "context": context if items is not None else context[:20],
            "verification": verification, "verification_status": verification["status"], "rounds": 1,
            "final_answer": self.final_answer(text, verification) + self.coverage_note(analysis),
            "generation": {"prompt_tokens": 0, "new_tokens": 0, "generation_seconds": 0.0, "model": f"{mode} (no LLM)"},
            "timings": {"total": round(time.perf_counter() - started, 3)},
        }

    def answer_from_relations(self, question, intent, started):
        """
        "Which company lists X as a subsidiary?" / "Where is X incorporated?" are answered from the
        SUBSIDIARY_OF / INCORPORATED_IN relations of the Exhibit 21 lists, because the generator
        sometimes names an intermediate holding company or another company of the passages.
        Only used when exactly one parent is found. Returns a result dict or None.
        """
        asks_parent = PARENT_QUESTION.search(question)
        asks_place = re.search(r"\bincorporated\b", question, re.I) and re.search(r"\bwhere\b", question, re.I)
        if not (asks_parent or asks_place):
            return None
        facts = self.retriever.graph_facts(question)
        lowered = question.lower()
        owned = [f for f in facts if f["relation"] == "SUBSIDIARY_OF"]
        parents = {f["object"] for f in owned}
        if len(parents) != 1 or next(iter(parents)) not in config.COMPANIES:
            return None
        parent = next(iter(parents))
        named = [f for f in owned if f["subject"].lower() in lowered]
        database = self.retriever.kb.database
        if asks_place:
            if not named:
                return None
            subject = named[0]["subject"]
            places = [f for f in facts if f["relation"] == "INCORPORATED_IN" and f["subject"] == subject]
            if not places:
                return None
            used = places[:3]
            text = (f"{subject} is incorporated in {' / '.join(dict.fromkeys(f['object'] for f in used))}, "
                    f"according to {decomposer.company_name(parent)}'s list of subsidiaries "
                    f"({database.document(used[0]['doc_id'])['file_name']}).")
        else:
            used = named or owned
            subjects = list(dict.fromkeys(f["subject"] for f in used))
            files = list(dict.fromkeys(database.document(f["doc_id"])["file_name"] for f in used))
            listed = (subjects[0] if len(subjects) == 1
                      else f"{len(subjects)} matching entities (e.g. {', '.join(subjects[:3])})")
            text = (f"{decomposer.company_name(parent)} ({config.COMPANIES[parent]['name']}) lists {listed} as a "
                    f"subsidiary in its Exhibit 21 list of subsidiaries ({', '.join(files[:3])}).")
        context, seen = [], set()
        for fact in used:
            chunk_id = self.evidence_chunk(fact)
            if chunk_id is not None and chunk_id not in seen:
                seen.add(chunk_id)
                context.append(self.retriever.describe(chunk_id, 1.0))
        claims, text = self.cite_claims([self.check_relation_claim(text, used, parent, asks_place)], context)
        verification = self.summarise_computed(claims)
        verification["system_computed"] = True
        verification["status"] = verifier.verification_status(verification)
        report = {"genuine_contradictions": [], "explained_differences": [], "consistent": []}
        return {
            "question": question, "intent": intent, "strategy": "relation_table", "sub_questions": [
                {"question": "relation table (Exhibit 21 lists)", "retrieval": {"strategy": "relation_table"},
                 "results": [c["chunk_id"] for c in context]}],
            "evidence": context, "facts": [], "graph_facts": used, "contradictions": report, "inferences": [],
            "missing": [], "answer": text, "context": context, "verification": verification,
            "verification_status": verification["status"], "rounds": 1,
            "final_answer": self.final_answer(text, verification),
            "generation": {"prompt_tokens": 0, "new_tokens": 0, "generation_seconds": 0.0,
                           "model": "relation_table (no LLM)"},
            "timings": {"total": round(time.perf_counter() - started, 3)},
        }

    def evidence_chunk(self, fact):
        """Chunk of the fact's document that contains the fact's evidence line (or its subject)."""
        needle = (fact.get("evidence") or fact["subject"])[:60]
        for chunk_id, row in self.retriever.chunk_table().items():
            if row["doc_id"] == fact["doc_id"] and (needle in row["text"] or fact["subject"] in row["text"]):
                return chunk_id
        return None

    def check_relation_claim(self, text, used, parent, asks_place):
        """
        A relation-table answer is one claim. It is supported only if, for every relation it uses, the source
        document is the parent's own subsidiary list (relationship direction: the subsidiary belongs to the
        company whose Exhibit 21 lists it) and the passage contains the subsidiary (and, for "where", the place).
        """
        database, problems, chunk_ids = self.retriever.kb.database, [], []
        for fact in used:
            document = database.document(fact["doc_id"]) or {}
            if document.get("ticker") != parent:
                problems.append(f"{document.get('file_name', 'the source')} is not {parent}'s own filing")
            if document.get("doc_type") not in (None, "subsidiary_list"):
                problems.append(f"{document.get('file_name')} is not a list of subsidiaries")
            chunk_id = self.evidence_chunk(fact)
            row = self.retriever.chunk_table().get(chunk_id) if chunk_id is not None else None
            if row is None:
                problems.append(f"no passage of the source contains {fact['subject']}")
                continue
            chunk_ids.append(chunk_id)
            if fact["relation"] == "INCORPORATED_IN" and fact["object"] not in row["text"]:
                problems.append(f"the passage does not name {fact['object']}")
        return {"sentence": text, "claim": text, "citations": [], "chunk_ids": chunk_ids, "cited": bool(chunk_ids),
                "label": "unsupported" if problems or not used else "supported",
                "reason": "; ".join(dict.fromkeys(problems)) if problems else
                ("place checked in the subsidiary list" if asks_place else
                 "subsidiary found in the parent's own Exhibit 21 list"),
                "numbers_grounded": None, "entailment": None, "contradiction": None, "evidence": ""}

    def cite_claims(self, claims, context):
        """
        Give every claim of a computed answer passage-level citations [n] into 'context' (passages are added
        when missing) and return (claims, answer text rebuilt from the cited sentences).
        """
        position = {item["chunk_id"]: number for number, item in enumerate(context, start=1)}
        for claim in claims:
            for chunk_id in claim.get("chunk_ids", []):
                if chunk_id not in position:
                    context.append(self.retriever.describe(chunk_id, 1.0))
                    position[chunk_id] = len(context)
            claim["citations"] = sorted({position[c] for c in claim.get("chunk_ids", [])})
            claim["sentence"] = claim["claim"] + (" " + "".join(f"[{n}]" for n in claim["citations"])
                                                  if claim["citations"] else "")
        return claims, " ".join(claim["sentence"] for claim in claims)

    @staticmethod
    def summarise_computed(claims):
        """
        Decision for a computed answer: accept / accept_filtered as for generated answers, otherwise abstain.
        An answer made only of system-computed sentences (counts, method notes) stays visible but is marked
        computed_only: it is computed, not verified against documents.
        """
        verification = verifier.summarise(claims)
        factual = [c for c in claims if c["label"] != "abstention"]
        if not factual and claims:
            verification.update(decision="accept", computed_only=True)
        elif verification["decision"] == "retrieve_more":
            verification["decision"] = "abstain"
        return verification

    # ------------------------------------------------------------------ main entry
    def investigate(self, question, strategy="adaptive", generate_answer=True):
        timings = {}
        started = time.perf_counter()
        # Rephrased questions ("profits in FY24") are mapped onto the filing vocabulary
        # ("net income in fiscal 2024") so analysis, retrieval and the fact table understand them.
        # The generator also gets the official terms, so its answer uses the vocabulary the
        # verifier checks against (otherwise correct answers such as 'AMD bought Mipsology' fail
        # verification). The router ignores them (user_wording).
        question = normalise_query(question)
        intent = self.retriever.predict_intent(question)
        timings["intent"] = time.perf_counter() - started
        if generate_answer and strategy == "adaptive":
            dataset_result = self.answer_from_fact_table(question, intent, started)
            if dataset_result is not None:
                return dataset_result
            relation_result = self.answer_from_relations(question, intent, started)
            if relation_result is not None:
                return relation_result

        # 1) Decomposition and 2) one retrieval operation per sub-question
        step = time.perf_counter()
        sub_questions = self.plan_sub_questions(question, intent)
        evidence, origin, priority = self.gather_evidence(question, sub_questions, strategy)
        timings["retrieval"] = time.perf_counter() - step

        # 3) Facts and relations, 4) contradictions, inferences and missing information
        step = time.perf_counter()
        findings = self.analyse_evidence(question, intent, sub_questions, evidence)
        timings["analysis"] = time.perf_counter() - step

        result = {
            "question": question, "intent": intent, "strategy": strategy, "sub_questions": sub_questions,
            "evidence": evidence, "facts": findings["relevant_facts"], "graph_facts": findings["graph_facts"],
            "contradictions": findings["contradiction_report"], "inferences": findings["inferences"],
            "missing": findings["missing"],
        }
        if not generate_answer:
            result["timings"] = {k: round(v, 3) for k, v in timings.items()}
            return result

        # 5) Generation and verification loop
        step = time.perf_counter()
        context, answer, generation_stats = self.write_answer(question, evidence, origin, len(sub_questions),
                                                              priority, findings)
        timings["generation"] = time.perf_counter() - step

        step = time.perf_counter()
        # Premises for verification: the computed inferences and the structured facts
        # (both were extracted from retrieved passages, so they are evidence-based)
        premises, verdict = self.verification_inputs(question, findings)
        verification = self.check_answer(answer, context, premises, verdict, findings)
        rounds = 1
        if verification and verification["decision"] == "retrieve_more":
            added = self.add_evidence_for_unsupported_claims(verification, evidence, origin, len(sub_questions))
            if added:
                context, answer, generation_stats = self.write_answer(question, evidence, origin,
                                                                      len(sub_questions) + 1, priority, findings)
                # The second answer is verified against the facts, conflicts and computed inferences of
                # ALL passages, including the ones added in this round (the prompt stays as before).
                round_two = self.analyse_evidence(question, intent, sub_questions, evidence)
                premises, verdict = self.verification_inputs(question, round_two)
                verification = self.check_answer(answer, context, premises, verdict, round_two)
                rounds = 2
            if verification["decision"] not in ("accept", "accept_filtered"):
                verification["decision"] = "abstain"
        self.apply_decline_rules(verification, findings["analysis"])
        if verification is not None and getattr(self, "align_citations", True):
            # every shown claim cites the passage that supports it on its own (or is marked otherwise)
            before = [claim["sentence"] for claim in verification["claims"]]
            verifier.align_citations(verification, context)
            answer = verifier.rewrite_citations(answer, verification, before)
        status = verifier.verification_status(verification, conflicts=self.has_conflicts(findings))
        if verification is not None:
            verification["status"] = status
        timings["verification"] = time.perf_counter() - step
        timings["total"] = time.perf_counter() - started

        result.update({
            "answer": answer, "context": context, "verification": verification, "rounds": rounds,
            "verification_status": status,
            "final_answer": self.compose_final_answer(question, answer, verification, evidence, findings),
            "generation": generation_stats, "timings": {k: round(v, 3) for k, v in timings.items()},
        })
        return result

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def has_conflicts(findings):
        """True if the evidence analysis found a genuine contradiction (numeric or qualitative)."""
        report = findings["contradiction_report"]
        return bool(report["genuine_contradictions"] or report.get("qualitative", {}).get("genuine"))

    def plan_sub_questions(self, question, intent):
        """Split a multi-hop question into sub-questions; any other question is its own single sub-question."""
        if self.use_decomposition and intent == "multi_hop":
            return decomposer.decompose(question)
        return [{"question": question, "ticker": None, "year": None, "source_filter": None}]

    def gather_evidence(self, question, sub_questions, strategy):
        """
        One retrieval operation per sub-question, plus the structured fact passages.
        Returns (evidence, origin, priority): the passages without duplicates, the number of the sub-question
        that found each passage (chunk_id -> number), and the chunk ids that must come first in the context.
        Each sub-question dict also records its retrieval info and result ids.
        """
        evidence, origin = [], {}
        for number, sub in enumerate(sub_questions):
            results, info = self.retrieve_for(sub, strategy)
            sub["retrieval"] = info
            sub["results"] = [r["chunk_id"] for r in results]
            for result in results:
                if result["chunk_id"] not in origin:
                    origin[result["chunk_id"]] = number
                    evidence.append(result)
        structured = self.structured_evidence(question)
        for item in structured:
            if item["chunk_id"] not in origin:
                origin[item["chunk_id"]] = 0
                evidence.append(item)
        priority = [item["chunk_id"] for item in structured]
        return evidence, origin, priority

    def analyse_evidence(self, question, intent, sub_questions, evidence):
        """Facts, relations, contradictions, computed inferences and missing information for the evidence."""
        all_facts = []
        for item in evidence:
            all_facts += fact_tools.extract_facts(item)
        asked_metrics = metrics_in(question)
        relevant_facts = [f for f in all_facts if not asked_metrics or f["metric"] in asked_metrics]
        analysis = query_analysis.analyse(question)
        # Relations are shown only for questions about people or companies; for other questions they add noise
        graph_facts = self.retriever.graph_facts(question) if (
            intent == "relationship" or analysis["has_relation_words"]) else []
        contradiction_report = contradictions.analyse_facts(relevant_facts)
        contradiction_report["qualitative"] = self.qualitative_analysis(question, evidence)
        inferences = self.compute_inferences(relevant_facts, question)
        missing = self.find_missing(question, sub_questions, relevant_facts, evidence, asked_metrics)
        return {"relevant_facts": relevant_facts, "asked_metrics": asked_metrics, "analysis": analysis,
                "graph_facts": graph_facts, "contradiction_report": contradiction_report,
                "inferences": inferences, "missing": missing}

    def qualitative_analysis(self, question, evidence):
        """
        Text-only contradictions (requirement E): sentences of the evidence that carry no extracted figure are
        compared across documents with contradictions.analyse_statements (relevance to the question, same
        subject, NLI). Figures are left to the numeric analysis. Returns its report ({"skipped": reason} when
        no sentence embedder is available).
        """
        from finvest.nlp.relations import split_sentences
        embedder = getattr(getattr(self.retriever, "kb", None), "embedder", None)
        if embedder is None:
            return {"skipped": "no sentence embedder", "genuine": []}
        statements = []
        for item in evidence:
            for sentence in split_sentences(item.get("text", "")):
                words = len(sentence.split())
                if not 6 <= words <= 60 or "|" in sentence:
                    continue
                if fact_tools.extract_facts({**item, "text": sentence}):
                    continue   # a figure: compared by the numeric contradiction analysis
                statements.append({"sentence": sentence, "ticker": item.get("ticker"),
                                   "file_name": item.get("file_name"), "document_date": item.get("document_date"),
                                   "fiscal_year": item.get("fiscal_year"), "chunk_id": item.get("chunk_id")})
        try:
            return contradictions.analyse_statements(statements, embedder, question=question)
        except Exception as error:   # the answer must not fail because of the optional text analysis
            return {"skipped": f"error: {error}", "genuine": []}

    def write_answer(self, question, evidence, origin, number_of_groups, priority, findings):
        """Select the context passages and let the generator write an answer. Returns (context, answer, stats)."""
        context = self.select_context(evidence, origin, number_of_groups, priority)
        facts_text = self.facts_for_prompt(findings["relevant_facts"], findings["inferences"], context,
                                           findings["graph_facts"])
        facts_text += self.conflicts_for_prompt(findings["contradiction_report"])
        answer, generation_stats = generator.generate(question, context, facts_text, self.generator_model)
        return context, answer, generation_stats

    def verification_inputs(self, question, findings):
        """Premises (computed inferences and structured fact sentences) and the system verdict."""
        premises = [inference["text"] for inference in findings["inferences"]]
        premises += [fact["sentence"] for fact in findings["relevant_facts"]][:30]
        verdict = self.system_verdict(question, findings["contradiction_report"], findings["relevant_facts"])
        return premises, verdict

    def check_answer(self, answer, context, premises, verdict, findings):
        """Verify every claim of the answer, then apply the system's own checks (None if verification is off)."""
        verification = verifier.verify_answer(answer, context, premises) if self.use_verification else None
        verification = verifier.apply_system_verdict(verification, verdict)
        verification = verifier.apply_conflict_check(verification,
                                                     findings["contradiction_report"]["genuine_contradictions"])
        verification = self.check_insufficiency_claims(verification, findings["relevant_facts"],
                                                       findings["analysis"], findings["asked_metrics"])
        return self.check_superlative_claims(verification, findings["analysis"])

    def check_superlative_claims(self, verification, analysis):
        """
        "Walmart had the highest revenue" is not proven by Walmart's revenue figure alone. A claim
        that names one company as highest / lowest for a metric (or a margin) and a fiscal year is
        compared with the ranking computed from the annual SEC figures of the companies in question
        (all eight if none is named); a claim that disagrees is marked contradicted.
        """
        if verification is None or len(analysis["companies"]) == 1:
            return verification   # "Target's lowest year" ranks years of one company, not companies
        from finvest.investigation.fact_table import (HIGHEST_WORDS, LOWEST_WORDS, METRIC_WORDS, RATIO_WORDS,
                                                      SHORT)
        changed = False
        for claim in verification["claims"]:
            text, lowered = claim["claim"], claim["claim"].lower()
            highest, lowest = HIGHEST_WORDS.search(text), LOWEST_WORDS.search(text)
            if claim["label"] == "abstention" or bool(highest) == bool(lowest):
                continue
            named = list(dict.fromkeys(query_analysis.find_companies(text)))
            years = query_analysis.find_years(text) or analysis["years"]
            if len(named) != 1 or len(years) != 1:
                continue
            ratio = next((name for name in RATIO_WORDS if name in lowered), None)
            metric = None if ratio else next((m for word, m in METRIC_WORDS.items()
                                              if re.search(rf"\b{re.escape(word)}\b", lowered)), None)
            companies = ([t for t in analysis["companies"] if t != named[0]] + named
                         if len(analysis["companies"]) > 1 else list(SHORT))
            if ratio:
                ranking = [t for t, *_ in self.fact_table.ratio_rows(ratio, years[0], companies)]
            elif metric:
                rows = [self.fact_table.lookup(t, metric, years[0]) for t in companies]
                ranking = [r["ticker"] for r in sorted((r for r in rows if r), key=lambda r: r["value"], reverse=True)]
            else:
                continue
            if len(ranking) < 2 or named[0] not in ranking:
                continue
            expected = ranking[0] if highest else ranking[-1]
            if expected != named[0]:
                claim["label"] = "contradicted"
                claim["reason"] = (f"the SEC figures rank {SHORT[expected]}, not {SHORT[named[0]]}, "
                                   f"{'highest' if highest else 'lowest'} for fiscal {years[0]}")
                changed = True
        return verifier.summarise(verification["claims"]) if changed else verification

    def add_evidence_for_unsupported_claims(self, verification, evidence, origin, number_of_groups):
        """
        Additional retrieval: the unsupported claims are used as new queries. New passages are added to
        'evidence' and 'origin' (in place). Returns the passages found (an empty list means nothing new).
        """
        extra = []
        for claim in verification["claims"]:
            if claim["label"] in ("unsupported", "contradicted"):
                found, _ = self.retriever.retrieve(claim["claim"], "hybrid", 3)
                extra += [item for item in found if item["chunk_id"] not in origin]
        for item in extra:
            if item["chunk_id"] not in origin:
                origin[item["chunk_id"]] = number_of_groups
                evidence.append(item)
        return extra

    def apply_decline_rules(self, verification, analysis):
        """Questions only about companies or years outside the corpus, or about an unnamed company, are declined."""
        out_of_scope = self.out_of_scope_reason(analysis)
        if verification is not None and out_of_scope:
            verification["decision"] = "abstain"
            verification["out_of_scope"] = out_of_scope
        ambiguity = analysis.get("ambiguity", {})
        if verification is not None and ambiguity.get("described_company"):
            verification["decision"] = "abstain"
            verification["ambiguous"] = ambiguity["described_company"]["phrase"]

    def compose_final_answer(self, question, answer, verification, evidence, findings):
        """The text shown to the user: the verified answer (or an explained abstention) and the notes."""
        if verification and verification.get("ambiguous"):
            text = "I cannot answer this question as asked."
        else:
            text = (self.final_answer(answer, verification, evidence, findings["missing"])
                    + self.conflict_summary(question, findings["contradiction_report"]))
        return text + self.coverage_note(findings["analysis"]) + self.ambiguity_note(findings["analysis"])
    def structured_evidence(self, question, max_items=6):
        """
        Structured retrieval: for questions naming companies, a financial metric and fiscal years,
        the annual XBRL fact passage of every (company, year) pair is added to the evidence and placed first in the
        context. Top-k text retrieval alone returned only some of the years of a multi-year question.
        Selection uses company, metric AND fiscal year - never company and metric alone.
        """
        analysis = query_analysis.analyse(question)
        metrics, companies, years = metrics_in(question), analysis["companies"], analysis["years"]
        if not (metrics and companies and years) or analysis["quarters"] or len(companies) * len(years) > max_items:
            return []
        items, seen = [], set()
        for ticker in companies:
            for year in years:
                for metric in metrics:
                    row = next((r for r in self.fact_table.rows if r["ticker"] == ticker and r["metric"] == metric
                                and r["fiscal_year"] == year and r.get("period_type") == "full_year"), None)
                    if row and row.get("chunk_id") and row["chunk_id"] not in seen:
                        seen.add(row["chunk_id"])
                        items.append(self.retriever.describe(row["chunk_id"], 1.0))
        return items

    def select_context(self, evidence, origin, number_of_groups, priority=()):
        """Structured fact passages first, then round-robin over sub-questions so every sub-question contributes."""
        by_id = {item["chunk_id"]: item for item in evidence}
        context = [by_id[cid] for cid in priority if cid in by_id][:self.max_context]
        taken = {item["chunk_id"] for item in context}
        groups = [[item for item in evidence if origin[item["chunk_id"]] == g and item["chunk_id"] not in taken]
                  for g in range(number_of_groups)]
        while len(context) < self.max_context and any(groups):
            for group in groups:
                if group and len(context) < self.max_context:
                    context.append(group.pop(0))
        return context

    @staticmethod
    def facts_for_prompt(facts, inferences, context, graph_facts):
        position = {item["chunk_id"]: number for number, item in enumerate(context, start=1)}
        lines = []
        for fact in facts:
            if fact["chunk_id"] in position:
                lines.append(f"- {fact['ticker']} {fact['metric'].replace('_', ' ')} {fact_tools.describe_period(fact)} "
                             f"({fact['basis']}): {fact_tools.format_value(fact['value'], fact['unit'])} [{position[fact['chunk_id']]}]")
        for inference in inferences:
            lines.append(f"- computed: {inference['text']}")
        for fact in graph_facts[:8]:
            lines.append(f"- relation: {fact['subject']} {fact['relation']} {fact['object']} {fact['detail']}".rstrip())
        return "\n".join(lines[:25])

    @staticmethod
    def system_verdict(question, report, facts):
        """
        The system's own answer to a yes/no-style question, used to check conclusion sentences:
          consistency questions -> from the contradiction analysis
          claims about a trend  -> from year-to-year changes of the annual SEC figures
        Returns "negative", "positive" or None (no verdict possible).
        """
        import re
        lowered = question.lower()
        if decomposer.CONSISTENCY_WORDS.search(question):
            if report["genuine_contradictions"]:
                return "negative"
            if report["consistent"]:
                return "positive"
            return None
        magnitude = Investigator.magnitude_verdict(question, facts)
        if magnitude is not None:
            return magnitude
        up = re.search(r"\b(increas\w*|grew|grow\w*|rose|improv\w*|higher)\b", lowered)
        down = re.search(r"\b(decreas\w*|declin\w*|fell|drop\w*|lower|worsen\w*)\b", lowered)
        if not (re.search(r"\b(verify|claim|true|is it|did)\b", lowered) and (up or down)):
            return None
        analysis = query_analysis.analyse(question)
        years = analysis["years"]
        annual = {}
        for fact in facts:
            if fact["doc_type"] == "financial_facts" and not fact.get("segment") and fact["ticker"] in analysis["companies"]:
                annual.setdefault((fact["ticker"], fact["fiscal_year"]), fact["value"])
        if not annual or len(years) < 2:
            return None
        verdicts = []
        for ticker in analysis["companies"]:
            series = [annual.get((ticker, year)) for year in range(min(years), max(years) + 1)]
            if None in series:
                return None
            changes = [b - a for a, b in zip(series, series[1:])]
            if not re.search(r"\b(every|each)\b", lowered):
                changes = [series[-1] - series[0]]
            good = all(c > 0 for c in changes) if up else all(c < 0 for c in changes)
            verdicts.append(good)
        return "positive" if all(verdicts) else "negative"

    @staticmethod
    def magnitude_verdict(question, facts):
        """
        Claims about the SIZE of a change ("more than doubled", "fell by more than 20%") or a threshold
        ("exceeded $250 billion") are checked against the annual SEC figures. Returns "positive" (claim true),
        "negative" (claim false) or None (no such claim, or the figures are missing).
        """
        import re
        lowered = question.lower()
        if not re.search(r"\b(verify|claim|true|is it|did|whether|correct)\b", lowered):
            return None
        analysis = query_analysis.analyse(question)
        if len(analysis["companies"]) != 1:
            return None
        ticker, years = analysis["companies"][0], analysis["years"]
        metrics = metrics_in(question)
        annual = {}
        for fact in facts:
            if fact["doc_type"] == "financial_facts" and not fact.get("segment") and fact["ticker"] == ticker and fact.get("period_type") == "full_year" \
                    and (not metrics or fact["metric"] in metrics):
                annual.setdefault(fact["fiscal_year"], fact["value"])
        multiple = re.search(r"\b(more than |at least |over |nearly |almost )?(doubled|tripled|quadrupled|halved)\b",
                             lowered)
        if multiple and len(years) >= 2 and annual.get(min(years)) and annual.get(max(years)) is not None:
            old, new = annual[min(years)], annual[max(years)]
            if old <= 0:
                return None
            factor = {"doubled": 2.0, "tripled": 3.0, "quadrupled": 4.0, "halved": 0.5}[multiple.group(2)]
            ratio = new / old
            if multiple.group(2) == "halved":
                return "positive" if ratio <= factor * 1.02 else "negative"
            qualifier = (multiple.group(1) or "").strip()
            needed = factor if qualifier in ("more than", "over", "at least") else factor * 0.98
            if qualifier in ("nearly", "almost"):
                return "positive" if factor * 0.9 <= ratio < factor else "negative"
            return "positive" if ratio >= needed else "negative"
        threshold = re.search(r"\b(exceed\w*|surpass\w*|top\w*|above|over|more than|below|under|less than)\s+\$\s?(\d+(?:\.\d+)?)\s*(billion|million)", lowered)
        if threshold and years and annual.get(max(years)) is not None:
            limit = float(threshold.group(2)) * (1e9 if threshold.group(3) == "billion" else 1e6)
            value = annual[max(years)]
            above = threshold.group(1).startswith(("exceed", "surpass", "top", "above", "over", "more"))
            return "positive" if (value > limit) == above else "negative"
        return None

    @staticmethod
    def out_of_scope_reason(analysis):
        """A reason to decline if the question is only about companies or years the corpus does not cover."""
        reasons = []
        if analysis["unknown_companies"] and not analysis["companies"]:
            reasons.append(f"{', '.join(analysis['unknown_companies'])} not covered")
        if analysis["years"] and all(year > 2025 or year < 2020 for year in analysis["years"]):
            reasons.append(f"year(s) {', '.join(map(str, analysis['years']))} outside the corpus")
        return "; ".join(reasons)

    @staticmethod
    def ambiguity_note(analysis):
        """Say which reading of an ambiguous question was used, or ask for the missing detail."""
        ambiguity, notes = analysis.get("ambiguity", {}), []
        described = ambiguity.get("described_company")
        if described:
            names = ", ".join(SHORT_NAMES.get(t, t) for t in described["candidates"])
            notes.append(f"The question does not name the company: \"{described['phrase']}\" could refer to several companies "
                         f"in the corpus ({names}), and the corpus does not record headquarters. Please name the company.")
        if ambiguity.get("relative_time"):
            notes.append(f"\"{ambiguity['relative_time']}\" has no fixed date in the corpus (filings 2021-2024); figures "
                         "refer to the fiscal years named in the answer, not to a period relative to today.")
        return ("\n\nAmbiguity note: " + " ".join(notes)) if notes else ""

    @staticmethod
    def coverage_note(analysis):
        """Tell the user explicitly about companies or years that the corpus does not contain."""
        notes = []
        if analysis["unknown_companies"]:
            notes.append(f"{', '.join(analysis['unknown_companies'])} is not in the corpus (covered: Apple, Microsoft, "
                         f"NVIDIA, AMD, Intel, Qualcomm, Walmart, Target), so no statement about it can be made.")
        outside = [y for y in analysis["years"] if y > 2025 or y < 2020]
        if outside:
            notes.append(f"The corpus covers filings from 2021 to 2024 (fiscal years up to 2025); "
                         f"{', '.join(map(str, outside))} is not covered.")
        return ("\n\nCoverage note: " + " ".join(notes)) if notes else ""

    @staticmethod
    def conflicts_for_prompt(report):
        lines = []
        for pair in report["genuine_contradictions"][:4]:
            a, b = pair["fact_a"], pair["fact_b"]
            lines.append(f"- CONFLICT: {a['file_name']} says {fact_tools.format_value(a['value'], a['unit'])} but "
                         f"{b['file_name']} says {fact_tools.format_value(b['value'], b['unit'])} "
                         f"({a['ticker']} {a['metric'].replace('_', ' ')} {fact_tools.describe_period(a)}).")
        for pair in report["explained_differences"][:3]:
            if pair["category"] != "period_difference":
                lines.append(f"- NOT a contradiction ({pair['category'].replace('_', ' ')}): {pair['explanation']}.")
        return ("\n" + "\n".join(lines)) if lines else ""

    @staticmethod
    def compute_inferences(facts, question):
        """
        Numbers that no single document states, computed from two facts:
        differences between companies and changes between years. These are
        INFERENCES and are shown as such, with both sources.
        """
        # Only the annual SEC XBRL facts are used: their period and scope are exact. Press-release
        # sentences can contain quarterly or segment figures whose period is only inferred, which
        # would produce wrong growth rates.
        official = [f for f in facts if f["doc_type"] == "financial_facts" and f["fiscal_year"]
                    and f["period_type"] == "full_year" and not f.get("segment")]
        best = {}
        for fact in official:
            best.setdefault((fact["ticker"], fact["metric"], fact["fiscal_year"]), fact)
        inferences = []
        keys = sorted(best)
        for i, key_a in enumerate(keys):
            for key_b in keys[i + 1:]:
                a, b = best[key_a], best[key_b]
                if a["metric"] != b["metric"] or a["unit"] != b["unit"]:
                    continue
                if a["ticker"] == b["ticker"] and a["fiscal_year"] != b["fiscal_year"] and a["value"]:
                    old, new = (a, b) if a["fiscal_year"] < b["fiscal_year"] else (b, a)
                    name = new["metric"].replace("_", " ")
                    if new["unit"] == "USD/share" and contradictions.split_between(
                            new["ticker"], old.get("document_date"), new.get("document_date")):
                        # A stock split between the two filings puts the per-share values on
                        # different bases; a percentage change would be an artefact (e.g. NVIDIA -44 %).
                        text = (f"{new['ticker']} {name}: fiscal {old['fiscal_year']} "
                                f"({fact_tools.format_value(old['value'], old['unit'])}) and fiscal {new['fiscal_year']} "
                                f"({fact_tools.format_value(new['value'], new['unit'])}) are not directly comparable: "
                                f"a stock split took effect between the two filings.")
                    elif (old["value"] > 0) != (new["value"] > 0):
                        # A percentage across a sign change (profit -> loss) is meaningless (e.g. "-12657 %")
                        direction = "turned from a profit to a loss" if new["value"] < 0 else "turned from a loss to a profit"
                        text = (f"{new['ticker']} {name} {direction}: {fact_tools.format_value(old['value'], old['unit'])} "
                                f"in fiscal {old['fiscal_year']} vs {fact_tools.format_value(new['value'], new['unit'])} "
                                f"in fiscal {new['fiscal_year']}.")
                    else:
                        change = (new["value"] - old["value"]) / abs(old["value"]) * 100
                        text = (f"{new['ticker']} {name} changed by {change:+.1f}% from fiscal "
                                f"{old['fiscal_year']} ({fact_tools.format_value(old['value'], old['unit'])}) to fiscal "
                                f"{new['fiscal_year']} ({fact_tools.format_value(new['value'], new['unit'])}).")
                elif a["ticker"] != b["ticker"] and a["fiscal_year"] == b["fiscal_year"]:
                    high, low = (a, b) if a["value"] >= b["value"] else (b, a)
                    difference = fact_tools.format_value(high["value"] - low["value"], high["unit"])
                    text = (f"In fiscal {a['fiscal_year']}, {high['ticker']} {high['metric'].replace('_', ' ')} "
                            f"({fact_tools.format_value(high['value'], high['unit'])}) was higher than {low['ticker']}'s "
                            f"({fact_tools.format_value(low['value'], low['unit'])}) by {difference}.")
                else:
                    continue
                inferences.append({"text": text, "sources": [a["file_name"], b["file_name"]],
                                   "chunk_ids": [a["chunk_id"], b["chunk_id"]]})
        return inferences[:12]

    @staticmethod
    def find_missing(question, sub_questions, facts, evidence, asked_metrics):
        missing = []
        if not evidence:
            return ["No relevant evidence was retrieved."]
        for sub in sub_questions:
            if not sub.get("ticker") or not asked_metrics:
                continue
            for metric in asked_metrics:
                matching = [f for f in facts if f["ticker"] == sub["ticker"] and f["metric"] == metric
                            and (sub.get("year") is None or f["fiscal_year"] == sub["year"])]
                if sub.get("source_filter") == "analyst_note":
                    matching = [f for f in matching if f["doc_type"] == "analyst_note"]
                if not matching:
                    period = f" for fiscal {sub['year']}" if sub.get("year") else ""
                    source = " in analyst notes" if sub.get("source_filter") == "analyst_note" else ""
                    missing.append(f"No {metric.replace('_', ' ')} figure for {sub['ticker']}{period} was found{source}.")
        analysis = query_analysis.analyse(question)
        for year in analysis["years"]:
            if year > 2025 or year < 2020:
                missing.append(f"The corpus covers filings from 2021 to 2024 (fiscal years up to 2025); {year} is outside it.")
        for name in analysis["unknown_companies"]:
            missing.append(f"{name} is not part of the corpus (8 companies covered).")
        return sorted(set(missing))

    @staticmethod
    def check_insufficiency_claims(verification, facts, analysis, asked_metrics):
        """
        A generated sentence such as "The evidence does not contain enough information about Qualcomm's
        fiscal year ended September 2022" is compared with the extracted annual facts:
        if a fact for the company, metric and fiscal year it names IS in the evidence, the sentence is false
        ("contradicted"). Statements about quarters are left alone (annual facts cannot refute them).
        """
        if not verification:
            return verification
        results = []
        for claim in verification["claims"]:
            text = claim["claim"]
            if claim["label"] == "abstention" and not query_analysis.find_quarters(text) \
                    and not re.search(r"\bquarter\w*|three months|interim", text, re.I):
                companies = query_analysis.find_companies(text) or analysis["companies"]
                periods = query_analysis.resolve_periods(text, companies)
                years = sorted({p["fiscal_year"] for p in periods} | set(query_analysis.find_years(query_analysis.PERIOD_END_PATTERN.sub(" ", text)))) \
                    or analysis["years"]
                metrics = metrics_in(text) or asked_metrics
                found = [f for f in facts if f["ticker"] in companies and f["metric"] in metrics
                         and f["fiscal_year"] in years
                         and f["doc_type"] == "financial_facts" and f["period_type"] == "full_year"]
                if companies and metrics and years and found:
                    claim = {**claim, "label": "contradicted",
                             "reason": "the evidence does contain " + "; ".join(
                                 f"{f['ticker']} {f['metric'].replace('_', ' ')} fiscal {f['fiscal_year']}" for f in found[:3])}
            results.append(claim)
        return verifier.summarise(results)

    @staticmethod
    def conflict_summary(question, report):
        """
        For consistency questions, add the contradiction module's own findings
        (system-generated from the extracted facts, so fully grounded) to the answer.
        """
        if not decomposer.CONSISTENCY_WORDS.search(question):
            return ""
        lines = []
        for pair in report["genuine_contradictions"][:3]:
            a, b = pair["fact_a"], pair["fact_b"]
            lines.append(f"CONFLICT ({a['ticker']} {a['metric'].replace('_', ' ')}, {fact_tools.describe_period(a)}): "
                         f"{a['file_name']} reports {fact_tools.format_value(a['value'], a['unit'])}, "
                         f"{b['file_name']} reports {fact_tools.format_value(b['value'], b['unit'])}.")
        for pair in report["explained_differences"]:
            if pair["category"] in ("scope_difference", "terminology_difference") and len(lines) < 5:
                lines.append(f"NOT a contradiction ({pair['category'].replace('_', ' ')}): {pair['explanation']} "
                             f"({pair['fact_a']['file_name']} vs {pair['fact_b']['file_name']}).")
        if not report["genuine_contradictions"]:
            for pair in report["consistent"][:2]:
                a, b = pair["fact_a"], pair["fact_b"]
                lines.append(f"Consistent: {a['file_name']} and {b['file_name']} both report "
                             f"{fact_tools.format_value(a['value'], a['unit'])} for {a['ticker']} "
                             f"{a['metric'].replace('_', ' ')} ({fact_tools.describe_period(a)}).")
        if not lines:
            return "\n\nContradiction analysis: no comparable figures were found in the retrieved evidence."
        return "\n\nContradiction analysis (system-generated from extracted facts):\n" + "\n".join(lines)

    @staticmethod
    def final_answer(answer, verification, evidence=None, missing=None):
        if verification is not None and verification.get("out_of_scope"):
            return f"I cannot answer this question from the corpus: {verification['out_of_scope']}."
        if verification is None or verification["decision"] == "accept":
            return answer
        if verification["decision"] == "accept_filtered":
            kept = [c["sentence"] for c in verification["claims"] if c["label"] in ("supported", "abstention")]
            removed = sum(1 for c in verification["claims"] if c["label"] not in ("supported", "abstention"))
            return " ".join(kept) + f" (Note: {removed} unverified sentence(s) removed from the generated answer.)"
        supported = [c["sentence"] for c in verification["claims"] if c["label"] == "supported"]
        message = "I cannot fully answer this question from the available evidence (verification failed)."
        if supported:
            message += " Verified statements: " + " ".join(supported)
        # Explain the abstention: what was found, what is missing and why the answer was not accepted
        rejected = [c for c in verification["claims"] if c["label"] in ("unsupported", "contradicted")]
        if rejected:
            reasons = sorted({c.get("reason") or c["label"] for c in rejected})
            message += f" Why: {len(rejected)} generated statement(s) could not be verified ({'; '.join(reasons)})."
        files = list(dict.fromkeys(item["file_name"] for item in (evidence or []) if item.get("file_name")))
        if files:
            message += " Evidence consulted: " + ", ".join(files[:4]) + ("." if len(files) <= 4 else f" and {len(files) - 4} more.")
        if missing:
            message += " Missing: " + " ".join(missing[:3])
        return message
