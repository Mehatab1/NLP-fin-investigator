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

import time

from finvest.retrieval.normalise import normalise_query
from finvest import config
from finvest.generation import generator, verifier
from finvest.investigation import contradictions, decomposer, facts as fact_tools
from finvest.investigation.fact_table import FactTable, scan_answer
from finvest.investigation import risk_answers
from finvest.retrieval import query_analysis

OFFICIAL_TYPES = {"earnings_release", "financial_facts", "subsidiary_list"}
METRIC_KEYWORDS = {"revenue": "revenue", "sales": "revenue", "net income": "net_income", "net loss": "net_income",
                   "operating income": "operating_income", "eps": "diluted_eps", "earnings per share": "diluted_eps",
                   "r&d": "research_and_development", "research and development": "research_and_development"}


def metrics_in(question):
    lowered = question.lower()
    return sorted({metric for word, metric in METRIC_KEYWORDS.items() if word in lowered})


class Investigator:
    def __init__(self, retriever, generator_model=config.GENERATOR_MODEL, use_decomposition=True,
                 use_verification=True, top_k=config.TOP_K, max_context=config.MAX_CONTEXT_CHUNKS):
        self.retriever = retriever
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
            computed = risk_answers.answer(self.retriever.kb.database, question)
        if computed is None:
            computed = self.fact_table.answer(question)
            mode = "fact_table"
        if computed is None:
            computed = scan_answer(self.fact_table, question)
            mode = "contradiction_scan"
        if computed is None:
            return None
        text, rows = computed
        context, seen = [], set()
        for row in rows:
            if row.get("chunk_id") and row["chunk_id"] not in seen:
                seen.add(row["chunk_id"])
                context.append(self.retriever.describe(row["chunk_id"], 1.0))
        if mode == "fact_table" and context:
            verification = verifier.verify_answer(text, context[:20], [row["sentence"] for row in rows])
            # Sentences without figures (the computed order, fiscal-calendar notes) are produced by code
            claims = []
            for claim in verification["claims"]:
                if claim["label"] != "supported" and not verifier.numbers_in(claim["claim"]):
                    claim = {**claim, "label": "abstention", "reason": "computed by the system (no figures to verify)"}
                claims.append(claim)
            verification = verifier.summarise(claims)
        else:
            # Corpus statistics are computed by code, not generated; they are labelled as such.
            verification = {"claims": [], "supported_ratio": 1.0, "decision": "accept", "system_computed": True}
        if verification["decision"] != "accept":
            verification["decision"] = "abstain"
        analysis = query_analysis.analyse(question)
        report = {"genuine_contradictions": [], "explained_differences": [], "consistent": []}
        return {
            "question": question, "intent": intent, "strategy": mode, "sub_questions": [
                {"question": f"{mode.replace('_', ' ')} over the whole corpus", "retrieval": {"strategy": mode},
                 "results": [c["chunk_id"] for c in context]}],
            "evidence": context, "facts": rows, "graph_facts": [], "contradictions": report, "inferences": [],
            "missing": self.find_missing(question, [], rows, context or [{}], []),
            "answer": text, "context": context[:20], "verification": verification, "rounds": 1,
            "final_answer": self.final_answer(text, verification) + self.coverage_note(analysis),
            "generation": {"prompt_tokens": 0, "new_tokens": 0, "generation_seconds": 0.0, "model": f"{mode} (no LLM)"},
            "timings": {"total": round(time.perf_counter() - started, 3)},
        }

    # ------------------------------------------------------------------ main entry
    def investigate(self, question, strategy="adaptive", generate_answer=True):
        timings = {}
        started = time.perf_counter()
        # Rephrased questions ("profits in FY24") are mapped onto the filing vocabulary
        # ("net income in fiscal 2024") so analysis, retrieval and the fact table understand them.
        # The generator also gets the official terms, so its answer uses the vocabulary the
        # verifier checks against (tested: with the user's words only, correct answers such as
        # 'AMD bought Mipsology' failed verification). The router ignores them (user_wording).
        question = normalise_query(question)
        intent = self.retriever.predict_intent(question)
        timings["intent"] = time.perf_counter() - started
        if generate_answer and strategy == "adaptive":
            dataset_result = self.answer_from_fact_table(question, intent, started)
            if dataset_result is not None:
                return dataset_result

        # 1) Decomposition
        step = time.perf_counter()
        if self.use_decomposition and intent == "multi_hop":
            sub_questions = decomposer.decompose(question)
        else:
            sub_questions = [{"question": question, "ticker": None, "year": None, "source_filter": None}]

        # 2) One retrieval operation per sub-question
        evidence, origin = [], {}
        for number, sub in enumerate(sub_questions):
            results, info = self.retrieve_for(sub, strategy)
            sub["retrieval"] = info
            sub["results"] = [r["chunk_id"] for r in results]
            for result in results:
                if result["chunk_id"] not in origin:
                    origin[result["chunk_id"]] = number
                    evidence.append(result)
        timings["retrieval"] = time.perf_counter() - step

        # 3) Aggregation: structured facts and graph facts
        step = time.perf_counter()
        all_facts = []
        for item in evidence:
            all_facts += fact_tools.extract_facts(item)
        asked_metrics = metrics_in(question)
        relevant_facts = [f for f in all_facts if not asked_metrics or f["metric"] in asked_metrics]
        analysis = query_analysis.analyse(question)
        # Relations are shown only for questions about people or companies (audit: noise otherwise)
        graph_facts = self.retriever.graph_facts(question) if (
            intent == "relationship" or analysis["has_relation_words"]) else []

        # 4) Contradictions, inferences and missing information
        contradiction_report = contradictions.analyse_facts(relevant_facts)
        inferences = self.compute_inferences(relevant_facts, question)
        missing = self.find_missing(question, sub_questions, relevant_facts, evidence, asked_metrics)
        timings["analysis"] = time.perf_counter() - step

        result = {
            "question": question, "intent": intent, "strategy": strategy, "sub_questions": sub_questions,
            "evidence": evidence, "facts": relevant_facts, "graph_facts": graph_facts,
            "contradictions": contradiction_report, "inferences": inferences, "missing": missing,
        }
        if not generate_answer:
            result["timings"] = {k: round(v, 3) for k, v in timings.items()}
            return result

        # 5) Generation and verification loop
        step = time.perf_counter()
        context = self.select_context(evidence, origin, len(sub_questions))
        facts_text = self.facts_for_prompt(relevant_facts, inferences, context, graph_facts)
        facts_text += self.conflicts_for_prompt(contradiction_report)
        answer, generation_stats = generator.generate(question, context, facts_text, self.generator_model)
        timings["generation"] = time.perf_counter() - step

        step = time.perf_counter()
        # Premises for verification: the computed inferences and the structured facts
        # (both were extracted from retrieved passages, so they are evidence-based)
        premises = [inference["text"] for inference in inferences]
        premises += [fact["sentence"] for fact in relevant_facts][:30]
        verdict = self.system_verdict(question, contradiction_report, relevant_facts)
        verification = verifier.verify_answer(answer, context, premises) if self.use_verification else None
        verification = verifier.apply_system_verdict(verification, verdict)
        verification = verifier.apply_conflict_check(verification, contradiction_report["genuine_contradictions"])
        rounds = 1
        if verification and verification["decision"] == "retrieve_more":
            # Additional retrieval: use the unsupported claims as new queries
            extra = []
            for claim in verification["claims"]:
                if claim["label"] in ("unsupported", "contradicted"):
                    found, _ = self.retriever.retrieve(claim["claim"], "hybrid", 3)
                    extra += [item for item in found if item["chunk_id"] not in origin]
            for item in extra:
                if item["chunk_id"] not in origin:
                    origin[item["chunk_id"]] = len(sub_questions)
                    evidence.append(item)
            if extra:
                context = self.select_context(evidence, origin, len(sub_questions) + 1)
                facts_text = self.facts_for_prompt(relevant_facts, inferences, context, graph_facts)
                facts_text += self.conflicts_for_prompt(contradiction_report)
                answer, generation_stats = generator.generate(question, context, facts_text, self.generator_model)
                verification = verifier.verify_answer(answer, context, premises)
                verification = verifier.apply_system_verdict(verification, verdict)
                verification = verifier.apply_conflict_check(verification, contradiction_report["genuine_contradictions"])
                rounds = 2
            if verification["decision"] not in ("accept", "accept_filtered"):
                verification["decision"] = "abstain"
        # Questions only about companies or years outside the corpus are always declined
        out_of_scope = self.out_of_scope_reason(analysis)
        if verification is not None and out_of_scope:
            verification["decision"] = "abstain"
            verification["out_of_scope"] = out_of_scope
        timings["verification"] = time.perf_counter() - step
        timings["total"] = time.perf_counter() - started

        result.update({
            "answer": answer, "context": context, "verification": verification, "rounds": rounds,
            "final_answer": self.final_answer(answer, verification) + self.conflict_summary(question, contradiction_report)
            + self.coverage_note(analysis),
            "generation": generation_stats, "timings": {k: round(v, 3) for k, v in timings.items()},
        })
        return result

    # ------------------------------------------------------------------ helpers
    def select_context(self, evidence, origin, number_of_groups):
        """Round-robin over sub-questions so every sub-question contributes evidence."""
        groups = [[item for item in evidence if origin[item["chunk_id"]] == g] for g in range(number_of_groups)]
        context = []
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
    def out_of_scope_reason(analysis):
        """A reason to decline if the question is only about companies or years the corpus does not cover."""
        reasons = []
        if analysis["unknown_companies"] and not analysis["companies"]:
            reasons.append(f"{', '.join(analysis['unknown_companies'])} not covered")
        if analysis["years"] and all(year > 2025 or year < 2020 for year in analysis["years"]):
            reasons.append(f"year(s) {', '.join(map(str, analysis['years']))} outside the corpus")
        return "; ".join(reasons)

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
        # produced wrong growth rates before the audit fix.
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
                        # Audit RC7: a stock split between the two filings puts the per-share values on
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
    def final_answer(answer, verification):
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
        return message
