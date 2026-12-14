"""
The five retrieval approaches and the adaptive router (requirement B).

    bm25      lexical, from scratch                     -> exact terminology
    dense     sentence embeddings + FAISS               -> paraphrases, meaning
    hybrid    Reciprocal Rank Fusion of bm25 and dense  -> robust default
    temporal  hybrid restricted to the asked period      -> "in fiscal 2023"
    graph     entity-relationship graph + its evidence  -> "who is the CEO of ..."
    adaptive  picks / weights the above from the query intent (the router)

Reciprocal Rank Fusion (Cormack et al., 2009)
    RRF(d) = sum over rankers r of  w_r / (k + rank_r(d))
Only ranks are used, so BM25 scores (unbounded) and cosine scores (-1..1) can
be combined without any score normalisation. k = 60 damps the influence of
the very first ranks; w_r lets the router favour one ranker.
"""

import re
from collections import defaultdict

from finvest import config
from finvest.nlp.entities import company_aliases
from finvest.retrieval import query_analysis
from finvest.retrieval.normalise import normalise_query, user_wording

STRATEGIES = ["bm25", "dense", "hybrid", "temporal", "graph", "adaptive"]

# Words of subsidiary names that do not identify a subsidiary ("Domestic Subsidiaries")
GENERIC_NAME_WORDS = set("""subsidiary subsidiaries domestic foreign international global holding holdings group company
companies corporation incorporated limited partners partnership services technologies technology systems trust
fund capital finance financial""".split())
# Questions about who owns a company ("Which company owns Mellanox?")
OWNERSHIP_WORDS = re.compile(r"\b(own|owns|owned|owner|parent|subsidiar\w*|belongs?)\b", re.IGNORECASE)

# How the router weights lexical vs semantic evidence for each query intent
INTENT_WEIGHTS = {
    "exact": {"bm25": 0.7, "dense": 0.3},
    "semantic": {"bm25": 0.3, "dense": 0.7},
    "temporal": {"bm25": 0.5, "dense": 0.5},
    "relationship": {"bm25": 0.5, "dense": 0.5},
    "multi_hop": {"bm25": 0.5, "dense": 0.5},
}


def reciprocal_rank_fusion(rankings, weights, k=config.RRF_K):
    """rankings: {name: [(chunk_id, score), ...]} -> [(chunk_id, fused_score)] best first."""
    fused = defaultdict(float)
    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            fused[chunk_id] += weight / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


# Synonyms used for lexical query expansion (BM25 only matches exact tokens)
METRIC_SYNONYMS = {
    "r&d": "research and development",
    "research and development": "r&d",
    "eps": "earnings per share diluted",
    "earnings per share": "eps diluted",
    "net loss": "net income",
    "profit": "net income",
    "sales": "revenue",
    "turnover": "revenue",
}


def expand_query(query):
    """
    Add the official company name for every company mentioned ("AMD" ->
    "Advanced Micro Devices") and synonyms of financial metrics ("R&D" ->
    "research and development"). Only BM25 uses the expansion: it needs the
    exact words, while embeddings already capture synonyms.
    """
    additions = []
    for ticker in query_analysis.find_companies(query):
        additions.append(config.COMPANIES[ticker]["name"])
    lowered = query.lower()
    for word, synonym in METRIC_SYNONYMS.items():
        if word in lowered:
            additions.append(synonym)
    return query + (" " + " ".join(additions) if additions else "")


class Retriever:
    def __init__(self, knowledge_base, intent_classifier=None):
        self.kb = knowledge_base
        self.intent_classifier = intent_classifier
        self._chunk_cache = None

    # ------------------------------------------------------------ helpers
    def chunk_table(self):
        """chunk_id -> chunk row (cached; refreshed after new documents)."""
        if self._chunk_cache is None or len(self._chunk_cache) != self.kb.bm25.num_documents:
            self._chunk_cache = {row["chunk_id"]: row for row in self.kb.database.all_chunks()}
        return self._chunk_cache

    def metadata_filter(self, analysis, use_time=True):
        """Set of chunk ids matching the companies (and periods) in the query, or None for 'no filter'."""
        companies, years = analysis["companies"], analysis["years"]
        if not companies and not (use_time and years):
            return None
        allowed = set()
        for chunk_id, row in self.chunk_table().items():
            if companies and row["ticker"] not in companies:
                continue
            if use_time and years:
                document_year = int(row["document_date"][:4]) if row["document_date"] else None
                # Fiscal years differ from calendar years (e.g. NVIDIA's fiscal 2025
                # ends in January 2025), so accept the fiscal year mentioned in the
                # chunk, or a filing date in that year or early in the next one.
                matches = (row["fiscal_year"] in years or document_year in years
                           or (document_year is not None and document_year - 1 in years))
                if not matches:
                    continue
            allowed.add(chunk_id)
        return allowed

    # ------------------------------------------------------------ single approaches
    def bm25(self, query, top_k, allowed=None):
        return self.kb.bm25.search(expand_query(query), top_k, allowed)

    def dense(self, query, top_k, allowed=None):
        return self.kb.dense.search(self.kb.embedder.encode_query(query), top_k, allowed)

    def hybrid(self, query, top_k, allowed=None, weights=None):
        depth = max(top_k * 4, 20)
        rankings = {"bm25": self.bm25(query, depth, allowed), "dense": self.dense(query, depth, allowed)}
        return reciprocal_rank_fusion(rankings, weights or {"bm25": 0.5, "dense": 0.5})[:top_k]

    def temporal(self, query, top_k, analysis=None, weights=None):
        analysis = analysis or query_analysis.analyse(query)
        allowed = self.metadata_filter(analysis, use_time=True)
        if allowed is not None and not allowed:
            allowed = self.metadata_filter(analysis, use_time=False)  # period not in corpus: relax
        results = self.hybrid(query, top_k, allowed, weights)
        return results

    def graph_facts(self, query, analysis=None, max_facts=15):
        """Relations touching the companies / names in the query, as readable facts."""
        analysis = analysis or query_analysis.analyse(query)
        graph = self.kb.graph
        lowered = query.lower()
        start_nodes = [ticker for ticker in analysis["companies"] if ticker in graph]
        # People or subsidiaries named in the query
        named = []
        for node in graph.nodes:
            if isinstance(node, str) and len(node) > 4 and node.lower() in lowered and node not in start_nodes:
                named.append(node)
        start_nodes += named
        # A subsidiary is often named by one word of its legal name ("Mellanox" for
        # "Mellanox Technologies, Ltd."): only used for ownership questions whose named
        # nodes are not listed subsidiaries themselves, and only for words that occur in
        # the subsidiaries of a single parent company.
        named_subsidiary = any(data["relation"] == "SUBSIDIARY_OF"
                               for node in named for _, _, data in graph.out_edges(node, data=True))
        if not named_subsidiary and OWNERSHIP_WORDS.search(query):
            start_nodes += [node for node in self.subsidiaries_named_by_word(lowered) if node not in start_nodes]
        wanted = None
        if query_analysis.RELATION_WORDS.search(query):
            words = lowered
            if any(w in words for w in ["ceo", "cfo", "chief", "executive", "president", "founder", "chair"]):
                wanted = {"HAS_EXECUTIVE"}
            elif "subsidiar" in words or "incorporated" in words or "owned" in words or "parent" in words:
                wanted = {"SUBSIDIARY_OF", "INCORPORATED_IN"}
            elif "acqui" in words:
                wanted = {"ACQUIRED"}
        facts = []
        for node in start_nodes:
            edges = list(graph.out_edges(node, data=True)) + list(graph.in_edges(node, data=True))
            for subject, obj, data in edges:
                if data["relation"] == "MENTIONS":
                    continue
                if wanted and data["relation"] not in wanted:
                    continue
                fact = {"subject": subject, "relation": data["relation"], "object": obj,
                        "detail": data["detail"], "doc_id": data["doc_id"], "evidence": data["evidence"]}
                if data["relation"] == "HAS_EXECUTIVE":
                    from finvest.nlp.relations import role_scope
                    short = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel",
                             "QCOM": "Qualcomm", "WMT": "Walmart", "TGT": "Target"}.get(subject, str(subject))
                    scope = role_scope(data["evidence"], short)
                    if scope:
                        fact["scope"] = scope
                        fact["detail"] = f"{data['detail']} of {scope} (business unit, not the whole company)"
                facts.append(fact)
        # Most frequently confirmed facts first (the same fact found in many documents)
        counts = defaultdict(int)
        for fact in facts:
            counts[(fact["subject"], fact["relation"], fact["object"])] += 1
        unique, seen = [], set()
        # Facts about a business unit named in the question come first ("led the Walmart U.S. segment")
        def unit_named(fact):
            return bool(fact.get("scope")) and fact["scope"].lower() in lowered
        for fact in sorted(facts,
                           key=lambda f: (not unit_named(f), -counts[(f["subject"], f["relation"], f["object"])])):
            key = (fact["subject"], fact["relation"], fact["object"])
            if key not in seen:
                seen.add(key)
                fact["support_count"] = counts[key]
                unique.append(fact)
        return unique[:max_facts]

    def subsidiaries_named_by_word(self, lowered_query, limit=10):
        """Subsidiary nodes whose distinctive name word appears in the query."""
        graph = self.kb.graph
        cache = getattr(self, "_subsidiary_words", None)
        if cache is None or cache[0] != graph.number_of_edges():
            nodes_by_word, parents_by_word = defaultdict(set), defaultdict(set)
            for subject, obj, data in graph.edges(data=True):
                if data["relation"] != "SUBSIDIARY_OF" or not isinstance(subject, str):
                    continue
                for word in set(re.findall(r"[a-z][a-z0-9-]{3,}", subject.lower())):
                    nodes_by_word[word].add(subject)
                    parents_by_word[word].add(obj)
            company_words = set(company_aliases()) | GENERIC_NAME_WORDS
            for info in config.COMPANIES.values():
                company_words.update(re.findall(r"[a-z]+", info["name"].lower()))
            distinctive = {word: nodes for word, nodes in nodes_by_word.items()
                           if len(parents_by_word[word]) == 1 and word not in company_words}
            self._subsidiary_words = cache = (graph.number_of_edges(), distinctive)
        found = set()
        for word in set(re.findall(r"[a-z][a-z0-9-]{3,}", lowered_query)):
            found.update(cache[1].get(word, ()))
        return sorted(found)[:limit]

    def graph(self, query, top_k, analysis=None):
        """Chunks that contain the evidence of the graph facts, fused with hybrid results."""
        analysis = analysis or query_analysis.analyse(query)
        facts = self.graph_facts(query, analysis)
        graph_ranking = []
        for fact in facts:
            doc_chunks = {cid for cid, row in self.chunk_table().items() if row["doc_id"] == fact["doc_id"]}
            probe = fact["evidence"] or f"{fact['subject']} {fact['object']}"
            for chunk_id, score in self.kb.bm25.search(probe, 1, doc_chunks):
                if chunk_id not in [c for c, _ in graph_ranking]:
                    graph_ranking.append((chunk_id, score))
        allowed = self.metadata_filter(analysis, use_time=False)
        hybrid_ranking = self.hybrid(query, max(top_k * 4, 20), allowed)
        return reciprocal_rank_fusion({"graph": graph_ranking, "hybrid": hybrid_ranking},
                                      {"graph": 0.6, "hybrid": 0.4})[:top_k]

    # ------------------------------------------------------------ the router
    def predict_intent(self, query):
        query = user_wording(query)   # classify the user's words, not the added official terms
        if self.intent_classifier is not None:
            return self.intent_classifier.predict(query)
        return rule_based_intent(query)

    def adaptive(self, query, top_k, intent=None):
        """
        Route the query to the right approach(es):
            exact        -> hybrid weighted towards BM25 (+ company filter)
            semantic     -> hybrid weighted towards dense (+ company filter)
            temporal     -> temporal filter + hybrid
            relationship -> graph + hybrid
            multi_hop    -> handled by the investigator (decomposition); here hybrid + filters
        """
        intent = intent or self.predict_intent(query)
        analysis = query_analysis.analyse(query)
        weights = INTENT_WEIGHTS[intent]
        if intent == "relationship":
            return self.graph(query, top_k, analysis), intent
        if intent == "temporal" or (intent == "multi_hop" and analysis["years"]):
            return self.temporal(query, top_k, analysis, weights), intent
        allowed = self.metadata_filter(analysis, use_time=False)
        return self.hybrid(query, top_k, allowed, weights), intent

    # ------------------------------------------------------------ public API
    def retrieve(self, query, strategy="adaptive", top_k=config.TOP_K):
        """Return (list of result dicts, info dict)."""
        query = normalise_query(query)   # everyday wording -> filing vocabulary
        info = {"strategy": strategy, "normalised_query": query}
        if strategy == "bm25":
            ranking = self.bm25(query, top_k)
        elif strategy == "dense":
            ranking = self.dense(query, top_k)
        elif strategy == "hybrid":
            ranking = self.hybrid(query, top_k)
        elif strategy == "temporal":
            ranking = self.temporal(query, top_k)
        elif strategy == "graph":
            ranking = self.graph(query, top_k)
        elif strategy == "adaptive":
            ranking, intent = self.adaptive(query, top_k)
            info["intent"] = intent
        else:
            raise ValueError(f"Unknown strategy {strategy}; choose from {STRATEGIES}")
        return [self.describe(chunk_id, score) for chunk_id, score in ranking], info

    def describe(self, chunk_id, score):
        row = self.chunk_table().get(chunk_id) or self.kb.database.chunk(chunk_id)
        return {"chunk_id": chunk_id, "score": round(float(score), 4), "text": row["text"],
                "doc_id": row["doc_id"], "file_name": row["file_name"], "ticker": row["ticker"],
                "document_date": row["document_date"], "fiscal_year": row["fiscal_year"],
                "quarter": row["quarter"], "doc_type": row["doc_type"]}


def rule_based_intent(query):
    """Fallback router used before the transformer intent model is trained (and as an ablation)."""
    analysis = query_analysis.analyse(query)
    lowered = query.lower()
    if len(analysis["companies"]) >= 2 or any(w in lowered for w in ["compare", " and how", "both", "contradict",
                                                                     "conflict", "consistent"]):
        return "multi_hop"
    if analysis["has_relation_words"]:
        return "relationship"
    if analysis["years"] or analysis["quarters"]:
        return "temporal"
    if analysis["quoted_terms"] or any(w in lowered for w in ["exhibit", "item 2.02", "eps", "gaap"]):
        return "exact"
    return "semantic"
