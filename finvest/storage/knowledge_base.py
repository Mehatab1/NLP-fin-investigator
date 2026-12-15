"""
The knowledge base ties together everything that is stored about the corpus:

    SQLite database   documents, chunks, entities, relations (metadata)
    BM25 index        lexical retrieval (from scratch)
    FAISS index       dense retrieval
    Entity graph      built from the relations table (NetworkX)

add_document() is the single entry point for new documents. It runs the full
ingestion pipeline for ONE document and updates every index in place, so new
documents can be added at any time without rebuilding (requirement A).

    file -> parse -> clean -> exact duplicate? -> near duplicate? -> metadata
         -> classify -> chunk -> BM25 + embeddings -> entities -> relations
         -> (risk_factors documents) risk-factor segmentation + classification
"""

import time
from pathlib import Path

import networkx as nx

from finvest import config
from finvest.ingestion import deduplication, metadata, parsers, preprocessing
from finvest.nlp import document_classifier
from finvest.retrieval.bm25 import BM25Index
from finvest.retrieval.dense import DenseIndex, Embedder
from finvest.storage.database import Database


class KnowledgeBase:
    def __init__(self, index_dir=config.INDEX_DIR, embedding_model=config.EMBEDDING_MODEL,
                 approximate_index=config.USE_APPROXIMATE_INDEX, chunk_size=config.CHUNK_SIZE_WORDS,
                 chunk_overlap=config.CHUNK_OVERLAP_WORDS, run_nlp=True):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.run_nlp = run_nlp   # experiments may skip NER/relations to save time

        self.database = Database(self.index_dir / "finvest.sqlite")
        self.embedder = Embedder(embedding_model)
        self.minhasher = deduplication.MinHasher(config.MINHASH_PERMUTATIONS)
        self.classifier = document_classifier.load()

        bm25_path = self.index_dir / "bm25.pkl"
        dense_path = self.index_dir / "dense.faiss"
        self.bm25 = BM25Index.load(bm25_path) if bm25_path.exists() else BM25Index(config.BM25_K1, config.BM25_B)
        if dense_path.exists():
            self.dense = DenseIndex.load(dense_path, approximate_index)
        else:
            self.dense = DenseIndex(self.embedder.dimension, approximate_index)
        self._graph = None

    # ------------------------------------------------------------------ ingestion
    def add_document(self, path, hints=None):
        """
        Ingest one file. 'hints' may contain known metadata from the manifest
        (doc_type, ticker, origin, source_url). Returns a summary dictionary.
        """
        started = time.perf_counter()
        hints = hints or {}
        path = Path(path)
        raw_text = parsers.parse_document(path)
        text = preprocessing.preprocess(raw_text)
        if len(text.split()) < 20:
            return {"file": path.name, "status": "skipped_empty"}

        record = {
            "file_name": path.name,
            "file_format": path.suffix.lower().lstrip("."),
            "origin": hints.get("origin", "uploaded"),
            "source_url": hints.get("source_url", ""),
            "sha256": deduplication.exact_fingerprint(text),
        }

        # 1) Exact duplicate: identical normalised text already stored
        original_id = self.database.find_by_hash(record["sha256"])
        if original_id is not None:
            record.update(status="exact_duplicate", duplicate_of=original_id, similarity=1.0, num_chunks=0)
            self.database.insert_document(record)
            return {"file": path.name, "status": "exact_duplicate", "duplicate_of": original_id}

        # 2) Near duplicate: estimated Jaccard similarity above the threshold
        signature = self.minhasher.signature(text)
        record["minhash"] = signature
        similar_id, similarity = deduplication.find_near_duplicate(
            signature, self.database.all_minhashes(), config.NEAR_DUPLICATE_THRESHOLD)
        if similar_id is not None:
            record.update(status="near_duplicate", duplicate_of=similar_id, similarity=similarity, num_chunks=0)
            self.database.insert_document(record)
            return {"file": path.name, "status": "near_duplicate", "duplicate_of": similar_id,
                    "similarity": round(similarity, 3)}

        # 3) Metadata and classification
        meta = metadata.extract_metadata(text, path.name)
        predicted_type = document_classifier.predict(self.classifier, text)
        record.update(
            doc_type=hints.get("doc_type") or predicted_type,
            predicted_type=predicted_type,
            ticker=hints.get("ticker") or meta["ticker"],
            document_date=hints.get("filing_date") or meta["document_date"],
            fiscal_year=meta["primary_fiscal_year"],
            quarters=meta["quarters"],
            status="indexed",
            similarity=similarity,
        )
        doc_id = self.database.insert_document(record)

        # 4) Chunking and indexing
        chunk_rows = self.index_chunks(text, doc_id, meta)

        # 5) Entities and relations
        relation_count = 0
        if self.run_nlp:
            relation_count = self.store_entities_and_relations(text, doc_id, record, chunk_rows)

        # 6) Risk factors of a 10-K Item 1A document (requirement A: incremental, no rebuild)
        risk_status = None
        if self.run_nlp and record["doc_type"] == "risk_factors":
            risk_status = self.store_risks(raw_text, doc_id, record, chunk_rows)

        summary = {"file": path.name, "status": "indexed", "doc_id": doc_id, "doc_type": record["doc_type"],
                   "predicted_type": predicted_type, "ticker": record["ticker"], "chunks": len(chunk_rows),
                   "relations": relation_count, "seconds": round(time.perf_counter() - started, 2)}
        if risk_status is not None:
            summary["risk_factors"] = risk_status
        return summary

    def store_risks(self, raw_text, doc_id, record, chunk_rows):
        """
        Segment, classify and store the risk factors of one risk_factors document. A failure is reported in
        the returned status and leaves every stored risk factor unchanged (Database.insert_risks is atomic);
        the document's chunks stay indexed and searchable either way.
        """
        from finvest.nlp import risk
        if not record.get("ticker"):
            return "skipped: the company of the document was not recognised"
        try:
            document = {"doc_id": doc_id, "ticker": record["ticker"], "document_date": record.get("document_date"),
                        "fiscal_year": record.get("fiscal_year")}
            rows = risk.document_risk_rows(raw_text, document, chunk_rows)
            if not rows:
                return "no risk factors found"
            self.database.insert_risks(doc_id, risk.classify_rows(rows))
            return f"{len(rows)} risk factors stored"
        except Exception as error:   # reported, never fatal for the upload
            return f"failed: {type(error).__name__}: {error}"

    def index_chunks(self, text, doc_id, meta):
        """Split the text into chunks, store them and add them to the BM25 and dense indexes. Returns the chunk rows."""
        chunk_texts = preprocessing.split_into_chunks(text, self.chunk_size, self.chunk_overlap)
        first_id = self.database.next_chunk_id()
        chunk_rows = []
        for position, chunk_text in enumerate(chunk_texts):
            fiscal_year, quarter = metadata.chunk_period(chunk_text)
            chunk_rows.append({"chunk_id": first_id + position, "doc_id": doc_id, "position": position,
                               "text": chunk_text, "fiscal_year": fiscal_year or meta["primary_fiscal_year"],
                               "quarter": quarter})
        self.database.insert_chunks(chunk_rows)
        for row in chunk_rows:
            self.bm25.add(row["chunk_id"], row["text"])
        vectors = self.embedder.encode_passages([row["text"] for row in chunk_rows])
        self.dense.add([row["chunk_id"] for row in chunk_rows], vectors)
        self.database.update_document(doc_id, num_chunks=len(chunk_rows))
        return chunk_rows

    def store_entities_and_relations(self, text, doc_id, record, chunk_rows):
        """Extract named entities per chunk and relations for the document, and store both. Returns the relation count."""
        from finvest.nlp.entities import extract_entities
        from finvest.nlp.relations import extract_relations
        all_entities, entity_rows = [], []
        for row in chunk_rows:
            entities = extract_entities(row["text"])
            all_entities.extend(entities)
            for entity in entities:
                entity_rows.append({"doc_id": doc_id, "chunk_id": row["chunk_id"], **entity})
        self.database.insert_entities(entity_rows)
        relations = extract_relations(text, record["ticker"], record["doc_type"], all_entities)
        self.database.insert_relations(doc_id, relations)
        self._graph = None  # rebuild lazily with the new relations
        return len(relations)

    def save(self):
        self.bm25.save(self.index_dir / "bm25.pkl")
        self.dense.save(self.index_dir / "dense.faiss")

    # ------------------------------------------------------------------ graph
    @property
    def graph(self):
        """A directed multigraph of entities; edges carry relation type and document."""
        if self._graph is None:
            graph = nx.MultiDiGraph()
            for relation in self.database.all_relations():
                graph.add_edge(relation["subject"], relation["object"], relation=relation["relation"],
                               detail=relation["detail"], doc_id=relation["doc_id"], evidence=relation["evidence"])
            self._graph = graph
        return self._graph
