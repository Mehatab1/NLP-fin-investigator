"""
SQLite storage for documents, chunks, entities and relations (metadata management).

Why SQLite? It is a single file, needs no server, ships with Python and is
easily inspected, which keeps the project reproducible on any machine. The
corpus (a few hundred documents) is far below SQLite's limits.

Tables
    documents  one row per file (format, type, company, dates, fingerprints, duplicate links)
    chunks     the text pieces used for retrieval, with their reporting period
    entities   named entities found in each chunk
    relations  (subject, relation, object) triples with their evidence sentence
"""

import json
import sqlite3
from datetime import datetime

from finvest import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name         TEXT NOT NULL,
    file_format       TEXT,
    doc_type          TEXT,      -- label from the manifest, if known
    predicted_type    TEXT,      -- label from the document classifier
    ticker            TEXT,
    document_date     TEXT,
    fiscal_year       INTEGER,
    quarters          TEXT,
    origin            TEXT,
    source_url        TEXT,
    sha256            TEXT,
    minhash           TEXT,      -- JSON list of 128 integers
    status            TEXT,      -- indexed / exact_duplicate / near_duplicate
    duplicate_of      INTEGER,
    similarity        REAL,
    num_chunks        INTEGER,
    added_at          TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     INTEGER PRIMARY KEY,
    doc_id       INTEGER NOT NULL,
    position     INTEGER,
    text         TEXT NOT NULL,
    fiscal_year  INTEGER,
    quarter      INTEGER
);
CREATE TABLE IF NOT EXISTS entities (
    doc_id    INTEGER,
    chunk_id  INTEGER,
    text      TEXT,
    label     TEXT,
    ticker    TEXT
);
CREATE TABLE IF NOT EXISTS relations (
    doc_id    INTEGER,
    subject   TEXT,
    relation  TEXT,
    object    TEXT,
    detail    TEXT,
    evidence  TEXT
);
CREATE TABLE IF NOT EXISTS risk_factors (
    risk_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id            INTEGER,
    chunk_id          INTEGER,
    ticker            TEXT,
    filing_year       INTEGER,
    header            TEXT,      -- the company's own section header
    header_category   TEXT,      -- category implied by that header (independent label, may be NULL)
    title             TEXT,      -- the risk factor's one-sentence title
    text              TEXT,
    category          TEXT,      -- zero-shot NLI classification
    score             REAL,
    keyword_category  TEXT       -- keyword baseline
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_entities_chunk ON entities(chunk_id);
CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject);
CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object);
"""


class Database:
    def __init__(self, path=config.DATABASE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row   # rows behave like dictionaries
        self.connection.executescript(SCHEMA)

    # ---------------- documents ----------------
    def insert_document(self, record):
        record = dict(record)
        record["added_at"] = datetime.now().isoformat(timespec="seconds")
        if isinstance(record.get("minhash"), list):
            record["minhash"] = json.dumps(record["minhash"])
        if isinstance(record.get("quarters"), list):
            record["quarters"] = json.dumps(record["quarters"])
        columns = ", ".join(record.keys())
        placeholders = ", ".join("?" for _ in record)
        cursor = self.connection.execute(
            f"INSERT INTO documents ({columns}) VALUES ({placeholders})", list(record.values()))
        self.connection.commit()
        return cursor.lastrowid

    def update_document(self, doc_id, **fields):
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self.connection.execute(f"UPDATE documents SET {assignments} WHERE doc_id = ?",
                                list(fields.values()) + [doc_id])
        self.connection.commit()

    def documents(self, status=None):
        query = "SELECT * FROM documents"
        if status:
            return [dict(row) for row in self.connection.execute(query + " WHERE status = ?", (status,))]
        return [dict(row) for row in self.connection.execute(query)]

    def document(self, doc_id):
        row = self.connection.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def find_by_hash(self, sha256):
        row = self.connection.execute(
            "SELECT doc_id FROM documents WHERE sha256 = ? AND status != 'exact_duplicate'", (sha256,)).fetchone()
        return row["doc_id"] if row else None

    def all_minhashes(self):
        rows = self.connection.execute("SELECT doc_id, minhash FROM documents WHERE status = 'indexed'")
        return {row["doc_id"]: json.loads(row["minhash"]) for row in rows if row["minhash"]}

    # ---------------- chunks ----------------
    def next_chunk_id(self):
        row = self.connection.execute("SELECT MAX(chunk_id) AS m FROM chunks").fetchone()
        return (row["m"] or 0) + 1

    def insert_chunks(self, rows):
        self.connection.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, position, text, fiscal_year, quarter) VALUES (?, ?, ?, ?, ?, ?)",
            [(r["chunk_id"], r["doc_id"], r["position"], r["text"], r["fiscal_year"], r["quarter"]) for r in rows])
        self.connection.commit()

    def chunk(self, chunk_id):
        row = self.connection.execute(
            "SELECT c.*, d.file_name, d.ticker, d.document_date, d.doc_type, d.fiscal_year AS doc_fiscal_year "
            "FROM chunks c JOIN documents d ON c.doc_id = d.doc_id WHERE c.chunk_id = ?", (chunk_id,)).fetchone()
        return dict(row) if row else None

    def all_chunks(self):
        rows = self.connection.execute(
            "SELECT c.*, d.ticker, d.document_date, d.doc_type, d.file_name FROM chunks c "
            "JOIN documents d ON c.doc_id = d.doc_id ORDER BY c.chunk_id")
        return [dict(row) for row in rows]

    # ---------------- entities and relations ----------------
    def insert_entities(self, rows):
        self.connection.executemany(
            "INSERT INTO entities (doc_id, chunk_id, text, label, ticker) VALUES (?, ?, ?, ?, ?)",
            [(r["doc_id"], r["chunk_id"], r["text"], r["label"], r.get("ticker")) for r in rows])
        self.connection.commit()

    def insert_relations(self, doc_id, relations):
        self.connection.executemany(
            "INSERT INTO relations (doc_id, subject, relation, object, detail, evidence) VALUES (?, ?, ?, ?, ?, ?)",
            [(doc_id, r["subject"], r["relation"], r["object"], r.get("detail", ""), r.get("evidence", ""))
             for r in relations])
        self.connection.commit()

    def replace_risks(self, rows):
        self.connection.execute("DELETE FROM risk_factors")
        self.connection.executemany(
            "INSERT INTO risk_factors (doc_id, chunk_id, ticker, filing_year, header, header_category, title, text, "
            "category, score, keyword_category) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(r["doc_id"], r["chunk_id"], r["ticker"], r["filing_year"], r["header"], r["header_category"], r["title"],
              r["text"], r["category"], r["score"], r["keyword_category"]) for r in rows])
        self.connection.commit()

    def insert_risks(self, doc_id, rows):
        """
        Store the risk factors of ONE document (incremental upload). One transaction: the document's old rows
        are deleted and the new ones inserted, so running it again never duplicates rows, and an error
        rolls everything back (the existing rows stay as they were). Other documents are not touched.
        """
        with self.connection:
            self.connection.execute("DELETE FROM risk_factors WHERE doc_id = ?", (doc_id,))
            self.connection.executemany(
                "INSERT INTO risk_factors (doc_id, chunk_id, ticker, filing_year, header, header_category, title, "
                "text, category, score, keyword_category) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(doc_id, r["chunk_id"], r["ticker"], r["filing_year"], r["header"], r["header_category"], r["title"],
                  r["text"], r["category"], r["score"], r["keyword_category"]) for r in rows])

    def risks(self):
        return [dict(row) for row in self.connection.execute(
            "SELECT r.*, d.file_name FROM risk_factors r JOIN documents d ON r.doc_id = d.doc_id")]

    def all_relations(self):
        return [dict(row) for row in self.connection.execute("SELECT * FROM relations")]

    def entity_counts(self, limit=30):
        rows = self.connection.execute(
            "SELECT label, text, COUNT(*) AS n FROM entities GROUP BY label, text ORDER BY n DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]
