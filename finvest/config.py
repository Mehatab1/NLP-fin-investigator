"""
Central configuration for the whole project.

Every path, model name and tuning value lives here, so that experiments can
change one number in one place. Values marked "tested in experiment" are revisited
after the optimisation experiments in experiments/ (see docs/REPORT.md).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # downloaded / original documents
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned text, chunks
INDEX_DIR = DATA_DIR / "index"          # SQLite database, FAISS index, graph
MODELS_DIR = PROJECT_ROOT / "models"    # fine-tuned models (not committed)
EVAL_DIR = PROJECT_ROOT / "evaluation"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

DATABASE_PATH = INDEX_DIR / "finvest.sqlite"

# ---------------------------------------------------------------------------
# Companies in the corpus (ticker -> SEC Central Index Key and display name)
# ---------------------------------------------------------------------------
COMPANIES = {
    "AAPL": {"cik": "0000320193", "name": "Apple Inc."},
    "MSFT": {"cik": "0000789019", "name": "Microsoft Corporation"},
    "NVDA": {"cik": "0001045810", "name": "NVIDIA Corporation"},
    "AMD": {"cik": "0000002488", "name": "Advanced Micro Devices, Inc."},
    "INTC": {"cik": "0000050863", "name": "Intel Corporation"},
    "QCOM": {"cik": "0000804328", "name": "QUALCOMM Incorporated"},
    "WMT": {"cik": "0000104169", "name": "Walmart Inc."},
    "TGT": {"cik": "0000027419", "name": "Target Corporation"},
}

# Filing dates we download (inclusive)
START_DATE = "2021-01-01"
END_DATE = "2024-12-31"

# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------
CHUNK_SIZE_WORDS = 200        # default; tested in experiment G2 (chunk size)
CHUNK_OVERLAP_WORDS = 40      # overlap keeps sentences that cross a boundary
NEAR_DUPLICATE_THRESHOLD = 0.8  # estimated Jaccard similarity of shingles
MINHASH_PERMUTATIONS = 128

# ---------------------------------------------------------------------------
# Models (all run locally, no external API calls)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # default; tested in experiment G4
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
INTENT_BASE_MODEL = "microsoft/deberta-v3-small"
INTENT_MODEL_DIR = MODELS_DIR / "intent-deberta-v3-small"
# Chosen by experiment G1 on the development set: 7B answered 80 % of dev questions
# correctly vs 33 % for 1.5B and 10 % for 0.5B, at ~0.9 s median latency and 17.7 GB
# GPU memory (fits the 48 GB A6000). On machines without such a GPU use the 1.5B model.
GENERATOR_MODEL = "Qwen/Qwen2.5-7B-Instruct"
SMALL_GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # fallback for small GPUs / CPU
SPACY_MODEL = "en_core_web_sm"

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = 5                     # default; tested in experiment G3 (retrieval depth)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60                    # constant of Reciprocal Rank Fusion
USE_APPROXIMATE_INDEX = False # default; tested in experiment G5 (exact vs HNSW)

# ---------------------------------------------------------------------------
# Generation and verification
# ---------------------------------------------------------------------------
MAX_CONTEXT_CHUNKS = 6        # default; tested in experiment G6 (context length)
MAX_NEW_TOKENS = 300
SUPPORT_THRESHOLD = 0.5       # NLI entailment probability needed to call a claim "supported"
MIN_SUPPORTED_RATIO = 0.5     # below this share of supported claims we abstain

# Query intent labels used by the router and the fine-tuned classifier
INTENT_LABELS = ["exact", "semantic", "temporal", "relationship", "multi_hop"]
