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

# Industry of each company (used to resolve "which retailer ..." and to detect ambiguous references such as
# "the chip company"; audit RC14)
SECTORS = {
    "semiconductor": ["NVDA", "AMD", "INTC", "QCOM"],
    "retail": ["WMT", "TGT"],
    "technology": ["AAPL", "MSFT", "NVDA", "AMD", "INTC", "QCOM"],
}

# Filing dates we download (inclusive)
START_DATE = "2021-01-01"
END_DATE = "2024-12-31"

# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------
CHUNK_SIZE_WORDS = 200        # experiment G2: 400 words ranks slightly better, but the generator
                              # prompt keeps 170 words per passage, so longer chunks would be cut
CHUNK_OVERLAP_WORDS = 40      # overlap keeps sentences that cross a boundary
NEAR_DUPLICATE_THRESHOLD = 0.8  # estimated Jaccard similarity of shingles
MINHASH_PERMUTATIONS = 128

# ---------------------------------------------------------------------------
# Models (all run locally, no external API calls)
# ---------------------------------------------------------------------------
# Chosen by experiment G4: e5-small-v2 gave the best hybrid retrieval on the development
# set (MRR 1.00 vs 0.97 bge-small vs 0.84 MiniLM) at the same 384 dimensions;
# cost: +25 % indexing time and ~2 ms more per query.
EMBEDDING_MODEL = "intfloat/e5-small-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
INTENT_BASE_MODEL = "microsoft/deberta-v3-small"
INTENT_MODEL_DIR = MODELS_DIR / "intent-deberta-v3-small"
# Chosen by experiment G1 on the development set: 7B answered 100 % of dev questions
# correctly vs 57 % for 1.5B and 17 % for 0.5B, at ~0.9 s median latency and 17 GB
# GPU memory (fits the 48 GB A6000). On machines without such a GPU use the 1.5B model.
GENERATOR_MODEL = "Qwen/Qwen2.5-7B-Instruct"
SMALL_GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # fallback for small GPUs / CPU
SPACY_MODEL = "en_core_web_sm"

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = 5                     # experiment G3: dev Hit@k saturates at k=3; k=5 leaves a margin
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60                    # constant of Reciprocal Rank Fusion
USE_APPROXIMATE_INDEX = False # experiment G5: exact search takes < 0.1 ms at our ~3,000 vectors

# ---------------------------------------------------------------------------
# Generation and verification
# ---------------------------------------------------------------------------
MAX_CONTEXT_CHUNKS = 6        # experiment G6: 3 passages suffice for single facts (dev), but
                              # multi-hop questions need room for several sub-questions
MAX_NEW_TOKENS = 300
SUPPORT_THRESHOLD = 0.5       # NLI entailment probability needed to call a claim "supported"
MIN_SUPPORTED_RATIO = 0.5     # below this share of supported claims we abstain

# Query intent labels used by the router and the fine-tuned classifier
INTENT_LABELS = ["exact", "semantic", "temporal", "relationship", "multi_hop"]
