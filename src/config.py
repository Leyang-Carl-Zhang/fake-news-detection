# Paths, column names, unified TF-IDF defaults, output layout (shared by scripts).
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"
RESULTS_DIR = OUTPUTS_DIR / "results"
REPORTS_DIR = OUTPUTS_DIR / "reports"

DEFAULT_TEXT_COL = "text"
DEFAULT_LABEL_COL = "label"

LABEL_MAP = {"real": 1, "fake": 0}

# Matches tfidf_ablation selection; compare_baselines uses the same stack.
TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES = 20_000
TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE = (1, 2)

BASELINE_MAX_FEATURES = TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES
BASELINE_NGRAM_RANGE = TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE
BASELINE_RANDOM_STATE = 42



def ensure_dirs():
    for d in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        LOGS_DIR,
        RESULTS_DIR,
        REPORTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
