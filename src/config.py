from pathlib import Path

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

SNAP_FACEBOOK_URL = "https://snap.stanford.edu/data/facebook.tar.gz"
SNAP_ARCHIVE_PATH = RAW_DATA_DIR / "facebook.tar.gz"
SNAP_DATASET_DIR = RAW_DATA_DIR / "facebook"

PAIR_DATASET_PATH = PROCESSED_DATA_DIR / "facebook_pairs.csv"
METRICS_PATH = PROCESSED_DATA_DIR / "metrics.csv"
FEATURE_IMPORTANCE_PATH = PROCESSED_DATA_DIR / "feature_importance.csv"
FINAL_MODEL_PATH = MODEL_DIR / "final_model.joblib"
