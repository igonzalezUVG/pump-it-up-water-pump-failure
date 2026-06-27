from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

TRAIN_VALUES_FILE = RAW_DATA_DIR / "training_set_values.csv"
TRAIN_LABELS_FILE = RAW_DATA_DIR / "training_set_labels.csv"
TEST_VALUES_FILE = RAW_DATA_DIR / "test_set_values.csv"
FINAL_MODEL_FILE = MODEL_DIR / "tuned_random_forest.joblib"
