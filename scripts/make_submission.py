from pathlib import Path
import sys

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from water_pump_ml.config import FINAL_MODEL_FILE, SUBMISSIONS_DIR
from water_pump_ml.data import load_test_values
from water_pump_ml.features import apply_feature_schema


def main():
    if not FINAL_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found at {FINAL_MODEL_FILE}. Run scripts/train_final_model.py first."
        )

    package = joblib.load(FINAL_MODEL_FILE)
    model = package["model"]
    schema = package["schema"]

    test_values = load_test_values()
    test_ids = test_values["id"]
    X_test = test_values.drop(columns=["id"])
    X_test_model = apply_feature_schema(X_test, schema)

    predictions = model.predict(X_test_model)

    submission = pd.DataFrame(
        {
            "id": test_ids,
            "status_group": predictions,
        }
    )

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    submission_path = SUBMISSIONS_DIR / "submission_tuned_random_forest.csv"
    submission.to_csv(submission_path, index=False)

    print(f"Saved submission to: {submission_path}")
    print(submission["status_group"].value_counts())


if __name__ == "__main__":
    main()
