from pathlib import Path
import sys

import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from water_pump_ml.config import FINAL_MODEL_FILE, MODEL_DIR
from water_pump_ml.data import load_training_data, split_features_target
from water_pump_ml.features import build_preprocessor, select_model_features
from water_pump_ml.models import build_tuned_random_forest


def main():
    data = load_training_data()
    X, y = split_features_target(data)

    X_model, schema = select_model_features(X)
    preprocessor = build_preprocessor(
        schema["numeric_features"],
        schema["categorical_features"],
    )
    model = build_tuned_random_forest(preprocessor)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_results = cross_validate(
        model,
        X_model,
        y,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )

    mean_score = cv_results["test_score"].mean()
    std_score = cv_results["test_score"].std()
    print(f"CV macro F1: {mean_score:.4f} +/- {std_score:.4f}")

    model.fit(X_model, y)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "schema": schema}, FINAL_MODEL_FILE)
    print(f"Saved model to: {FINAL_MODEL_FILE}")


if __name__ == "__main__":
    main()
