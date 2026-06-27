# Water Pump Failure Prediction

This project predicts the operating condition of water pumps in Tanzania using tabular machine learning. The goal is to support maintenance planning by identifying pumps that are functional, need repair, or are non-functional.

## Problem

The task is a multiclass classification problem with three target classes:

- `functional`
- `functional needs repair`
- `non functional`

The minority class, `functional needs repair`, is especially important because it represents pumps that may still be usable but should be prioritized for preventive maintenance.

## Data

The data comes from DrivenData's Pump it Up: Data Mining the Water Table competition.

Expected files under `data/raw/`:

- `training_set_values.csv`
- `training_set_labels.csv`
- `test_set_values.csv`

Raw data is not committed to this repository.

## Approach

The project follows a standard supervised learning workflow:

1. Exploratory data analysis
2. Baseline modeling with `DummyClassifier`
3. Logistic Regression with preprocessing
4. Decision Tree and Random Forest comparison
5. XGBoost comparison
6. Feature engineering experiments
7. Random Forest hyperparameter tuning
8. DrivenData submission

Accuracy was not used as the only model-selection metric because the target is imbalanced. Internal model comparison focused on macro F1-score and per-class behavior.

## Results

| Model | Validation / CV Result | Notes |
|---|---:|---|
| Dummy Classifier | Macro F1: 0.2346 | Predicts only the majority class |
| Logistic Regression | Macro F1: 0.5561 | Better recall for the repair class, low precision |
| Decision Tree | Macro F1: 0.5849 | Stronger than Logistic Regression |
| Random Forest | Macro F1: 0.6678 | Best early model |
| XGBoost | Macro F1: 0.6200 | Higher accuracy, weaker repair recall |
| Tuned Random Forest | CV Macro F1: 0.6966 | Current best model |

First DrivenData submission score:

```text
0.8027
```

DrivenData's external score is likely accuracy, while the internal model selection prioritized macro F1-score to avoid ignoring the minority class.

## Key Lessons

- The highest-accuracy model was not necessarily the best model for the maintenance objective.
- `functional needs repair` requires special attention because it is a small but operationally important class.
- Random Forest gave the best balance between overall performance and class-level behavior.
- Feature engineering with pump age and coordinate cleanup improved data quality and interpretation, but did not clearly improve macro F1 in cross-validation.
- Hyperparameter tuning produced a meaningful improvement over the untuned Random Forest.

## Repository Structure

```text
.
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- README.md
|-- models/
|-- notebooks/
|-- reports/
|   `-- figures/
|-- scripts/
|   |-- train_final_model.py
|   `-- make_submission.py
|-- src/
|   `-- water_pump_ml/
|-- submissions/
|-- requirements.txt
`-- README.md
```

## Reproduce

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the tuned Random Forest and save the model:

```bash
python scripts/train_final_model.py
```

Create a DrivenData submission file:

```bash
python scripts/make_submission.py
```

The generated submission is saved under `submissions/`.
