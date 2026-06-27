import pandas as pd

from water_pump_ml.config import TEST_VALUES_FILE, TRAIN_LABELS_FILE, TRAIN_VALUES_FILE


def load_train_values() -> pd.DataFrame:
    return pd.read_csv(TRAIN_VALUES_FILE)


def load_train_labels() -> pd.DataFrame:
    return pd.read_csv(TRAIN_LABELS_FILE)


def load_test_values() -> pd.DataFrame:
    return pd.read_csv(TEST_VALUES_FILE)


def load_training_data() -> pd.DataFrame:
    values = load_train_values()
    labels = load_train_labels()
    return values.merge(labels, on="id", how="inner")


def split_features_target(
    data: pd.DataFrame,
    target: str = "status_group",
    id_column: str = "id",
):
    X = data.drop(columns=[target, id_column])
    y = data[target]
    return X, y
