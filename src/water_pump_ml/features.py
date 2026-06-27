from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


HIGH_CARDINALITY_THRESHOLD = 100


def to_string_array(values):
    return values.astype(str)


def select_model_features(X, high_cardinality_threshold: int = HIGH_CARDINALITY_THRESHOLD):
    categorical_columns = X.select_dtypes(include=["object", "string"]).columns
    categorical_cardinality = X[categorical_columns].nunique()

    high_cardinality_features = categorical_cardinality[
        categorical_cardinality > high_cardinality_threshold
    ].index.tolist()

    constant_features = [
        column for column in X.columns if X[column].nunique(dropna=False) <= 1
    ]

    features_to_drop = list(dict.fromkeys(high_cardinality_features + constant_features))
    X_model = X.drop(columns=features_to_drop).copy()

    bool_features = X_model.select_dtypes(include="bool").columns.tolist()
    X_model[bool_features] = X_model[bool_features].astype(int)

    schema = {
        "features_to_drop": features_to_drop,
        "bool_features": bool_features,
        "numeric_features": X_model.select_dtypes(include="number").columns.tolist(),
        "categorical_features": X_model.select_dtypes(
            include=["object", "string"]
        ).columns.tolist(),
    }

    return X_model, schema


def apply_feature_schema(X, schema):
    X_model = X.drop(columns=schema["features_to_drop"]).copy()

    for column in schema["bool_features"]:
        if column in X_model.columns:
            X_model[column] = X_model[column].astype(int)

    return X_model


def build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "to_string",
                FunctionTransformer(
                    to_string_array,
                    feature_names_out="one-to-one",
                ),
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
