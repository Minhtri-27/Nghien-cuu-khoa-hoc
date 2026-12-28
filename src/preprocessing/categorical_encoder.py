"""Bộ tiền xử lý dùng chung cho mọi mô hình (tránh data leakage)."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(
    num_features: list[str] | None = None,
    cat_features: list[str] | None = None,
) -> ColumnTransformer:
    """Trả về ColumnTransformer với imputer + scaler/OHE fit trong từng fold CV."""
    num_features = num_features if num_features is not None else NUMERIC_FEATURES
    cat_features = cat_features if cat_features is not None else CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ],
        remainder="drop",
    )
