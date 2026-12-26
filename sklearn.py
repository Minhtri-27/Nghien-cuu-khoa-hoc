from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder


def build_categorical_encoder(
    low_card_cols: list[str] = ["direction", "legal_status"],
    high_card_cols: list[str] = ["district"],
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "ohe_low_card",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                low_card_cols,
            ),
            (
                "target_enc_high_card",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", TargetEncoder(random_state=42)),
                ]),
                high_card_cols,
            ),
        ],
        remainder="passthrough",
    )
