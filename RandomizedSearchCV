from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(X_train) -> Pipeline:
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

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

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]
    )


def tune_hyperparameters(
    X_train,
    y_train,
    pipeline: Pipeline | None = None,
    cv_splits: int = 5,
) -> RandomizedSearchCV:
    if pipeline is None:
        pipeline = build_pipeline(X_train)

    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=42)
    param_distributions = {
        "model__n_estimators": [120, 180, 240],
        "model__learning_rate": [0.03, 0.05, 0.08],
        "model__max_depth": [3, 4, 5],
        "model__min_samples_leaf": [2, 4, 6],
        "model__subsample": [0.8, 0.9, 1.0],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,  # Pipeline gồm bước tiền xử lý + GradientBoostingRegressor(random_state=42)
        param_distributions=param_distributions,
        n_iter=12,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search
