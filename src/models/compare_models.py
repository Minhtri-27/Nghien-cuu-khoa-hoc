"""So sánh công bằng 4 mô hình trên cùng split, feature và bộ tiền xử lý."""

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import (
    CV_SPLITS,
    FEATURES,
    METRICS_CSV,
    OFFICIAL_CSV,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    ensure_dirs,
)
from src.models.baseline_linear import evaluate_regression_model
from src.preprocessing.categorical_encoder import build_preprocessor


def build_models() -> dict:
    """Khai báo các mô hình ứng viên (từ cơ bản đến Ensemble nâng cao)."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=2
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }


def compare_models(df: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    """Chạy 5-Fold CV trên Train + đánh giá cuối trên Test."""
    if df is None:
        df = pd.read_csv(OFFICIAL_CSV)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    kf = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    experiment_logs = []

    for name, regressor in build_models().items():
        pipe = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", regressor)]
        )

        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=kf,
            scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"),
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        row = evaluate_regression_model(name, y_test, y_pred)
        row.update(
            {
                "CV_MAE": round(-cv_scores["test_neg_mean_absolute_error"].mean(), 3),
                "CV_RMSE": round(-cv_scores["test_neg_root_mean_squared_error"].mean(), 3),
                "CV_R2": round(cv_scores["test_r2"].mean(), 4),
            }
        )
        experiment_logs.append(row)
        print(f"Đã đánh giá {name}: Test R2 = {row['R2']:.4f}, MAE = {row['MAE']:.3f}")

    results_table = pd.DataFrame(experiment_logs)
    print("\n" + results_table.to_string(index=False))

    if save:
        ensure_dirs()
        results_table.to_csv(METRICS_CSV, index=False)
        print(f"\n-> Đã lưu bảng kết quả: {METRICS_CSV}")

    return results_table


if __name__ == "__main__":
    compare_models()
