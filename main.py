"""Điểm vào chạy toàn bộ pipeline định giá nhà đất Hà Nội.

Cách dùng:
    python main.py                      # chạy với dữ liệu chính thức trong data/processed/
    python main.py --demo               # tạo dữ liệu mẫu rồi chạy thử end-to-end
    python main.py --raw data/raw/x.csv # làm sạch từ file thô chỉ định
"""

import argparse

import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    OFFICIAL_CSV,
    RANDOM_STATE,
    TARGET,
    ensure_dirs,
)
from src.data.validate_dataset import run_clean
from src.models.baseline_linear import evaluate_regression_model
from src.models.compare_models import compare_models
from src.models.tune_hyperparameters import tune_hyperparameters
from src.preprocessing.categorical_encoder import build_preprocessor
from src.visualization.eda_plots import plot_eda


def generate_demo_data(n: int = 600) -> pd.DataFrame:
    """Tạo bộ dữ liệu mẫu có cấu trúc đúng schema để kiểm thử pipeline."""
    rng = np.random.default_rng(RANDOM_STATE)
    districts = ["Cau Giay", "Hoan Kiem", "Ba Dinh", "Dong Da", "Hai Ba Trung", "Ha Dong", "Thanh Xuan"]
    hub_coords = {
        "Cau Giay": (21.0368, 105.7826),
        "Hoan Kiem": (21.0285, 105.8542),
        "Ba Dinh": (21.0365, 105.8342),
        "Dong Da": (21.0148, 105.8380),
        "Hai Ba Trung": (21.0105, 105.8580),
        "Ha Dong": (20.9715, 105.7788),
        "Thanh Xuan": (21.0130, 105.8070),
    }
    district = rng.choice(districts, size=n)
    lat = np.array([hub_coords[d][0] for d in district]) + rng.normal(0, 0.008, n)
    lon = np.array([hub_coords[d][1] for d in district]) + rng.normal(0, 0.008, n)

    area = rng.integers(30, 140, n).astype(float)
    floors = rng.integers(1, 6, n).astype(float)
    frontage = rng.uniform(3.0, 10.0, n)
    alley_width = rng.choice([1.5, 2.5, 3.5, 4.5, 6.0, 8.0], size=n)
    is_street_front = (alley_width >= 6.0).astype(int)
    district_base = {
        "Cau Giay": 115, "Hoan Kiem": 180, "Ba Dinh": 140, "Dong Da": 105,
        "Hai Ba Trung": 110, "Ha Dong": 65, "Thanh Xuan": 85,
    }
    base = np.array([district_base[d] for d in district])
    direction = rng.choice(["East", "West", "South", "North", "Southeast"], size=n)
    legal_status = rng.choice(["sổ hồng", "sổ đỏ", "đang chờ sổ"], size=n, p=[0.6, 0.3, 0.1])
    noise = rng.normal(0, 12, n)
    price_per_sqm = np.clip(
        base + 1.2 * area - 2.0 * floors + 1.5 * alley_width
        + np.where(legal_status == "đang chờ sổ", -15, 0) + noise,
        20, None,
    )
    price = price_per_sqm * area / 1000  # tỷ VNĐ

    return pd.DataFrame(
        {
            "title": [f"Nhà riêng {d}" for d in district],
            "price": np.round(price, 3),
            "area": area,
            "lat": np.round(lat, 6),
            "lon": np.round(lon, 6),
            "district": district,
            "floors": floors,
            "frontage": np.round(frontage, 2),
            "alley_width": alley_width,
            "is_street_front": is_street_front,
            "direction": direction,
            "legal_status": legal_status,
            "price_per_sqm": np.round(price_per_sqm, 2),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline AVM nhà đất Hà Nội")
    parser.add_argument("--demo", action="store_true", help="Tạo dữ liệu mẫu rồi chạy thử")
    parser.add_argument("--raw", type=str, help="Đường dẫn CSV thô cần làm sạch")
    parser.add_argument("--skip-tune", action="store_true", help="Bỏ qua bước tuning")
    parser.add_argument("--skip-shap", action="store_true", help="Bỏ qua bước giải thích SHAP")
    args = parser.parse_args()

    # Giới hạn luồng BLAS/OMP để tránh vượt RAM khi chạy trên máy nhiều core
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        import os

        os.environ.setdefault(var, "1")

    ensure_dirs()

    if args.raw:
        df = run_clean(args.raw)
    elif args.demo:
        demo = generate_demo_data()
        from src.config import RAW_CSV

        demo.to_csv(RAW_CSV, index=False)
        print(f"Đã tạo dữ liệu mẫu -> {RAW_CSV}")
        df = run_clean(RAW_CSV)
    else:
        if not OFFICIAL_CSV.exists():
            raise FileNotFoundError(
                f"Chưa có {OFFICIAL_CSV}. Chạy `python main.py --demo` để thử, "
                "hoặc `python main.py --raw <file.csv>`."
            )
        df = pd.read_csv(OFFICIAL_CSV)
        print(f"Đã nạp {len(df):,} bản ghi từ {OFFICIAL_CSV}")

    missing = set(FEATURES + [TARGET, "price"]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset thiếu cột: {sorted(missing)}")

    plot_eda(df)

    # 1. So sánh công bằng 4 mô hình
    compare_models(df)

    # 2. Tuning minh họa trên cùng split
    if not args.skip_tune:
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingRegressor

        X_train, X_test, y_train, y_test = train_test_split(
            df[FEATURES], df[TARGET], test_size=0.2, random_state=RANDOM_STATE
        )
        search = tune_hyperparameters(X_train, y_train)
        y_pred = search.predict(X_test)
        print(f"\nTuning tốt nhất: {search.best_params_} | CV RMSE = {-search.best_score_:.3f}")
        print(evaluate_regression_model("Tuned GradientBoosting", y_test, y_pred))

        # 3. Giải thích mô hình
        from src.explain.feature_importance import explain_with_shap, extract_feature_importance

        best_pipe = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", search.best_estimator_.named_steps["model"])]
        )
        best_pipe.fit(X_train, y_train)
        print("\n--- FEATURE IMPORTANCE ---")
        print(extract_feature_importance(best_pipe).to_string(index=False))
        if not args.skip_shap:
            print("\n--- SHAP (top 12) ---")
            print(explain_with_shap(best_pipe, X_test.head(100)).to_string(index=False))


if __name__ == "__main__":
    main()
