"""Bước 2: Làm sạch dữ liệu thô thành bộ dataset chuẩn để huấn luyện."""

import re

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_CSV,
    FEATURES,
    NUMERIC_FEATURES,
    OFFICIAL_CSV,
    RAW_CSV,
    TARGET,
    ensure_dirs,
)
from src.features.spatial_features import add_spatial_features


def _parse_number(value) -> float:
    """Chuyển chuỗi kiểu '3.5 tỷ', '85 m²', '45 triệu' sang số."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).lower().replace(",", ".")
    match = re.search(r"-?\d+(\.\d+)?", text)
    if not match:
        return np.nan
    number = float(match.group())
    if "tỷ" in text or "ty" in text:
        return number * 1000  # quy về triệu VNĐ
    return number


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa kiểu dữ liệu, tính price_per_sqm và các đặc trưng không gian."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "price_raw" in df.columns:
        df["price"] = df["price_raw"].map(_parse_number)
    if "area_raw" in df.columns:
        df["area"] = df["area_raw"].map(_parse_number)

    for col in ("price", "area", "lat", "lon"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "price_per_sqm" not in df.columns and {"price", "area"}.issubset(df.columns):
        df["price_per_sqm"] = df["price"] / df["area"].replace(0, np.nan)

    for col in ("district", "direction", "legal_status"):
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown").astype(str)

    for col in ("floors", "frontage", "alley_width", "is_street_front"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if {"lat", "lon"}.issubset(df.columns):
        df = add_spatial_features(df)
    else:
        raise ValueError("Dữ liệu cần có cột 'lat' và 'lon' để tạo đặc trưng không gian.")

    return df


def validate_and_finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra chất lượng và chốt bộ dataset chính thức."""
    print(f"Tổng số mẫu chính thức: {df.shape[0]:,} bản ghi | Số cột: {df.shape[1]}")

    missing_report = pd.DataFrame(
        {
            "Missing_Count": df.isnull().sum(),
            "Missing_Ratio (%)": (df.isnull().mean() * 100).round(2),
            "Dtype": df.dtypes,
        }
    ).sort_values(by="Missing_Ratio (%)", ascending=False)
    print("\n--- BÁO CÁO TỶ LỆ THIẾU DỮ LIỆU ---")
    print(missing_report)

    district_dist = pd.DataFrame(
        {
            "So_luong_tin": df["district"].value_counts(),
            "Ty_le (%)": (df["district"].value_counts(normalize=True) * 100).round(2),
            "Don_gia_trung_vi (tr/m2)": df.groupby("district")[TARGET].median().round(2),
        }
    )
    print("\n--- PHÂN BỐ DỮ LIỆU THEO QUẬN/HUYỆN ---")
    print(district_dist)

    # Tiêu chí nghiệm thu: không thiếu target & area, mỗi quận trọng điểm >= 100 mẫu
    assert df[TARGET].isnull().sum() == 0, "Cảnh báo: Biến mục tiêu vẫn còn NaN!"
    assert df["area"].isnull().sum() == 0, "Cảnh báo: Cột diện tích vẫn còn NaN!"
    small_districts = district_dist[district_dist["So_luong_tin"] < 100]
    if not small_districts.empty:
        print(f"\nLưu ý: {len(small_districts)} quận/huyện có < 100 mẫu (xem xét gộp/bổ sung).")

    missing_features = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_features:
        raise ValueError(f"Thiếu cột bắt buộc: {sorted(missing_features)}")

    ensure_dirs()
    df.to_csv(OFFICIAL_CSV, index=False)
    print(f"\n-> Đã chốt và lưu bộ dataset chính thức: {OFFICIAL_CSV}")
    return df


def run_clean(raw_path=None) -> pd.DataFrame:
    """Đọc dữ liệu thô -> làm sạch -> lưu cleaned & official."""
    source = raw_path or RAW_CSV
    df = pd.read_csv(source)
    cleaned = clean_raw(df)
    ensure_dirs()
    cleaned.to_csv(CLEANED_CSV, index=False)
    print(f"Đã lưu dữ liệu làm sạch sơ bộ -> {CLEANED_CSV}")
    return validate_and_finalize(cleaned)
