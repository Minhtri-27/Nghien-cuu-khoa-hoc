"""Cấu hình dùng chung cho toàn bộ pipeline định giá nhà đất Hà Nội."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
OUTPUT_METRICS_DIR = ROOT_DIR / "outputs" / "metrics"

RAW_CSV = DATA_RAW_DIR / "hanoi_housing_raw.csv"
CLEANED_CSV = DATA_PROCESSED_DIR / "hanoi_housing_cleaned.csv"
OFFICIAL_CSV = DATA_PROCESSED_DIR / "hanoi_housing_official_v1.csv"
METRICS_CSV = OUTPUT_METRICS_DIR / "model_comparison.csv"
EDA_FIGURE = OUTPUT_FIGURES_DIR / "eda_price_area_district.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 5

# Biến mục tiêu thống nhất cho MỌI mô hình (triệu VNĐ/m²)
TARGET = "price_per_sqm"

NUMERIC_FEATURES = [
    "area",
    "floors",
    "frontage",
    "alley_width",
    "dist_to_center_km",
    "dist_to_nearest_hub_km",
    "alley_access_level",
]
CATEGORICAL_FEATURES = ["district", "direction", "legal_status"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REQUIRED_COLUMNS = [
    "price",
    "area",
    "district",
    "lat",
    "lon",
    "price_per_sqm",
]


def ensure_dirs() -> None:
    """Tạo các thư mục dữ liệu/đầu ra nếu chưa có."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        OUTPUT_FIGURES_DIR,
        OUTPUT_METRICS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
