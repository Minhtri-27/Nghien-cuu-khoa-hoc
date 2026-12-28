# Hanoi Housing AVM (NCKH)

Dự án nghiên cứu xây dựng mô hình định giá bất động sản Hà Nội (Automated Valuation Model)
từ dữ liệu tin rao, kết hợp đặc trưng không gian và các mô hình học máy.

## Cấu trúc thư mục

```
.
├── main.py                       # Điểm vào chạy toàn bộ pipeline
├── data/
│   ├── raw/                      # Dữ liệu crawl / dữ liệu gốc (không commit)
│   └── processed/                # Dữ liệu đã làm sạch, chốt chuẩn (không commit)
├── outputs/
│   ├── figures/                  # Biểu đồ EDA, giải thích mô hình (không commit)
│   └── metrics/                  # Bảng kết quả đánh giá, log thực nghiệm (không commit)
├── src/
│   ├── config.py                 # Path, target, feature list, seed dùng chung
│   ├── data/
│   │   ├── crawl.py              # Crawl tin rao có kiểm tra robots.txt + rate limit
│   │   └── validate_dataset.py   # Làm sạch, kiểm tra quy mô/thiếu dữ liệu/quận
│   ├── features/
│   │   └── spatial_features.py   # Khoảng cách Haversine, phân cấp tiếp cận ngõ/đường
│   ├── preprocessing/
│   │   └── categorical_encoder.py # Pipeline tiền xử lý dùng chung (tránh leakage)
│   ├── models/
│   │   ├── baseline_linear.py    # Hàm đánh giá chuẩn MAE/RMSE/R2
│   │   ├── compare_models.py     # So sánh 4 mô hình bằng 5-Fold CV + Test
│   │   └── tune_hyperparameters.py # RandomizedSearchCV cho GradientBoosting
│   ├── explain/
│   │   └── feature_importance.py # Feature importance + SHAP
│   └── visualization/
│       └── eda_plots.py          # Biểu đồ phân bố giá/diện tích/quận
├── requirements.txt
└── README.md
```

## Cài đặt

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Chạy pipeline

```bash
# Chạy thử ngay với dữ liệu mẫu (tạo data/raw/hanoi_housing_raw.csv rồi xử lý)
.venv/bin/python main.py --demo

# Chạy với dữ liệu thô thực tế
.venv/bin/python main.py --raw data/raw/<ten_file>.csv

# Chạy lại từ bộ dataset đã chốt
.venv/bin/python main.py

# Bỏ qua tuning / SHAP nếu cần nhẹ hơn
.venv/bin/python main.py --skip-tune --skip-shap
```

Giới hạn bộ nhớ (khuyến nghị trên máy nhiều core):

```bash
(ulimit -v 4194304; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python main.py --demo)
```

Pipeline đã được kiểm thử với ngưỡng 4 GB ảo, đỉnh RAM thực tế ~400 MB, thời gian ~10s.

## Chuẩn dữ liệu và mô hình

- **Biến mục tiêu thống nhất**: `price_per_sqm` (triệu VNĐ/m²) cho mọi mô hình.
- **Features dùng chung** (7 số + 3 phân loại): `area`, `floors`, `frontage`, `alley_width`,
  `dist_to_center_km`, `dist_to_nearest_hub_km`, `alley_access_level`,
  `district`, `direction`, `legal_status`.
- **Split & CV**: `train_test_split(test_size=0.2, random_state=42)`, 5-Fold CV trên tập train;
  imputer/scaler/encoder nằm trong `Pipeline` để tránh data leakage.
- **Nghiệm thu dataset**: `price_per_sqm` và `area` không NaN; cảnh báo nếu quận có < 100 mẫu.
- **Giới hạn luồng**: `n_jobs=2` + BLAS 1 luồng để tránh quá tải RAM.

---

## Quy chuẩn viết code cho cả nhóm

Mục tiêu: **bất kỳ ai thêm hàm/mô hình mới cũng dùng chung một cách đặt tên, một schema dữ liệu,
một cách đánh giá** → kết quả của các thành viên ghép lại được ngay, không cần sửa lại.

### 1. Đặt tên file & thư mục

- Bắt buộc `snake_case` tiếng Anh, chỉ `[a-z0-9_]`, không dấu, không khoảng trắng, không `&`.
- Mỗi file chứa **một nhóm trách nhiệm rõ ràng** theo đúng thư mục:

| Thư mục | Chỉ được đặt ở đây | Không đặt ở đây |
|---|---|---|
| `src/data/` | crawl, parse, clean, validate | feature engineering, model |
| `src/features/` | hàm tạo biến mới từ `df` | đọc/ghi file, huấn luyện |
| `src/preprocessing/` | `ColumnTransformer`, imputer, encoder | model, EDA |
| `src/models/` | định nghĩa model, huấn luyện, tuning, đánh giá | crawl, vẽ biểu đồ |
| `src/explain/` | feature importance, SHAP | huấn luyện |
| `src/visualization/` | hàm vẽ + lưu biểu đồ | tính toán feature |

- Không tạo file `sklearn.py`, `model.py`, `test.py` trùng tên thư viện/module chuẩn.
- Không copy nguyên đoạn code có dòng số `10|...` hay ```[cite: ...]``` từ chat/Notebook vào file `.py`.

### 2. Đặt tên hàm & biến

- Hàm: `verb_noun` (`load_raw_data`, `add_spatial_features`, `evaluate_regression_model`, `plot_eda`).
- Hàm trả `DataFrame` → `build_*`, `add_*`, `clean_*`; hàm ghi file → `save_*`; hàm kiểm tra → `validate_*`; hàm vẽ → `plot_*`.
- Biến: `snake_case`; hằng số: `UPPER_SNAKE_CASE`; kiểu dữ liệu: `PascalCase`.
- **Luôn type hint** cho tham số và giá trị trả về (`df: pd.DataFrame -> pd.DataFrame`).
- **Luôn docstring** 1–3 dòng bằng tiếng Việt, nêu rõ đầu vào/đầu ra và đơn vị (ví dụ `triệu VNĐ/m²`).
- Không dùng biến toàn cục ẩn: mọi path, seed, feature list lấy từ `src/config.py`.

### 3. Hợp đồng hàm (function contract)

Mọi hàm mới phải tuân 4 nguyên tắc:

1. **Không tác dụng phụ ẩn**: hàm nhận `df`, trả `df` mới (`df.copy()`), **không** `df.to_csv()`,
   `plt.show()` hay ghi đè biến ngoài. Việc đọc/ghi file chỉ nằm ở `main.py` hoặc hàm `run_*`/`save_*` tường minh.
2. **Không đọc file hard-code**: dùng hằng số trong `src/config.py`
   (`RAW_CSV`, `CLEANED_CSV`, `OFFICIAL_CSV`, `METRICS_CSV`, `EDA_FIGURE`) hoặc nhận `path` làm tham số.
3. **Không dùng `df` chưa định nghĩa**: mọi hàm nhận `df` qua tham số; script không được phụ thuộc vào
   biến được tạo ở script khác.
4. **Thuần tính với dữ liệu đầu vào**: không `fit()` encoder/imputer/scaler ngoài `Pipeline`;
   mọi bước tiền xử lý nằm trong `build_preprocessor()` để 5-Fold CV không bị data leakage.

Mẫu hàm chuẩn để thêm feature mới (`src/features/<ten>.py`):

```python
import pandas as pd


def add_<feature>_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Bổ sung <mô tả đặc trưng> vào bản sao của df (đơn vị: ...)."""
    out = df.copy()
    out["<tên_cột_mới>"] = ...  # chỉ NumPy / pandas, không đọc file, không in ra
    return out
```

Sau khi thêm cột mới: khai báo tên cột vào `NUMERIC_FEATURES` hoặc `CATEGORICAL_FEATURES`
trong `src/config.py`, rồi gọi hàm trong `run_clean()` (`src/data/validate_dataset.py`).
**Không** sửa feature list riêng trong từng script.

### 4. Thêm mô hình mới

1. Thêm regressor vào `build_models()` trong `src/models/compare_models.py` với `random_state=RANDOM_STATE`,
   `n_jobs=2` (không dùng `n_jobs=-1`).
2. Không đổi `FEATURES`, `TARGET`, split hay `build_preprocessor()` — mô hình mới phải so sánh
   trên **cùng** dữ liệu với các mô hình cũ.
3. Kết quả phải đi qua `evaluate_regression_model()` (`src/models/baseline_linear.py`) để có
   đủ `MAE`, `RMSE`, `R2` và được lưu vào `outputs/metrics/model_comparison.csv`.
4. Nếu model không có `feature_importances_` (như `LinearRegression`), dùng `explain_with_shap()`
   trong `src/explain/feature_importance.py`.

### 5. Đánh giá & báo cáo

- Chỉ dùng 3 độ đo: `MAE`, `RMSE`, `R2` (đơn vị MAE/RMSE theo `price_per_sqm` = triệu VNĐ/m²).
- Bắt buộc báo cả `CV_*` (5-fold trên train) lẫn `Test_*` (trên test giữ nguyên `random_state=42`).
- Không tự đổi `TEST_SIZE`, `CV_SPLITS`, `RANDOM_STATE` khi so sánh; nếu đổi phải ghi rõ lý do trong README/báo cáo.
- Mọi số liệu trong báo cáo NCKH phải trích từ `outputs/metrics/model_comparison.csv`, không gõ tay.

### 6. Kiểm tra trước khi commit (definition of done)

```bash
python3 -m compileall -q main.py src   # không lỗi cú pháp
(ulimit -v 4194304; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python main.py --demo)     # chạy end-to-end, RAM < 4 GB
git status --short                     # không commit data/, outputs/, .venv/
```

Checklist cá nhân:

- [ ] Tên file `snake_case`, tiếng Anh, đúng thư mục chức năng.
- [ ] Hàm có type hint + docstring, nhận `df`, trả `df.copy()`, không tác dụng phụ ẩn.
- [ ] Mọi path/seed/feature lấy từ `src/config.py`, không hard-code.
- [ ] Không dùng `n_jobs=-1`; `random_state=42` ở mọi thành phần ngẫu nhiên.
- [ ] Tiền xử lý nằm trong `Pipeline` (không fit trên toàn bộ dữ liệu).
- [ ] Đã chạy `main.py --demo` thành công và báo kết quả cụ thể (MAE/RMSE/R2).
