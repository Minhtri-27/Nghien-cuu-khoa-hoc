import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 1. Hàm tính toán các độ đo đánh giá đồng nhất cho TẤT CẢ mô hình (EPIC-08)
def evaluate_regression_model(model_name, y_true, y_pred):
    """Tính toán đồng nhất MAE, RMSE, R2 trên cùng tập kiểm thử."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


# 2. Chuẩn bị dữ liệu & Pipeline cho Baseline Linear Regression (EPIC-06)
num_features = ["area", "floors", "frontage", "alley_width"]  # điều chỉnh theo tên cột thực tế của nhóm
cat_features = ["district", "direction", "legal_status"]

X = df[num_features + cat_features]
y = df["price"]  # hoặc df["price_per_sqm"] tùy biến mục tiêu thống nhất của nhóm

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ]
)

baseline_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression()),
])

# 3. Huấn luyện và đánh giá Baseline
baseline_pipeline.fit(X_train, y_train)
y_pred_lr = baseline_pipeline.predict(X_test)

results = []
results.append(evaluate_regression_model("Linear Regression (Baseline)", y_test, y_pred_lr))

# Bảng tổng hợp để các thành viên khác (Hoang Thi Quyen, Nguyen Minh Tri) nạp thêm kết quả RF, XGBoost, LightGBM
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
```[cite: 10, 11]
