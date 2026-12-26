from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# 1. Nạp dữ liệu chuẩn hóa và cố định random_state=42 cho toàn nhóm
df = pd.read_csv("hanoi_housing_official_v1.csv")
num_features = [
    "area",
    "floors",
    "frontage",
    "alley_width",
    "dist_to_center_km",
    "dist_to_nearest_hub_km",
    "alley_access_level",
]
cat_features = ["district", "direction", "legal_status"]

X = df[num_features + cat_features]
y = df["price_per_sqm"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Bộ tiền xử lý dùng chung cho mọi mô hình (tránh data leakage)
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
        ("num", numeric_transformer, num_features),
        ("cat", categorical_transformer, cat_features),
    ]
)

# 3. Khai báo danh sách các mô hình ứng viên (từ cơ bản đến Ensemble nâng cao)
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    ),
    "LightGBM": LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    ),
}

# 4. Chạy thực nghiệm đồng nhất: 5-Fold CV trên Train + Đánh giá cuối trên Test
kf = KFold(n_splits=5, shuffle=True, random_state=42)
experiment_logs = []

for name, regressor in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])

    # Đánh giá chéo 5-fold trên tập huấn luyện
    cv_scores = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=kf,
        scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"),
    )

    # Huấn luyện toàn bộ X_train và kiểm thử trên X_test
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    experiment_logs.append(
        {
            "Model": name,
            "CV_MAE": round(-cv_scores["test_neg_mean_absolute_error"].mean(), 3),
            "CV_RMSE": round(-cv_scores["test_neg_root_mean_squared_error"].mean(), 3),
            "Test_MAE": round(mean_absolute_error(y_test, y_pred), 3),
            "Test_RMSE": round(root_mean_squared_error(y_test, y_pred), 3),
            "Test_R2": round(r2_score(y_test, y_pred), 4),
        }
    )

results_table = pd.DataFrame(experiment_logs)
print(results_table.to_string(index=False))
