"""Hàm đánh giá đồng nhất MAE / RMSE / R2 cho mọi mô hình."""

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def evaluate_regression_model(model_name: str, y_true, y_pred) -> dict:
    """Tính toán đồng nhất MAE, RMSE, R2 trên cùng tập kiểm thử."""
    return {
        "Model": model_name,
        "MAE": round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE": round(root_mean_squared_error(y_true, y_pred), 4),
        "R2": round(r2_score(y_true, y_pred), 4),
    }
