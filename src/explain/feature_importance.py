"""Trích xuất feature importance (cây) và giải thích SHAP cho mô hình bất kỳ."""

import pandas as pd


def extract_feature_importance(fitted_pipeline, top_n: int = 12) -> pd.DataFrame:
    """Trích xuất feature_importances_ nếu mô hình hỗ trợ; trả về bảng rỗng nếu không."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    model = fitted_pipeline.named_steps["model"]
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        print(f"{type(model).__name__} không có feature_importances_; dùng SHAP thay thế.")
        return pd.DataFrame(columns=["feature", "importance"])

    df_imp = (
        pd.DataFrame(
            {"feature": preprocessor.get_feature_names_out(), "importance": importances}
        )
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return df_imp


def explain_with_shap(fitted_pipeline, X_sample: pd.DataFrame, top_n: int = 12):
    """Giải thích đóng góp đặc trưng bằng SHAP (hỗ trợ cả LinearRegression)."""
    import shap

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    model = fitted_pipeline.named_steps["model"]
    X_transformed = preprocessor.transform(X_sample)
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, X_transformed)
    else:
        explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_transformed)
    mean_abs = (
        pd.Series(abs(shap_values).mean(axis=0), index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    mean_abs.columns = ["feature", "mean_abs_shap"]
    return mean_abs
