"""Bước EDA: phân bố tổng giá theo diện tích và đơn giá theo quận/huyện."""

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import EDA_FIGURE, TARGET, ensure_dirs


def plot_eda(df: pd.DataFrame, output_path=None) -> None:
    """Vẽ và lưu 2 biểu đồ EDA chuẩn."""
    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.scatterplot(
        data=df,
        x="area",
        y="price",
        alpha=0.35,
        color="#1f77b4",
        edgecolor=None,
        ax=axes[0],
    )
    sns.regplot(
        data=df,
        x="area",
        y="price",
        scatter=False,
        color="#d62728",
        line_kws={"label": "Xu hướng tuyến tính"},
        ax=axes[0],
    )
    axes[0].set_title("Tương quan Tổng giá bán theo Diện tích đất", fontweight="bold")
    axes[0].set_xlabel("Diện tích (m²)")
    axes[0].set_ylabel("Tổng giá bán (Tỷ VNĐ)")
    axes[0].legend()

    order_districts = (
        df.groupby("district")[TARGET].median().sort_values(ascending=False).index
    )
    sns.boxplot(
        data=df,
        x=TARGET,
        y="district",
        order=order_districts,
        palette="viridis",
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Phân bố Đơn giá nhà riêng theo Quận/Huyện (triệu/m²)", fontweight="bold")
    axes[1].set_xlabel("Đơn giá (Triệu VNĐ/m²)")
    axes[1].set_ylabel("Quận / Huyện")

    plt.tight_layout()
    ensure_dirs()
    target = output_path or EDA_FIGURE
    fig.savefig(target, dpi=300)
    plt.close(fig)
    print(f"Đã lưu biểu đồ EDA -> {target}")
