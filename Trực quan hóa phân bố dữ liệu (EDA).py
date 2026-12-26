import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.05)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Biểu đồ 1: Phân bố Giá bán / Đơn giá theo Diện tích (Scatter + Trendline)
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

# Biểu đồ 2: Phân bố Đơn giá (triệu/m²) theo Quận/Huyện (Boxplot sắp xếp theo trung vị)
order_districts = df.groupby("district")["price_per_sqm"].median().sort_values(ascending=False).index
sns.boxplot(
    data=df,
    x="price_per_sqm",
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
plt.savefig("eda_price_area_district.png", dpi=300)
plt.show()
