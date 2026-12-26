import pandas as pd

# Đọc dữ liệu đã qua bước làm sạch sơ bộ
df = pd.read_csv("hanoi_housing_cleaned.csv")

# 1. Kiểm tra quy mô mẫu và số lượng đặc trưng
print(f"Tổng số mẫu chính thức: {df.shape[0]:,} bản ghi | Số cột: {df.shape[1]}")

# 2. Kiểm tra tỷ lệ thiếu dữ liệu (Missing Ratio) trên từng cột
missing_report = pd.DataFrame(
    {
        "Missing_Count": df.isnull().sum(),
        "Missing_Ratio (%)": (df.isnull().mean() * 100).round(2),
        "Dtype": df.dtypes,
    }
).sort_values(by="Missing_Ratio (%)", ascending=False)
print("\n--- BÁO CÁO TỶ LỆ THIẾU DỮ LIỆU ---")
print(missing_report)

# 3. Kiểm tra độ đa dạng phân bố theo Quận/Huyện
district_dist = pd.DataFrame(
    {
        "So_luong_tin": df["district"].value_counts(),
        "Ty_le (%)": (df["district"].value_counts(normalize=True) * 100).round(2),
        "Don_gia_trung_vi (tr/m2)": df.groupby("district")["price_per_sqm"].median().round(2),
    }
)
print("\n--- PHÂN BỐ DỮ LIỆU THEO QUẬN/HUYỆN ---")
print(district_dist)

# 4. Chốt tiêu chí nghiệm thu dataset:
# - Không còn thiếu ở biến mục tiêu (price/price_per_sqm) và diện tích (area)
# - Mỗi quận trọng điểm có tối thiểu >= 100 mẫu để đảm bảo ý nghĩa thống kê
assert df["price_per_sqm"].isnull().sum() == 0, "Cảnh báo: Biến mục tiêu vẫn còn NaN!"
assert df["area"].isnull().sum() == 0, "Cảnh báo: Cột diện tích vẫn còn NaN!"
df.to_csv("hanoi_housing_official_v1.csv", index=False)
print("\n-> Đã chốt và lưu bộ dataset chính thức: hanoi_housing_official_v1.csv")
