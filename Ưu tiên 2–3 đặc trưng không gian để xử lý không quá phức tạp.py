import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2):
    """Tính khoảng cách Haversine (km) giữa hai tọa độ địa lý."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def add_spatial_features(df):
    # 1. Khoảng cách tới trung tâm Hồ Hoàn Kiếm
    HOAN_KIEM = (21.0285, 105.8542)
    df["dist_to_center_km"] = haversine_km(df["lat"], df["lon"], HOAN_KIEM[0], HOAN_KIEM[1])

    # 2. Khoảng cách tới nút giao/trục trung tâm quận gần nhất
    major_hubs = [
        (21.0285, 105.8542),  # Hoàn Kiếm
        (21.0368, 105.7826),  # Cầu Giấy / Xuân Thủy
        (21.0031, 105.8201),  # Ngã Tư Sở
        (21.0168, 105.7839),  # Mỹ Đình / Phạm Hùng
        (20.9715, 105.7788),  # Hà Đông / Quang Trung
    ]
    dists = np.column_stack([haversine_km(df["lat"], df["lon"], h[0], h[1]) for h in major_hubs])
    df["dist_to_nearest_hub_km"] = dists.min(axis=1)

    # 3. Phân cấp khả năng tiếp cận đường/ngõ
    def encode_access(row):
        if row.get("is_street_front", 0) == 1:
            return 3
        w = row.get("alley_width", 0)
        if w >= 4.5:
            return 2
        elif w >= 2.5:
            return 1
        return 0

    df["alley_access_level"] = df.apply(encode_access, axis=1)
    return df
