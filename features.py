"""모델 생성(model.py)과 응용 SW(app.py)가 공유하는 특성 공학 함수."""
import numpy as np
import pandas as pd

RAW_COLS = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]

# 캘리포니아 주요 도시 (위도, 경도)
CITIES = {
    "SanFrancisco": (37.77, -122.42),
    "LosAngeles": (34.05, -118.24),
    "SanDiego": (32.72, -117.16),
    "SanJose": (37.34, -121.89),
    "Sacramento": (38.58, -121.49),
}


def _haversine(lat1, lon1, lat2, lon2):
    """두 지점 사이 거리(km)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """원본 8개 특성에 파생 변수를 추가한다."""
    out = df[RAW_COLS].copy()
    out["BedroomRatio"] = out["AveBedrms"] / out["AveRooms"]
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"]
    dists = []
    for name, (la, lo) in CITIES.items():
        out[f"Dist_{name}"] = _haversine(out["Latitude"], out["Longitude"], la, lo)
        dists.append(out[f"Dist_{name}"])
    out["DistNearestCity"] = np.minimum.reduce(dists)
    return out
