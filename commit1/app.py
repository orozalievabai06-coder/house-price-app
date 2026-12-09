"""응용 SW: 저장된 모델(house_model.joblib)을 불러와 주택 구매 도우미 CLI 를 실행한다.

기능 1) 주택 가격 예측
기능 2) 월 대출 상환액 계산
기능 3) 가격 적정성 평가
"""
import joblib
import pandas as pd

from features import RAW_COLS, add_features

MODEL_PATH = "house_model.joblib"
PRESETS = {  # 지역 선택 시 위도/경도 자동 입력
    "1": ("샌프란시스코", 37.77, -122.42),
    "2": ("로스앤젤레스", 34.05, -118.24),
    "3": ("샌디에이고", 32.72, -117.16),
    "4": ("새크라멘토", 38.58, -121.49),
    "5": ("직접 입력", None, None),
}


def ask_float(msg, lo=None, hi=None):
    while True:
        try:
            v = float(input(msg).replace(",", ""))
        except ValueError:
            print("  ! 숫자를 입력하세요.")
            continue
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            print(f"  ! {lo}~{hi} 범위로 입력하세요.")
            continue
        return v


def ask_house():
    """주택 정보를 입력받아 모델 입력 DataFrame 으로 변환한다."""
    print("\n지역을 선택하세요.")
    for k, (n, _, _) in PRESETS.items():
        print(f"  {k}. {n}")
    c = input("선택: ").strip()
    name, lat, lon = PRESETS.get(c, PRESETS["5"])
    if lat is None:
        lat = ask_float("위도 (32.5~42.0): ", 32.5, 42.0)
        lon = ask_float("경도 (-124.4~-114.1): ", -124.4, -114.1)
    row = {
        "MedInc": ask_float("지역 중위소득 (만 달러 단위, 예: 4.0=연 4만 달러): ", 0.5, 15),
        "HouseAge": ask_float("주택 연식 (년): ", 1, 100),
        "AveRooms": ask_float("가구당 평균 방 수: ", 1, 15),
        "AveBedrms": ask_float("가구당 평균 침실 수: ", 0.5, 5),
        "Population": ask_float("지역 인구: ", 3, 40000),
        "AveOccup": ask_float("가구당 평균 거주 인원: ", 0.5, 10),
        "Latitude": lat,
        "Longitude": lon,
    }
    return pd.DataFrame([row])[RAW_COLS]


def predict_price(bundle, house):
    return float(bundle["model"].predict(add_features(house))[0])


# ---------------------------------------------------------------- 기능 1
def feature_predict(bundle):
    """기능 1: 주택 정보를 입력하면 예상 가격과 오차 범위를 알려준다."""
    house = ask_house()
    price = predict_price(bundle, house)
    rmse = bundle["rmse"]
    print(f"\n예상 주택 가격: ${price:,.0f}")
    print(f"예상 범위(±1 RMSE): ${max(price - rmse, 0):,.0f} ~ ${price + rmse:,.0f}")
    return price


def main():
    try:
        bundle = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("모델 파일이 없습니다. 먼저 `python model.py` 를 실행하세요.")
        return
    menu = {"1": feature_predict}
    while True:
        print("\n===== 캘리포니아 주택 구매 도우미 =====")
        print("1. 주택 가격 예측\n0. 종료")
        c = input("메뉴 선택: ").strip()
        if c == "0":
            print("종료합니다.")
            break
        if c in menu:
            menu[c](bundle)
        else:
            print("  ! 0 또는 1 을 선택하세요.")


if __name__ == "__main__":
    main()
