"""모델 생성 코드: 캘리포니아 주택 가격 회귀 모델을 학습하고 joblib 로 저장한다.

실행: python model.py
산출물: house_model.joblib, results/model_comparison.csv, results/pred_vs_actual.png
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import add_features

RANDOM_STATE = 42
MODEL_PATH = "house_model.joblib"


def load_data():
    """1990년 미국 인구조사 기반 캘리포니아 주택 데이터 (블록 그룹 단위)."""
    d = fetch_california_housing(as_frame=True)
    return d.data, d.target * 100_000  # 단위: 달러


def main():
    os.makedirs("results", exist_ok=True)
    X_raw, y = load_data()
    print(f"데이터 크기: {X_raw.shape}, 결측치: {int(X_raw.isna().sum().sum())}")

    # 이상치: 방 수/인구 극단값 제거 (상위 0.5%)
    keep = (X_raw["AveRooms"] < X_raw["AveRooms"].quantile(0.995)) & \
           (X_raw["AveOccup"] < X_raw["AveOccup"].quantile(0.995)) & \
           (X_raw["AveBedrms"] < X_raw["AveBedrms"].quantile(0.995))
    X_raw, y = X_raw[keep], y[keep]

    X = add_features(X_raw)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    # 1) 여러 알고리즘 비교 (5-fold 교차검증 R²)
    candidates = {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            random_state=RANDOM_STATE),
    }
    rows = []
    for name, m in candidates.items():
        cv = cross_val_score(m, X_tr, y_tr, cv=5, scoring="r2", n_jobs=-1)
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        rows.append({"model": name, "cv_r2": cv.mean(),
                     "test_r2": r2_score(y_te, p),
                     "test_rmse": np.sqrt(mean_squared_error(y_te, p)),
                     "test_mae": mean_absolute_error(y_te, p)})
        print(f"[기본] {name:22s} CV R²={cv.mean():.4f}  Test R²={rows[-1]['test_r2']:.4f}")

    # 2) 최종 후보 하이퍼파라미터 튜닝
    grid = {
        "learning_rate": [0.05, 0.1],
        "max_iter": [300, 600],
        "max_leaf_nodes": [31, 63],
        "min_samples_leaf": [10, 20],
        "l2_regularization": [0.0, 1.0],
    }
    gs = GridSearchCV(HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                      grid, cv=5, scoring="r2", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    best = gs.best_estimator_
    p = best.predict(X_te)
    rows.append({"model": "HistGradientBoosting(tuned)", "cv_r2": gs.best_score_,
                 "test_r2": r2_score(y_te, p),
                 "test_rmse": np.sqrt(mean_squared_error(y_te, p)),
                 "test_mae": mean_absolute_error(y_te, p)})
    print("최적 파라미터:", gs.best_params_)
    print(f"[튜닝] Test R²={rows[-1]['test_r2']:.4f}  "
          f"RMSE=${rows[-1]['test_rmse']:,.0f}  MAE=${rows[-1]['test_mae']:,.0f}")

    pd.DataFrame(rows).to_csv("results/model_comparison.csv", index=False)

    # 3) 저장 (모델 + 메타데이터)
    # 오차 크기를 앱에서 '예측 범위' 안내에 쓰기 위해 RMSE도 함께 저장
    joblib.dump({"model": best, "rmse": rows[-1]["test_rmse"],
                 "r2": rows[-1]["test_r2"], "params": gs.best_params_},
                MODEL_PATH)
    print(f"모델 저장 완료 → {MODEL_PATH}")

    # 4) 시각화
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 5))
        plt.scatter(y_te, p, s=4, alpha=0.3)
        lim = [0, y.max()]
        plt.plot(lim, lim, "r--")
        plt.xlabel("Actual ($)"); plt.ylabel("Predicted ($)")
        plt.title(f"Predicted vs Actual (R2={rows[-1]['test_r2']:.3f})")
        plt.tight_layout(); plt.savefig("results/pred_vs_actual.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
