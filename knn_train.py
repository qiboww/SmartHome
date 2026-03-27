

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True, parents=True)

# ---------- Load RAW features ----------
X = pd.read_csv(DATA_DIR / "user_habits_features.csv")
y_led = pd.read_csv(DATA_DIR / "y_led.csv")["y_led"].astype(int)
y_fan = pd.read_csv(DATA_DIR / "y_fan.csv")["y_fan"].astype(int)

# Giữ đúng thứ tự cột nếu đã lưu trước đó
scaler_info_path = MODEL_DIR / "scalers.pkl"
feature_columns = list(X.columns)
if scaler_info_path.exists():
    try:
        with open(scaler_info_path, "rb") as f:
            sc = pickle.load(f)
        cols = sc.get("feature_columns")
        if cols:
            feature_columns = [c for c in cols if c in X.columns]
            X = X[feature_columns]
    except Exception:
        pass

n = len(X)
print(f"Số mẫu: {n}")
if n < 10:
    print("⚠️ Dữ liệu còn ít — nên thu thêm /user_habits để model ổn định hơn.")

def print_label_stats(name, y):
    dist = y.value_counts().sort_index().to_dict()
    print(f"{name} label distribution:", {int(k): int(v) for k, v in dist.items()})

print_label_stats("LED", y_led)
print_label_stats("FAN", y_fan)

# ---------- Helpers ----------
def min_train_in_tscv(n_splits, X_df):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    return min(len(tr) for tr, _ in tscv.split(X_df))

def k_candidates(min_train_fold):
    # Ưu tiên số lẻ + vài k nhỏ; cap theo kích thước fold train nhỏ nhất
    base = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15]
    kmax = max(1, min(15, int(min_train_fold)))
    ks = [k for k in base if 1 <= k <= kmax]
    return ks or [1]

def sweep_threshold(y_true, p1):
    # Quét 0.20 → 0.80, chọn theo F1-macro
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.20, 0.80, 31):
        pred = (p1 >= th).astype(int)
        f1m = f1_score(y_true, pred, average="macro", zero_division=0)
        if f1m > best_f1:
            best_f1, best_th = f1m, float(th)
    return best_th, best_f1

def ctx_threshold(pipe, X_df, y, mask):
    """Tìm threshold tốt nhất cho một bối cảnh (mask) nếu predict_proba có sẵn."""
    if mask is None or not np.any(mask):
        return None
    knn = pipe[-1]
    if not hasattr(knn, "predict_proba"):
        return None
    proba = pipe.predict_proba(X_df[mask])
    classes = list(knn.classes_) if hasattr(knn, "classes_") else [0, 1]
    if (1 not in classes) or (proba.shape[1] < 2):
        return None
    p1 = proba[:, classes.index(1)]
    th, _ = sweep_threshold(y[mask].values, p1)
    return th

def make_knn_pipeline(n_neighbors=1, weights="uniform", metric="euclidean"):
    # Thêm Imputer(median) để xử lý NaN (do các cột lag tạo ra ở đầu chuỗi)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric)
    )

def tune_and_train(X_df, y, label_name):
    if len(X_df) <= 3:
        print(f"ℹ️ {label_name}: quá ít mẫu → train k=1 (no CV).")
        pipe = make_knn_pipeline(1, "uniform", "euclidean")
        pipe.fit(X_df, y)
        return pipe, {"k": 1, "weights": "uniform", "metric": "euclidean",
                      "f1_macro": None, "acc": None, "th_med": 0.5, "th_std": 0.0}, []

    n_splits = 3
    tscv = TimeSeriesSplit(n_splits=n_splits)
    kmax_fold = min_train_in_tscv(n_splits, X_df)
    ks = k_candidates(kmax_fold)

    trials = []
    best = None
    best_score = -1.0

    for k in ks:
        for weights in ["uniform", "distance"]:
            for metric in ["euclidean", "manhattan"]:
                f1m_list, acc_list, th_list = [], [], []
                valid = True
                for tr, va in tscv.split(X_df):
                    if k > len(tr):
                        valid = False
                        break
                    Xtr, Xva = X_df.iloc[tr], X_df.iloc[va]
                    ytr, yva = y.iloc[tr], y.iloc[va]

                    pipe = make_knn_pipeline(k, weights, metric)
                    pipe.fit(Xtr, ytr)

                    knn = pipe[-1]
                    if hasattr(knn, "predict_proba"):
                        proba = pipe.predict_proba(Xva)
                        classes = list(knn.classes_) if hasattr(knn, "classes_") else [0, 1]
                        if 1 in classes and proba.shape[1] >= 2:
                            pos_idx = classes.index(1)
                            p1 = proba[:, pos_idx]
                            th, _ = sweep_threshold(yva.values, p1)
                            pred = (p1 >= th).astype(int)
                        else:
                            pred = pipe.predict(Xva); th = 0.5
                    else:
                        pred = pipe.predict(Xva); th = 0.5

                    f1m_list.append(f1_score(yva, pred, average="macro", zero_division=0))
                    acc_list.append(accuracy_score(yva, pred))
                    th_list.append(th)

                if not valid or not f1m_list:
                    continue

                th_med = float(np.median(th_list))
                trial = {
                    "k": k, "weights": weights, "metric": metric,
                    "f1_macro": float(np.mean(f1m_list)),
                    "acc": float(np.mean(acc_list)),
                    "th_med": th_med,
                    "th_std": float(np.std(th_list)),
                }
                trials.append(trial)

                if trial["f1_macro"] > best_score:
                    best_score = trial["f1_macro"]; best = trial

    if best is None:
        best = {"k": 1, "weights": "uniform", "metric": "euclidean",
                "f1_macro": None, "acc": None, "th_med": 0.5, "th_std": 0.0}

    final_pipe = make_knn_pipeline(best["k"], best["weights"], best["metric"])
    final_pipe.fit(X_df, y)

    return final_pipe, best, trials

def build_ctx_thresholds(pipe, X_df, y):
    """
    Tạo ngưỡng theo bối cảnh nếu có các cột:
      - LED:  is_night
      - FAN:  hot_or_humid
    Trả về dict (có thể rỗng).
    """
    ctx = {}
    cols = set(X_df.columns)

    if "is_night" in cols:
        night_mask = (X_df["is_night"] == 1).values
        day_mask   = ~night_mask
        th_night = ctx_threshold(pipe, X_df, y, night_mask)
        th_day   = ctx_threshold(pipe, X_df, y, day_mask)
        if th_night is not None: ctx["night"] = float(th_night)
        if th_day   is not None: ctx["day"]   = float(th_day)

    if "hot_or_humid" in cols:
        hot_mask = (X_df["hot_or_humid"] == 1).values
        normal_mask = ~hot_mask
        th_hot  = ctx_threshold(pipe, X_df, y, hot_mask)
        th_norm = ctx_threshold(pipe, X_df, y, normal_mask)
        if th_hot  is not None: ctx["hot_humid"] = float(th_hot)
        if th_norm is not None: ctx["normal"]    = float(th_norm)

    return ctx

def run_one(X_df, target, name):
    pipe, best, trials = tune_and_train(X_df, target, name)
    th_global = best.get("th_med", 0.5)
    ctx_th = build_ctx_thresholds(pipe, X_df, target)

    bundle = {
        "pipeline": pipe,                     # Imputer + Scaler + KNN
        "threshold": float(th_global),        # ngưỡng
        "features": feature_columns,
        "classes_": [0, 1],
        "ctx_thresholds": ctx_th              # có thể rỗng nếu không có cột ngữ cảnh
    }
    with open(MODEL_DIR / f"knn_{name.lower()}.pkl", "wb") as f:
        pickle.dump(bundle, f)
    return best, trials, ctx_th

best_led, trials_led, ctx_led = run_one(X, y_led, "LED")
best_fan, trials_fan, ctx_fan = run_one(X, y_fan, "FAN")

meta = {
    "n_samples": int(n),
    "feature_columns": feature_columns,
    "best": {"led": best_led, "fan": best_fan},
    "ctx_thresholds": {"led": ctx_led, "fan": ctx_fan},
    "cv": {"led": trials_led, "fan": trials_fan},
    "note": "RAW features + SimpleImputer(median) + StandardScaler; TSCV=3; threshold sweep 0.20–0.80; global threshold dùng median; ctx_thresholds nếu features hỗ trợ.",
}
with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("✅ Saved: models/knn_led.pkl, models/knn_fan.pkl  (bundle: pipeline+threshold+features[+ctx_thresholds])")
print("Best params:", meta["best"])
if ctx_led or ctx_fan:
    print("Ctx thresholds:", meta["ctx_thresholds"])
