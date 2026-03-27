
from pathlib import Path
import json, pickle
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# ---- vẽ không cần GUI ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==== Tùy chọn ====
USE_CTX_THRESHOLDS   = True
USE_HEURISTIC_FUSION = True
# Mục tiêu precision lớp 1 cho điểm làm việc (có thể đổi theo nhu cầu)
PRECISION_TARGET = {"LED": 0.70, "FAN": 0.70}
# ===================

if USE_HEURISTIC_FUSION:
    from heuristic import LedRules, FanRules, led_delta, fan_delta
    LED_RULES, FAN_RULES = LedRules(), FanRules()

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
REPORT_PATH = MODEL_DIR / "eval_report.json"
PLOT_DIR = MODEL_DIR / "plots"; PLOT_DIR.mkdir(exist_ok=True, parents=True)

# ---------- Load RAW features ----------
X_raw = pd.read_csv(DATA_DIR / "user_habits_features.csv")
y_led = pd.read_csv(DATA_DIR / "y_led.csv")["y_led"].astype(int)
y_fan = pd.read_csv(DATA_DIR / "y_fan.csv")["y_fan"].astype(int)
assert len(X_raw) == len(y_led) == len(y_fan), "Kích thước X / y không khớp!"

# ---------- Load model bundles ----------
def load_bundle(name: str):
    with open(MODEL_DIR / f"knn_{name.lower()}.pkl", "rb") as f:
        bundle = pickle.load(f)
    assert isinstance(bundle, dict) and all(k in bundle for k in ("pipeline","threshold","features")), \
        f"Bundle {name} thiếu keys cần thiết."
    pipe: Pipeline = bundle["pipeline"]
    th: float = float(bundle["threshold"])
    feats = list(bundle["features"])
    ctx_th = bundle.get("ctx_thresholds", None)
    return pipe, th, feats, ctx_th

PIPE_LED, TH_LED, FEATS_LED, CTX_LED = load_bundle("LED")
PIPE_FAN, TH_FAN, FEATS_FAN, CTX_FAN = load_bundle("FAN")

def align_features(X: pd.DataFrame, needed_cols: list[str]) -> pd.DataFrame:
    X2 = pd.DataFrame({c: (X[c] if c in X.columns else 0.0) for c in needed_cols})
    return X2[needed_cols].astype(float)

X_led = align_features(X_raw, FEATS_LED)
X_fan = align_features(X_raw, FEATS_FAN)

# ---------- Plot helpers ----------
def _save_confusion(cm: np.ndarray, name: str):
    cm_csv = MODEL_DIR / f"{name.lower()}_confusion_matrix.csv"
    pd.DataFrame(cm, index=["actual_0","actual_1"], columns=["pred_0","pred_1"]).to_csv(cm_csv)
    plt.figure(figsize=(3.6, 3.6))
    plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, int(v), ha="center", va="center")
    plt.title(f"{name} — Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.xticks([0,1], ["0","1"]); plt.yticks([0,1], ["0","1"])
    plt.tight_layout()
    cm_png = PLOT_DIR / f"{name.lower()}_confusion_matrix.png"
    plt.savefig(cm_png); plt.close()
    return (cm_png.as_posix(), cm_csv.as_posix())

def plot_confidence_hist(conf, y_true, name):
    conf = np.asarray(conf, float); y_true = np.asarray(y_true, int)
    plt.figure(figsize=(5, 3.4))
    plt.hist(conf[y_true==0], bins=20, alpha=0.6, label="y=0", density=True)
    plt.hist(conf[y_true==1], bins=20, alpha=0.6, label="y=1", density=True)
    plt.title(f"{name} — Neighbor confidence")
    plt.xlabel("confidence"); plt.ylabel("density"); plt.legend()
    out = PLOT_DIR / f"{name.lower()}_confidence_hist.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    return out.as_posix()

def plot_prediction_distribution(p1, conf, y_true, name):
    y_true = np.asarray(y_true, int)
    if p1 is not None:
        p1 = np.asarray(p1, float); conf = np.asarray(conf, float)
        plt.figure(figsize=(5.2, 4.0))
        plt.scatter(p1[y_true==0], conf[y_true==0], s=14, label="y=0")
        plt.scatter(p1[y_true==1], conf[y_true==1], s=14, label="y=1")
        plt.xlabel("proba(class=1)"); plt.ylabel("confidence")
        plt.title(f"{name} — Prediction distribution"); plt.legend()
    else:
        plt.figure(figsize=(5.2, 4.0))
        plt.hist(conf[y_true==0], bins=20, alpha=0.6, label="y=0", density=True)
        plt.hist(conf[y_true==1], bins=20, alpha=0.6, label="y=1", density=True)
        plt.xlabel("confidence"); plt.ylabel("density")
        plt.title(f"{name} — Prediction distribution (confidence only)"); plt.legend()
    out = PLOT_DIR / f"{name.lower()}_prediction_distribution.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    return out.as_posix()

# ---------- Model helpers ----------
def predict_proba_pos(pipe: Pipeline, X_df: pd.DataFrame):
    if hasattr(pipe[-1], "predict_proba"):
        proba = pipe.predict_proba(X_df)
        classes = list(pipe[-1].classes_)
        if 1 in classes and proba.shape[1] >= 2:
            return proba[:, classes.index(1)]
    return None

def preds_with_threshold(pipe: Pipeline, X_df: pd.DataFrame, th: float):
    p1 = predict_proba_pos(pipe, X_df)
    if p1 is None:  # fallback
        return pipe.predict(X_df).astype(int), None
    return (p1 >= th).astype(int), p1

def neighbor_confidence(pipe: Pipeline, X_df: pd.DataFrame):
    try:
        Z = pipe[:-1].transform(X_df)
    except Exception:
        Z = X_df.values
    knn: KNeighborsClassifier = pipe[-1]
    idx = knn.kneighbors(Z, return_distance=False)
    y_neighbors = knn._y
    votes = knn.predict(Z)
    return np.array([(y_neighbors[i] == votes[r]).mean() for r, i in enumerate(idx)], dtype=float)

def summarize_split(y_true, y_pred, name="LED"):
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"\n===== {name} — HOLDOUT =====")
    print("Class dist (y_true):", {int(c): int((y_true == c).sum()) for c in np.unique(y_true)})
    print(f"Accuracy: {acc:.4f} | F1-macro: {f1_macro:.4f}")
    print("Per-class (label 0,1):")
    print(f"  Precision: {pr[0]:.3f}, {pr[1]:.3f}")
    print(f"  Recall:    {rc[0]:.3f}, {rc[1]:.3f}")
    print(f"  F1:        {f1[0]:.3f}, {f1[1]:.3f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:\n", cm)

    cm_png, cm_csv = _save_confusion(cm, name)
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "precision_0": float(pr[0]), "precision_1": float(pr[1]),
        "recall_0": float(rc[0]),   "recall_1": float(rc[1]),
        "f1_0": float(f1[0]),       "f1_1": float(f1[1]),
        "cm": cm.tolist(),
        "cm_png": cm_png,
        "cm_csv": cm_csv
    }

def try_auc(y_true, proba, name):
    if proba is not None and len(np.unique(y_true)) == 2:
        try:
            auc = roc_auc_score(y_true, proba)
            print(f"{name} ROC-AUC (holdout): {auc:.4f}")
            return float(auc)
        except Exception as e:
            print(f"{name} ROC-AUC: không tính được ({e})")
    else:
        print(f"{name} ROC-AUC: bỏ qua (không có proba hoặc test 1 lớp)")
    return None

def maybe_ctx_threshold(bundle_ctx: dict | None, row_raw: pd.Series, default_th: float, label="LED"):
    if not (USE_CTX_THRESHOLDS and bundle_ctx):
        return default_th
    if label == "LED":
        if "is_night" in row_raw.index:
            is_night = bool(int(row_raw["is_night"]))
            if is_night and bundle_ctx.get("night") is not None:  return float(bundle_ctx["night"])
            if (not is_night) and bundle_ctx.get("day") is not None: return float(bundle_ctx["day"])
        if "hour" in row_raw.index:
            h = int(row_raw["hour"]); night = (h >= 18) or (h < 6)
            if night and bundle_ctx.get("night") is not None: return float(bundle_ctx["night"])
            if (not night) and bundle_ctx.get("day") is not None: return float(bundle_ctx["day"])
    elif label == "FAN":
        if "hot_or_humid" in row_raw.index:
            hot = bool(int(row_raw["hot_or_humid"]))
            if hot and bundle_ctx.get("hot_humid") is not None: return float(bundle_ctx["hot_humid"])
            if (not hot) and bundle_ctx.get("normal") is not None: return float(bundle_ctx["normal"])
    return default_th

def make_refit_pipe(params):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(**params)),
    ])

# ---------- NEW: Threshold sweep & chọn điểm làm việc ----------
def sweep_thresholds(y_true, p1, name, out_dir=MODEL_DIR):
    thr = np.linspace(0.0, 1.0, 101)
    rows = []
    for t in thr:
        pred = (p1 >= t).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(y_true, pred, labels=[0,1], zero_division=0)
        rows.append({
            "threshold": float(t),
            "precision_0": float(pr[0]), "recall_0": float(rc[0]), "f1_0": float(f1[0]),
            "precision_1": float(pr[1]), "recall_1": float(rc[1]), "f1_1": float(f1[1]),
            "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, pred)),
        })
    df = pd.DataFrame(rows)
    csv_path = out_dir / f"precision_recall_by_threshold_{name.lower()}.csv"
    df.to_csv(csv_path, index=False)

    # chọn theo best F1-macro
    idx_f1 = df["f1_macro"].idxmax()
    best_f1 = df.loc[idx_f1].to_dict()

    # chọn theo precision mục tiêu (lớp 1) — FIX: dùng .loc thay vì .iloc
    goal = PRECISION_TARGET.get(name.upper(), 0.7)
    df2 = df[df["precision_1"] >= goal].dropna(subset=["precision_1","recall_1"])

    best_p = None
    if not df2.empty:
        best_p = df2.sort_values("recall_1", ascending=False).iloc[0].to_dict()

    print(f"\n[{name}] Sweep saved → {csv_path.name}")
    print(f"[{name}] Best-F1: th={best_f1['threshold']:.2f} | F1m={best_f1['f1_macro']:.3f} | P1={best_f1['precision_1']:.3f} | R1={best_f1['recall_1']:.3f}")
    if best_p:
        print(f"[{name}] Best-Precision≥{goal:.2f}: th={best_p['threshold']:.2f} | P1={best_p['precision_1']:.3f} | R1={best_p['recall_1']:.3f} | F1m={best_p['f1_macro']:.3f}")
    else:
        print(f"[{name}] Không đạt precision_1 ≥ {goal:.2f} ở bất kỳ ngưỡng nào.")
    return csv_path.as_posix(), best_f1, best_p

def refit_and_eval(bundle_pipe, bundle_th, bundle_ctx, X, X_full_raw, y, name="LED"):
    # 80/20 giữ thứ tự
    split = int(round(0.8 * len(X)))
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    Y_tr, Y_te = y.iloc[:split], y.iloc[split:]
    RAW_te = X_full_raw.iloc[split:]

    # lấy hyperparams từ bundle
    knn: KNeighborsClassifier = bundle_pipe[-1]
    params = {"n_neighbors": knn.n_neighbors, "weights": knn.weights, "metric": knn.metric}

    refit_pipe = make_refit_pipe(params)
    if refit_pipe[-1].n_neighbors > len(X_tr):
        k_new = max(1, min(len(X_tr), 2*(len(X_tr)//2)-1))
        print(f"[{name}] k={refit_pipe[-1].n_neighbors} > train={len(X_tr)} → dùng k={k_new}")
        refit_pipe[-1].set_params(n_neighbors=k_new)
    refit_pipe.fit(X_tr, Y_tr)

    # proba / predictions cơ bản
    base_pred, base_p1 = preds_with_threshold(refit_pipe, X_te, bundle_th)

    # ctx-thresholds theo từng hàng test (nếu bật)
    if base_p1 is not None and (USE_CTX_THRESHOLDS and (bundle_ctx or {})):
        ths = np.array([maybe_ctx_threshold(bundle_ctx, RAW_te.iloc[i], bundle_th, name)
                        for i in range(len(RAW_te))], dtype=float)
        y_pred_ctx = (base_p1 >= ths).astype(int)
        p1_ctx = base_p1
    else:
        y_pred_ctx, p1_ctx = base_pred, base_p1

    # (tùy) heuristic fusion
    if USE_HEURISTIC_FUSION and p1_ctx is not None:
        p1_fused = p1_ctx.copy()
        def get(col, i, default=0.0): return float(RAW_te.iloc[i][col]) if col in RAW_te.columns else default
        for i in range(len(RAW_te)):
            if name == "LED":
                d, _ = led_delta(get("light", i), int(get("motion", i)), get("motion_sum_30m", i),
                                 int(RAW_te.iloc[i]["hour"]) if "hour" in RAW_te.columns else 12, LED_RULES)
            else:
                d, _ = fan_delta(get("temperature", i), get("humidity", i), int(get("motion", i)), FAN_RULES)
            # logit-fusion
            p = np.clip(p1_fused[i], 1e-6, 1-1e-6)
            p1_fused[i] = 1/(1+np.exp(-(np.log(p/(1-p))+d)))
        # chọn threshold (vẫn xét ctx nếu có)
        if USE_CTX_THRESHOLDS and (bundle_ctx or {}):
            ths = np.array([maybe_ctx_threshold(bundle_ctx, RAW_te.iloc[i], bundle_th, name)
                            for i in range(len(RAW_te))], dtype=float)
        else:
            ths = np.full(len(RAW_te), bundle_th, dtype=float)
        y_eval_pred = (p1_fused >= ths).astype(int)
        p1_for_auc = p1_fused
    else:
        y_eval_pred = y_pred_ctx
        p1_for_auc = p1_ctx

    # ---- Báo cáo & đồ thị chính ----
    report = summarize_split(Y_te, y_eval_pred, name)
    conf = neighbor_confidence(refit_pipe, X_te)
    auc = try_auc(Y_te, p1_for_auc, name)

    # Sweep threshold & export CSV (nếu có proba)
    sweep_csv, best_f1, best_p = None, None, None
    if p1_for_auc is not None:
        sweep_csv, best_f1, best_p = sweep_thresholds(Y_te.values, p1_for_auc, name, MODEL_DIR)

    # CSV phân bố + hai biểu đồ bổ sung
    dist_df = pd.DataFrame({
        "y_true": Y_te.values,
        "y_pred": y_eval_pred,
        "confidence": conf,
        "proba": p1_for_auc if p1_for_auc is not None else np.nan
    })
    dist_csv = MODEL_DIR / f"{name.lower()}_prediction_distribution.csv"
    dist_df.to_csv(dist_csv, index=False)
    conf_png = plot_confidence_hist(conf, Y_te.values, name)
    pred_png = plot_prediction_distribution(p1_for_auc, conf, Y_te.values, name)

    report.update({
        "confidence_mean": float(np.nanmean(conf)),
        "confidence_p25": float(np.nanpercentile(conf, 25)),
        "confidence_p50": float(np.nanpercentile(conf, 50)),
        "confidence_p75": float(np.nanpercentile(conf, 75)),
        "roc_auc": auc,
        "dist_csv": dist_csv.as_posix(),
        "confidence_hist_png": conf_png,
        "prediction_distribution_png": pred_png,
        "ctx_thresholds_used": bool(USE_CTX_THRESHOLDS and (bundle_ctx or {})),
        "heuristic_fusion_used": bool(USE_HEURISTIC_FUSION),
        "sweep_csv": sweep_csv,
        "best_f1_operating_point": best_f1,
        "best_precision_target_point": best_p,
        "precision_target": PRECISION_TARGET.get(name.upper(), None),
    })
    return report

def quick_cv_from_bundle(bundle_pipe, bundle_th, X, y, name="LED", n_splits=2):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    f1m_list, acc_list = [], []
    knn: KNeighborsClassifier = bundle_pipe[-1]
    params = {"n_neighbors": knn.n_neighbors, "weights": knn.weights, "metric": knn.metric}
    for _, (tr, va) in enumerate(tscv.split(X), 1):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva = y.iloc[tr], y.iloc[va]
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()),
                         ("knn", KNeighborsClassifier(**params))])
        if pipe[-1].n_neighbors > len(Xtr):
            continue
        pipe.fit(Xtr, ytr)
        pred, _ = preds_with_threshold(pipe, Xva, bundle_th)
        f1m_list.append(f1_score(yva, pred, average="macro", zero_division=0))
        acc_list.append(accuracy_score(yva, pred))
    if f1m_list:
        print(f"\n{name} CV(TimeSeriesSplit={n_splits}) F1-macro={np.mean(f1m_list):.4f} | Acc={np.mean(acc_list):.4f}")
        return {"f1_macro": float(np.mean(f1m_list)), "accuracy": float(np.mean(acc_list))}
    print(f"\n{name} CV: không đủ điều kiện để tính.")
    return None

def main():
    print("Samples:", len(X_raw))
    results = {}
    led_report = refit_and_eval(PIPE_LED, TH_LED, CTX_LED, X_led, X_raw, y_led, "LED")
    led_cv = quick_cv_from_bundle(PIPE_LED, TH_LED, X_led, y_led, "LED", n_splits=2)
    results["led"] = {"holdout": led_report, "cv": led_cv}

    fan_report = refit_and_eval(PIPE_FAN, TH_FAN, CTX_FAN, X_fan, X_raw, y_fan, "FAN")
    fan_cv = quick_cv_from_bundle(PIPE_FAN, TH_FAN, X_fan, y_fan, "FAN", n_splits=2)
    results["fan"] = {"holdout": fan_report, "cv": fan_cv}

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n✅ Saved report →", REPORT_PATH)

if __name__ == "__main__":
    main()
