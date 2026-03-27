import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ============ CẤU HÌNH ============
DATA_DIR  = Path("data");  DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Đặt đúng tên file seed JSON của bạn ở đây:
SEED_PATH = Path("data_seed.json")

SAVE_SCALERS_PATH = MODEL_DIR / "scalers.pkl"
DEVICE_COL = "device_id"

# Ngưỡng merge duy nhất là 10 phút
MERGE_TOLERANCE_MINUTES = 10

# Heuristic “ngưỡng” để sinh features nhị phân
L_BRIGHT = 2200.0
L_DARK   = 3000.0
T_HOT  = 28.0
T_COOL = 26.0
H_HUMID = 65.0
H_DRY   = 50.0
# ==================================

def _is_night(hour: int) -> bool:
    return (hour >= 18) or (hour < 6)

def build_base_features(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Sinh các đặc trưng CƠ BẢN (giữ NGUYÊN tên như bản cũ để tương thích predict):
      - temperature, humidity, light, motion
      - 4 rolling 30': temp_mean_30m, hum_mean_30m, light_mean_30m, motion_sum_30m
      - time: hour, dow, hour_sin, hour_cos
    """
    df = merged_df.copy()

    # Time features theo Asia/Ho_Chi_Minh
    df["hour"] = df["timestamp"].dt.tz_convert("Asia/Ho_Chi_Minh").dt.hour
    df["dow"]  = df["timestamp"].dt.tz_convert("Asia/Ho_Chi_Minh").dt.dayofweek
    df["hour_sin"] = np.sin(df["hour"] * (2 * np.pi / 24))
    df["hour_cos"] = np.cos(df["hour"] * (2 * np.pi / 24))

    feats = pd.DataFrame({
        "temperature":     df["temperature_sensor"].astype(float),
        "humidity":        df["humidity_sensor"].astype(float),
        "light":           df["light_sensor"].astype(float),    # LDR 0..4095, số càng lớn càng tối
        "motion":          df["motion_sensor"].fillna(0).astype(int),

        # ---- 4 feature rolling (30 phút ~ 3 mẫu vì cadence 10') ----
        "temp_mean_30m":   df["temp_mean_30m"].astype(float),
        "hum_mean_30m":    df["hum_mean_30m"].astype(float),
        "light_mean_30m":  df["light_mean_30m"].astype(float),
        "motion_sum_30m":  df["motion_sum_30m"].fillna(0).astype(float),

        "hour":            df["hour"].astype(int),
        "dow":             df["dow"].astype(int),
        "hour_sin":        df["hour_sin"].astype(float),
        "hour_cos":        df["hour_cos"].astype(float),
    })
    return feats

def build_extended_features(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Sinh đặc trưng MỞ RỘNG từ merged (đã có *_sensor & rolling 30’):
      - Lags cho *_sensor: lag1/2/3 (tương ứng ~10’/20’/30’)
      - Deltas: *_sensor - *_mean_30m (light/temp)
      - Heuristic-as-features: is_bright/is_dark/motion_recent/is_night/is_weekend,
        hot_or_humid/cool_and_dry
    """
    df = merged_df.copy()
    df = df.sort_values([DEVICE_COL, "timestamp"]).reset_index(drop=True)

    # Lags theo device (dựa trên cột *_sensor đã merge backward)
    for col in ["temperature_sensor", "humidity_sensor", "light_sensor", "motion_sensor"]:
        for k in [1, 2, 3]:  # ~10’,20’,30’
            df[f"{col}_lag{k}"] = df.groupby(DEVICE_COL, group_keys=False)[col].shift(k)

    # Deltas so với rolling 30'
    df["light_delta_30m"] = df["light_sensor"].astype(float) - df["light_mean_30m"].astype(float)
    df["temp_delta_30m"]  = df["temperature_sensor"].astype(float) - df["temp_mean_30m"].astype(float)

    # Time helpers
    hour = df["timestamp"].dt.tz_convert("Asia/Ho_Chi_Minh").dt.hour
    dow  = df["timestamp"].dt.tz_convert("Asia/Ho_Chi_Minh").dt.dayofweek

    # Heuristic-as-features
    is_bright      = (df["light_sensor"].astype(float) <= L_BRIGHT).astype(int)
    is_dark        = (df["light_sensor"].astype(float) >= L_DARK).astype(int)
    motion_recent  = ((df["motion_sensor"].fillna(0).astype(int) == 1) |
                      (df["motion_sum_30m"].fillna(0).astype(float) > 0)).astype(int)
    is_night       = hour.apply(_is_night).astype(int)
    is_weekend     = (dow >= 5).astype(int)
    hot_or_humid   = ((df["temperature_sensor"].astype(float) >= T_HOT) |
                      (df["humidity_sensor"].astype(float)    >= H_HUMID)).astype(int)
    cool_and_dry   = ((df["temperature_sensor"].astype(float) <= T_COOL) &
                      (df["humidity_sensor"].astype(float)    <= H_DRY)).astype(int)

    # Đóng gói các cột mở rộng
    ext = pd.DataFrame({
        # Lags
        "temperature_sensor_lag1": df["temperature_sensor_lag1"],
        "temperature_sensor_lag2": df["temperature_sensor_lag2"],
        "temperature_sensor_lag3": df["temperature_sensor_lag3"],
        "humidity_sensor_lag1":    df["humidity_sensor_lag1"],
        "humidity_sensor_lag2":    df["humidity_sensor_lag2"],
        "humidity_sensor_lag3":    df["humidity_sensor_lag3"],
        "light_sensor_lag1":       df["light_sensor_lag1"],
        "light_sensor_lag2":       df["light_sensor_lag2"],
        "light_sensor_lag3":       df["light_sensor_lag3"],
        "motion_sensor_lag1":      df["motion_sensor_lag1"],
        "motion_sensor_lag2":      df["motion_sensor_lag2"],
        "motion_sensor_lag3":      df["motion_sensor_lag3"],

        # Deltas
        "light_delta_30m":         df["light_delta_30m"].astype(float),
        "temp_delta_30m":          df["temp_delta_30m"].astype(float),

        # Heuristic-as-features
        "is_bright":               is_bright,
        "is_dark":                 is_dark,
        "motion_recent":           motion_recent,
        "is_night":                is_night,
        "is_weekend":              is_weekend,
        "hot_or_humid":            hot_or_humid,
        "cool_and_dry":            cool_and_dry,
    })

    # Ép kiểu về float/int phù hợp
    int_cols = ["is_bright","is_dark","motion_recent","is_night","is_weekend","hot_or_humid","cool_and_dry"]
    for c in int_cols:
        ext[c] = ext[c].astype(int)

    return ext

def infer_label(row, key, action_on, action_off):
    """Suy nhãn từ cột led/fan hoặc từ chuỗi action."""
    if key in row and pd.notna(row[key]):
        return int(row[key])
    act = str(row.get("action", "")).lower()
    if action_on in act:  return 1
    if action_off in act: return 0
    return pd.NA

def merge_with_tolerance(habits: pd.DataFrame, sensor_small: pd.DataFrame, tol_min: int) -> pd.DataFrame:
    """Ghép thói quen với sensor gần nhất nhưng CHỈ lấy quá khứ (backward)."""
    merged = pd.merge_asof(
        habits,
        sensor_small,
        left_on="timestamp",
        right_on="timestamp_sensor",
        by=DEVICE_COL,
        direction="backward",
        tolerance=pd.Timedelta(minutes=tol_min)
    )
    before = len(merged)
    merged = merged.dropna(subset=["timestamp_sensor"])
    after = len(merged)
    print(f"ℹ️ Merge (backward, ±{tol_min}'): {before} → {after} matched")
    return merged

def main():
    # 1) Đọc seed JSON
    if not SEED_PATH.exists():
        print(f"❌ Không tìm thấy seed: {SEED_PATH.resolve()}")
        return

    print(f"📁 Đang nạp dữ liệu seed từ: {SEED_PATH.name}")
    with open(SEED_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    sensor_raw = data.get("sensor_events", {})
    habits_raw = data.get("user_habits", {})
    print(f"✅ Đã đọc: {len(sensor_raw)} sensor_events, {len(habits_raw)} user_habits")

    if not sensor_raw or not habits_raw:
        print("⚠️ Seed không đủ dữ liệu (một trong hai nhánh rỗng). Dừng.")
        return

    # 2) DataFrame + chuẩn hoá timestamp UTC & device_id
    sensor = pd.DataFrame(list(sensor_raw.values()))
    habits = pd.DataFrame(list(habits_raw.values()))

    for df, name in [(sensor, "sensor_events"), (habits, "user_habits")]:
        if "timestamp" not in df.columns:
            raise ValueError(f"Thiếu cột 'timestamp' ở {name}")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if DEVICE_COL not in df.columns:
            df[DEVICE_COL] = "esp32-lab-01"

    # Sắp xếp
    sensor = sensor.sort_values([DEVICE_COL, "timestamp"]).reset_index(drop=True)
    habits = habits.sort_values([DEVICE_COL, "timestamp"]).reset_index(drop=True)

    # 3) Bảng sensor rút gọn + ROLLING 30 phút
    sensor_small = sensor[
        [DEVICE_COL, "timestamp", "temperature", "humidity", "light", "motion"]
    ].rename(columns={
        "timestamp":   "timestamp_sensor",
        "temperature": "temperature_sensor",
        "humidity":    "humidity_sensor",
        "light":       "light_sensor",
        "motion":      "motion_sensor",
    }).sort_values([DEVICE_COL, "timestamp_sensor"]).reset_index(drop=True)

    # Rolling window: 30 phút ~ 3 mẫu (cadence 10’)
    sensor_small["temp_mean_30m"]  = sensor_small.groupby(DEVICE_COL)["temperature_sensor"]\
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    sensor_small["hum_mean_30m"]   = sensor_small.groupby(DEVICE_COL)["humidity_sensor"]\
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    sensor_small["light_mean_30m"] = sensor_small.groupby(DEVICE_COL)["light_sensor"]\
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    sensor_small["motion_sum_30m"] = sensor_small.groupby(DEVICE_COL)["motion_sensor"]\
        .transform(lambda s: s.rolling(3, min_periods=1).sum())

    # 4) Merge với tolerance (backward)
    merged = merge_with_tolerance(habits, sensor_small, MERGE_TOLERANCE_MINUTES)
    if merged.empty:
        raise RuntimeError(
            f"❌ Không ghép được habit với sensor trong vòng {MERGE_TOLERANCE_MINUTES} phút. Kiểm tra: "
            "1) device_id, 2) múi giờ/định dạng timestamp, 3) cadence sensor & thời điểm habit."
        )

    # 5) Suy nhãn y_led / y_fan
    merged["y_led"] = merged.apply(lambda r: infer_label(r, "led", "set_led_on", "set_led_off"), axis=1)
    merged["y_fan"] = merged.apply(lambda r: infer_label(r, "fan", "set_fan_on", "set_fan_off"), axis=1)
    merged = merged.dropna(subset=["y_led", "y_fan"]).copy()
    merged["y_led"] = merged["y_led"].astype(int)
    merged["y_fan"] = merged["y_fan"].astype(int)

    # 6) Tạo đặc trưng
    X_base = build_base_features(merged)
    X_ext  = build_extended_features(merged)

    # Gộp base + extended (các cột mở rộng sẽ đứng sau để giữ tương thích)
    X = pd.concat([X_base.reset_index(drop=True), X_ext.reset_index(drop=True)], axis=1)

    if X.empty:
        raise RuntimeError("❌ Bảng đặc trưng X rỗng sau khi merge — không thể chuẩn hoá/train.")

    # 7) Chuẩn hoá cho EDA đối chiếu (model pipeline sẽ tự scale lại)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X.fillna(0.0)), columns=X.columns)

    # 8) Lưu scaler & CSV
    with open(SAVE_SCALERS_PATH, "wb") as f:
        pickle.dump({"feature_scaler": scaler, "feature_columns": list(X.columns)}, f)

    # Xuất dữ liệu
    X.to_csv(DATA_DIR / "user_habits_features.csv", index=False)                   # RAW (dùng cho train)
    X_scaled.to_csv(DATA_DIR / "user_habits_features_normalized.csv", index=False) # chỉ EDA
    merged.to_csv(DATA_DIR / "merged_habits_sensors.csv", index=False)
    merged[["y_led"]].to_csv(DATA_DIR / "y_led.csv", index=False)
    merged[["y_fan"]].to_csv(DATA_DIR / "y_fan.csv", index=False)

    # 9) Thông tin tổng kết
    print("✅ Seed → CSV xong.")
    print(f"   Samples (merged): {len(merged)}")
    print(f"   X: {X.shape} (base={X_base.shape[1]} cols, +ext={X_ext.shape[1]} cols)")
    print(f"🔐 Scaler đã lưu: {SAVE_SCALERS_PATH}")

if __name__ == "__main__":
    main()
