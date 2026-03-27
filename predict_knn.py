# predict_knn.py — dùng bundle KNN + heuristic.py (fusion + hysteresis theo bối cảnh + min-on/off)
import pickle
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
from firebase_admin import db
from firebase_config import initialize_firebase

# Heuristic layer (tách riêng để dễ quản trị/thử nghiệm)
from heuristic import (
    LedRules, FanRules, HysteresisConfig, DurationConfig,
    led_delta, fan_delta, fuse_prob, led_hysteresis, apply_hysteresis,
    min_duration_guard, pick_led_threshold, is_night
)

# ================== CONFIG ==================
MODEL_DIR = Path("models")

# Debounce: chặn quyết định quá sát nhau (song song với min-on/off)
DEBOUNCE_SECONDS = 45

CONTROL_PATH     = "control"
PRED_LOG_PATH    = "predictions_log"
LAST_CTRL_META   = "system/last_control"

# Heuristic configs
HEURISTIC_ENABLED = True
LED_RULES = LedRules()                               # có thể chỉnh tham số trong heuristic.py
FAN_RULES = FanRules()
HYST_CFG  = HysteresisConfig(base=0.03, night_scale=1.5, day_scale=1.0)
DUR_CFG   = DurationConfig(min_on_s=180, min_off_s=120)

# ================== LOAD MODEL BUNDLES ==================
def load_bundle(path: Path):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    assert isinstance(bundle, dict), "Model file không phải bundle dict"
    for k in ("pipeline", "threshold", "features"):
        assert k in bundle, f"Model bundle thiếu key: {k}"
    return bundle

B_LED = load_bundle(MODEL_DIR / "knn_led.pkl")
B_FAN = load_bundle(MODEL_DIR / "knn_fan.pkl")

# ================== HELPERS ==================
def now_vn():
    return datetime.now(tz=timezone(timedelta(hours=7)))

def now_iso_vn():
    return now_vn().strftime("%Y-%m-%dT%H:%M:%S+07:00")

def latest_sensor_event():
    ref = db.reference("sensor_events")
    data = ref.order_by_child("timestamp").limit_to_last(1).get()
    if not data:
        return None
    return list(data.values())[-1]

def parse_time_feat(ts_iso: str):
    if not ts_iso:
        dt = now_vn()
    else:
        try:
            dt = pd.to_datetime(ts_iso, utc=True).tz_convert("Asia/Ho_Chi_Minh").to_pydatetime()
        except Exception:
            dt = now_vn()
    hour = dt.hour
    dow  = dt.weekday()
    hour_sin = float(np.sin(2 * np.pi * hour / 24.0))
    hour_cos = float(np.cos(2 * np.pi * hour / 24.0))
    return hour, dow, hour_sin, hour_cos

def build_feature_row(ev: dict, feature_order):
    hour, dow, hour_sin, hour_cos = parse_time_feat(ev.get("timestamp", ""))
    raw = {
        "temperature": float(ev.get("temperature", 0) or 0.0),
        "humidity":    float(ev.get("humidity", 0) or 0.0),
        "light":       float(ev.get("light", 0) or 0.0),  # LDR 0..4095 (càng tối càng lớn)
        "motion":      float(int(ev.get("motion", 0) or 0)),
        # nếu train có rolling features, ở runtime có thể không có -> điền 0.0
        "temp_mean_30m":  float(ev.get("temp_mean_30m", 0.0) or 0.0),
        "hum_mean_30m":   float(ev.get("hum_mean_30m", 0.0) or 0.0),
        "light_mean_30m": float(ev.get("light_mean_30m", 0.0) or 0.0),
        "motion_sum_30m": float(ev.get("motion_sum_30m", 0.0) or 0.0),

        "hour":        float(hour),
        "dow":         float(dow),
        "hour_sin":    hour_sin,
        "hour_cos":    hour_cos,
    }
    x = pd.DataFrame([{c: raw.get(c, 0.0) for c in feature_order}], dtype=float)
    return x

def proba_and_pred(bundle, xrow: pd.DataFrame):
    pipe = bundle["pipeline"]
    th   = float(bundle.get("threshold", 0.5))
    if hasattr(pipe[-1], "predict_proba"):
        proba = pipe.predict_proba(xrow)
        classes = list(pipe[-1].classes_)
        pos_idx = classes.index(1) if 1 in classes else None
        if pos_idx is None:
            pred = int(pipe.predict(xrow)[0])
            conf = 1.0 if pred in (0,1) else 0.5
        else:
            p1 = float(proba[0, pos_idx])
            pred = int(p1 >= th)
            conf = p1
    else:
        pred = int(pipe.predict(xrow)[0])
        conf = 1.0 if pred in (0,1) else 0.5
    return pred, conf, th

def read_control():
    cur = db.reference(CONTROL_PATH).get() or {}
    return int(cur.get("led", 0)), int(cur.get("fan", 0))

def read_last_control_meta():
    meta = db.reference(LAST_CTRL_META).get() or {}
    return meta.get("timestamp")

def within_debounce(last_ts_iso: str) -> bool:
    if not last_ts_iso:
        return False
    try:
        base = datetime.strptime(last_ts_iso, "%Y-%m-%dT%H:%M:%S+07:00").replace(
            tzinfo=timezone(timedelta(hours=7))
        )
        return (now_vn() - base).total_seconds() < DEBOUNCE_SECONDS
    except Exception:
        return False

def update_control(led=None, fan=None):
    upd = {}
    if led is not None: upd["led"] = int(led)
    if fan is not None: upd["fan"] = int(fan)
    if upd:
        db.reference(CONTROL_PATH).update(upd)

def log_user_habit_applied(device_id, led, fan):
    db.reference("user_habits").push({
        "device_id": device_id or "esp32",
        "temperature": -1, "humidity": -1, "light": -1, "motion": -1,
        "led": int(led), "fan": int(fan),
        "origin": "system", "via": "knn_auto",
        "action": f"set_led_{'on' if led else 'off'}|set_fan_{'on' if fan else 'off'}",
        "timestamp": now_iso_vn(),
    })

def log_prediction(device_id, ev, pred_led, pred_fan, conf_led, conf_fan,
                   cur_led, cur_fan, final_led, final_fan,
                   applied_led, applied_fan,
                   debounce_skipped, below_conf_led, below_conf_fan,
                   no_change_led, no_change_fan,
                   reason_type, reason_text,
                   led_th, fan_th):
    hour, dow, _, _ = parse_time_feat(ev.get("timestamp", ""))
    entry = {
        "timestamp": now_iso_vn(),
        "device_id": device_id or "esp32",
        "features": {
            "temperature": ev.get("temperature", None),
            "humidity":    ev.get("humidity", None),
            "light":       ev.get("light", None),
            "motion":      ev.get("motion", None),
            "hour": hour, "dow": dow
        },
        "pred": { "led": int(pred_led), "fan": int(pred_fan) },
        "conf": { "led": round(conf_led, 3), "fan": round(conf_fan, 3) },
        "threshold": { "led": led_th, "fan": fan_th },
        "hysteresis": HYST_CFG.base,
        "current_control": { "led": int(cur_led), "fan": int(cur_fan) },
        "final": { "led": int(final_led), "fan": int(final_fan) },
        "applied": { "led": bool(applied_led), "fan": bool(applied_fan) },
        "reason_type": reason_type,           # "debounce" | "below_conf" | "no_change" | "applied"
        "debounce_skipped": bool(debounce_skipped),
        "below_conf": { "led": bool(below_conf_led), "fan": bool(below_conf_fan) },
        "no_change":  { "led": bool(no_change_led),  "fan": bool(no_change_fan) },
        "reason": reason_text
    }
    db.reference(PRED_LOG_PATH).push(entry)

def update_last_control_meta(led, fan):
    db.reference(LAST_CTRL_META).set({
        "timestamp": now_iso_vn(),
        "led": int(led),
        "fan": int(fan)
    })

# ================== MAIN ==================
if __name__ == "__main__":
    initialize_firebase()

    ev = latest_sensor_event()
    if not ev:
        print("⚠️ Không tìm thấy sensor_events gần nhất.")
        raise SystemExit(0)

    # Build features theo đúng thứ tự từng model
    x_led = build_feature_row(ev, B_LED["features"])
    x_fan = build_feature_row(ev, B_FAN["features"])

    pred_led, conf_led, led_th = proba_and_pred(B_LED, x_led)
    pred_fan, conf_fan, fan_th = proba_and_pred(B_FAN, x_fan)

    # Ngưỡng theo bối cảnh (nếu bundle có ctx_thresholds)
    hour_now, _, _, _ = parse_time_feat(ev.get("timestamp", ""))
    led_th = pick_led_threshold(B_LED.get("ctx_thresholds"), hour_now, led_th, LED_RULES)

    cur_led, cur_fan = read_control()
    last_ts = read_last_control_meta()

    # ----- Debounce -----
    if within_debounce(last_ts):
        reason = f"Debounce {DEBOUNCE_SECONDS}s, last={last_ts}"
        log_prediction(
            device_id=str(ev.get("device_id", "esp32")), ev=ev,
            pred_led=pred_led, pred_fan=pred_fan,
            conf_led=conf_led, conf_fan=conf_fan,
            cur_led=cur_led, cur_fan=cur_fan,
            final_led=cur_led, final_fan=cur_fan,
            applied_led=False, applied_fan=False,
            debounce_skipped=True,
            below_conf_led=False, below_conf_fan=False,
            no_change_led=False, no_change_fan=False,
            reason_type="debounce", reason_text=reason,
            led_th=led_th, fan_th=fan_th
        )
        print(f"⏱️ {reason}")
        raise SystemExit(0)

    # ===== Heuristic Fusion =====
    heur_led_notes, heur_fan_notes = [], []
    if HEURISTIC_ENABLED:
        # primitives từ ev
        light = float(ev.get("light", 0) or 0.0)
        motion = int(ev.get("motion", 0) or 0)
        msum30 = float(ev.get("motion_sum_30m", 0.0) or 0.0)
        temp = float(ev.get("temperature", 0) or 0.0)
        hum  = float(ev.get("humidity", 0) or 0.0)

        d_led, why_led = led_delta(light, motion, msum30, hour_now, LED_RULES)
        d_fan, why_fan = fan_delta(temp, hum, motion, FAN_RULES)
        conf_led = fuse_prob(conf_led, d_led)
        conf_fan = fuse_prob(conf_fan, d_fan)
        heur_led_notes, heur_fan_notes = why_led, why_fan

    # ----- Threshold check (sau khi fuse) -----
    below_conf_led = conf_led < led_th
    below_conf_fan = conf_fan < fan_th

    # ----- Hysteresis theo bối cảnh -----
    hyst_led = led_hysteresis(HYST_CFG, hour_now, LED_RULES)
    final_led = apply_hysteresis(cur_led, conf_led, led_th, hyst_led)
    final_fan = apply_hysteresis(cur_fan, conf_fan, fan_th, HYST_CFG.base)

    # ----- Min-on/off guard (song song debounce) -----
    want_led, want_fan = final_led, final_fan
    final_led, blocked_led,  min_reason_led  = min_duration_guard(cur_led, want_led, last_ts, DUR_CFG)
    final_fan, blocked_fan, min_reason_fan = min_duration_guard(cur_fan, want_fan, last_ts, DUR_CFG)

    no_change_led = (final_led == cur_led)
    no_change_fan = (final_fan == cur_fan)
    applied_led = (not no_change_led)
    applied_fan = (not no_change_fan)

    # Ghi /control nếu có thay đổi
    if applied_led or applied_fan:
        update_control(led=final_led if applied_led else None,
                       fan=final_fan if applied_fan else None)
        log_user_habit_applied(
            device_id=str(ev.get("device_id", "esp32")),
            led=final_led, fan=final_fan
        )
        update_last_control_meta(
            final_led if applied_led else cur_led,
            final_fan if applied_fan else cur_fan
        )
        reason_type = "applied"
    else:
        if blocked_led or blocked_fan:
            reason_type = "no_change"  # giữ nguyên do min-on/off
        elif (below_conf_led or below_conf_fan):
            reason_type = "below_conf"
        else:
            reason_type = "no_change"

    # Tổng hợp lý do (đưa heuristic vào reason_text để trace)
    reason_text = (
        f"LED: p1={conf_led:.2f} thr={led_th:.2f}±{hyst_led:.2f}; "
        f"FAN: p1={conf_fan:.2f} thr={fan_th:.2f}±{HYST_CFG.base:.2f}"
    )
    if HEURISTIC_ENABLED:
        if heur_led_notes:
            reason_text += " | LED_heur: " + ";".join(heur_led_notes)
        if heur_fan_notes:
            reason_text += " | FAN_heur: " + ";".join(heur_fan_notes)
    if min_reason_led or min_reason_fan:
        reason_text += f" | min_guard: LED({min_reason_led or '-'}) FAN({min_reason_fan or '-'})"

    # Log mọi dự đoán
    log_prediction(
        device_id=str(ev.get("device_id", "esp32")), ev=ev,
        pred_led=pred_led, pred_fan=pred_fan,
        conf_led=conf_led, conf_fan=conf_fan,
        cur_led=cur_led, cur_fan=cur_fan,
        final_led=final_led, final_fan=final_fan,
        applied_led=applied_led, applied_fan=applied_fan,
        debounce_skipped=False,
        below_conf_led=below_conf_led, below_conf_fan=below_conf_fan,
        no_change_led=no_change_led, no_change_fan=no_change_fan,
        reason_type=reason_type, reason_text=reason_text,
        led_th=led_th, fan_th=fan_th
    )

    if applied_led or applied_fan:
        print(f"✅ Control updated → led={final_led} (p1={conf_led:.2f}, thr={led_th:.2f}±{hyst_led:.2f}), "
              f"fan={final_fan} (p1={conf_fan:.2f}, thr={fan_th:.2f}±{HYST_CFG.base:.2f})")
    else:
        print(f"ℹ️ No change. {reason_type}. {reason_text}")
