# heuristic.py — Heuristic Fusion cho LED/FAN (độc lập KNN)
from dataclasses import dataclass
from typing import Tuple, List
import math
from datetime import datetime, timezone, timedelta

@dataclass
class LedRules:
    L_BRIGHT: float = 2200.0     # LDR: càng tối càng lớn
    L_DARK:   float = 3000.0
    NIGHT_START: int = 18       # 18:00
    NIGHT_END:   int = 6        # 06:00
    delta_dark:    float = +0.6
    delta_bright:  float = -0.6
    delta_motion:  float = +0.3
    delta_no_motion: float = -0.1
    delta_night:   float = +0.3
    delta_day:     float = -0.2
    delta_late_quiet: float = -0.5  # >=23h và không motion

@dataclass
class FanRules:
    T_HOT: float = 28.0
    T_COOL: float = 26.0
    H_HUMID: float = 65.0
    H_DRY:   float = 50.0
    delta_hot_humid: float = +0.6
    delta_cool_dry:  float = -0.4
    delta_motion:    float = +0.1

@dataclass
class HysteresisConfig:
    base: float = 0.03
    night_scale: float = 1.5
    day_scale: float = 1.0

@dataclass
class DurationConfig:
    min_on_s:  int = 180
    min_off_s: int = 120

def is_night(hour: int, night_start: int, night_end: int) -> bool:
    return (hour >= night_start) or (hour < night_end)

def logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def fuse_prob(p_knn: float, delta_logit: float) -> float:
    return sigmoid(logit(p_knn) + float(delta_logit))

def led_delta(light: float, motion: int, motion_sum30: float, hour: int, R: LedRules) -> Tuple[float, List[str]]:
    d, notes = 0.0, []
    # Ánh sáng
    if light >= R.L_DARK:
        d += R.delta_dark;   notes.append(f"dark({R.delta_dark:+.1f}) light={light:.0f}")
    elif light <= R.L_BRIGHT:
        d += R.delta_bright; notes.append(f"bright({R.delta_bright:+.1f}) light={light:.0f}")
    # Chuyển động
    if motion == 1 or motion_sum30 > 0:
        d += R.delta_motion;     notes.append(f"motion({R.delta_motion:+.1f}) m={motion} sum30={motion_sum30:.0f}")
    else:
        d += R.delta_no_motion;  notes.append(f"no_motion({R.delta_no_motion:+.1f})")
    # Khung giờ
    if is_night(hour, R.NIGHT_START, R.NIGHT_END):
        d += R.delta_night; notes.append(f"night({R.delta_night:+.1f}) h={hour}")
        if hour >= 23 and (motion == 0 and motion_sum30 == 0):
            d += R.delta_late_quiet; notes.append(f"late_quiet({R.delta_late_quiet:+.1f})")
    else:
        d += R.delta_day; notes.append(f"daytime({R.delta_day:+.1f}) h={hour}")
    return float(d), notes

def fan_delta(temp: float, hum: float, motion: int, R: FanRules) -> Tuple[float, List[str]]:
    d, notes = 0.0, []
    if temp >= R.T_HOT or hum >= R.H_HUMID:
        d += R.delta_hot_humid; notes.append(f"hot/humid({R.delta_hot_humid:+.1f}) t={temp:.1f} h={hum:.1f}")
    if temp <= R.T_COOL and hum <= R.H_DRY:
        d += R.delta_cool_dry;  notes.append(f"cool/dry({R.delta_cool_dry:+.1f}) t={temp:.1f} h={hum:.1f}")
    if motion == 1:
        d += R.delta_motion;    notes.append(f"motion({R.delta_motion:+.1f})")
    return float(d), notes

def led_hysteresis(hyst_cfg: HysteresisConfig, hour: int, night_rule: LedRules) -> float:
    scale = hyst_cfg.night_scale if is_night(hour, night_rule.NIGHT_START, night_rule.NIGHT_END) else hyst_cfg.day_scale
    return hyst_cfg.base * float(scale)

def apply_hysteresis(cur: int, p1: float, thr: float, hyst: float) -> int:
    if cur == 1 and p1 < (thr - hyst): return 0
    if cur == 0 and p1 > (thr + hyst): return 1
    return cur

def seconds_since(ts_iso: str) -> float | None:
    if not ts_iso: return None
    try:
        base = datetime.strptime(ts_iso, "%Y-%m-%dT%H:%M:%S+07:00").replace(tzinfo=timezone(timedelta(hours=7)))
        return (datetime.now(tz=timezone(timedelta(hours=7))) - base).total_seconds()
    except Exception:
        return None

def min_duration_guard(cur: int, want: int, last_ts_iso: str, dur: DurationConfig) -> Tuple[int, bool, str]:
    el = seconds_since(last_ts_iso)
    if el is None: return want, False, ""
    if cur == 1 and want == 0 and el < dur.min_on_s:
        return 1, True, f"min_on({dur.min_on_s}s)"
    if cur == 0 and want == 1 and el < dur.min_off_s:
        return 0, True, f"min_off({dur.min_off_s}s)"
    return want, False, ""

# (tuỳ chọn) ngưỡng theo bối cảnh
def pick_led_threshold(ctx: dict | None, hour: int, default_th: float, R: LedRules) -> float:
    if not ctx: return default_th
    if is_night(hour, R.NIGHT_START, R.NIGHT_END) and ctx.get("night") is not None:
        return float(ctx["night"])
    if (not is_night(hour, R.NIGHT_START, R.NIGHT_END)) and ctx.get("day") is not None:
        return float(ctx["day"])
    return default_th
