import math
import re
import numpy as np
import pandas as pd
import streamlit as st
from modules.data import (
    fetch_batch_chart_ohlcv,
    resolve_official_nse_symbol,
    normalize_ticker_key,
)


def _extract_clean_sym(raw_val):
    """Strips exchange prefix, circuit 🚨 badges, and watchlist emoji dots."""
    if raw_val is None or pd.isna(raw_val):
        return ""
    s = str(raw_val).split(":")[-1].strip().upper()
    m = re.search(r"[A-Z0-9][A-Z0-9&._-]*", s)
    return m.group(0) if m else ""


def _prepare_stock_arrays(df):
    """Precomputes clean OHLCV arrays, dates, ATR14, VolSMA50, EMA10, EMA21 once per stock."""
    if df is None or df.empty or len(df) < 15:
        return None

    d = df.copy()
    if d.index.has_duplicates:
        d = d[~d.index.duplicated(keep="last")]
    if not d.index.is_monotonic_increasing:
        d = d.sort_index()
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    if len(d) < 15:
        return None

    o = d["Open"].to_numpy(dtype=np.float64)
    h = d["High"].to_numpy(dtype=np.float64)
    l = d["Low"].to_numpy(dtype=np.float64)
    c = d["Close"].to_numpy(dtype=np.float64)
    v = (
        d["Volume"].fillna(0.0).to_numpy(dtype=np.float64)
        if "Volume" in d.columns
        else np.zeros(len(d), dtype=np.float64)
    )
    dates = d.index.strftime("%Y-%m-%d").tolist()

    # Vectorized True Range & ATR14
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])
    atr_win = tr[-14:] if len(tr) >= 14 else tr
    atr14 = float(np.nanmean(atr_win)) if len(atr_win) >= 5 else np.nan

    vol_win = v[-50:] if len(v) >= 50 else v
    vol_sma50 = float(np.nanmean(vol_win)) if len(vol_win) >= 15 else 0.0

    c_ser = pd.Series(c)
    ema10 = float(c_ser.ewm(span=10, adjust=False).mean().iloc[-1])
    ema21 = float(c_ser.ewm(span=21, adjust=False).mean().iloc[-1])

    return {
        "n": len(d),
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "v": v,
        "dates": dates,
        "atr14": atr14,
        "vol_sma50": vol_sma50,
        "ema10": ema10,
        "ema21": ema21,
    }


# ==========================================
# 0. GEOMETRIC REGRESSION HELPER (TRIANGLES)
# ==========================================
def extract_pivots_and_slopes(arrs, lookback=40):
    n = arrs["n"]
    if n < 30:
        return None

    lb = min(lookback, n)
    win_start = n - lb
    h = arrs["h"][win_start:]
    l = arrs["l"][win_start:]
    c = arrs["c"][win_start:]

    base_price = float(c[0])
    if not math.isfinite(base_price) or base_price <= 0:
        return None

    # Local 5-bar pivots with minimum 3-bar spacing (prevents duplicate flat-plateau pivots)
    high_idx = []
    low_idx = []
    for i in range(2, lb - 2):
        if h[i] == np.max(h[i - 2 : i + 3]):
            if not high_idx or (i - high_idx[-1]) >= 3:
                high_idx.append(i)
            elif h[i] > h[high_idx[-1]]:
                high_idx[-1] = i

        if l[i] == np.min(l[i - 2 : i + 3]):
            if not low_idx or (i - low_idx[-1]) >= 3:
                low_idx.append(i)
            elif l[i] < l[low_idx[-1]]:
                low_idx[-1] = i

    if len(high_idx) < 2 or len(low_idx) < 2:
        return None

    x_start = min(high_idx[0], low_idx[0])
    x_now = lb - 1
    if (x_now - x_start) < 12:
        return None

    x_h = np.asarray(high_idx, dtype=np.float64)
    y_h = h[high_idx] / base_price
    slope_h, intercept_h = np.polyfit(x_h, y_h, 1)
    y_h_pred = slope_h * x_h + intercept_h
    ss_res_h = float(np.sum((y_h - y_h_pred) ** 2))
    ss_tot_h = float(np.sum((y_h - np.mean(y_h)) ** 2))
    r2_h = 1.0 - (ss_res_h / ss_tot_h) if ss_tot_h > 1e-10 else 1.0
    max_err_h = float(np.max(np.abs(y_h - y_h_pred)) / max(float(np.mean(y_h)), 1e-6))

    x_l = np.asarray(low_idx, dtype=np.float64)
    y_l = l[low_idx] / base_price
    slope_l, intercept_l = np.polyfit(x_l, y_l, 1)
    y_l_pred = slope_l * x_l + intercept_l
    ss_res_l = float(np.sum((y_l - y_l_pred) ** 2))
    ss_tot_l = float(np.sum((y_l - np.mean(y_l)) ** 2))
    r2_l = 1.0 - (ss_res_l / ss_tot_l) if ss_tot_l > 1e-10 else 1.0
    max_err_l = float(np.max(np.abs(y_l - y_l_pred)) / max(float(np.mean(y_l)), 1e-6))

    # Reject noisy swings that don't actually hug trendlines
    if max_err_h > 0.035 or max_err_l > 0.035:
        return None
    if len(high_idx) >= 3 and abs(slope_h) > 0.002 and r2_h < 0.45:
        return None
    if len(low_idx) >= 3 and abs(slope_l) > 0.002 and r2_l < 0.45:
        return None

    apex_pos = None
    if abs(slope_h - slope_l) > 1e-4:
        apex_pos = float((intercept_l - intercept_h) / (slope_h - slope_l))

    res_start = float(base_price * (slope_h * x_start + intercept_h))
    sup_start = float(base_price * (slope_l * x_start + intercept_l))
    res_now = float(base_price * (slope_h * x_now + intercept_h))
    sup_now = float(base_price * (slope_l * x_now + intercept_l))

    # Must start open and genuinely contract toward the apex
    if res_start <= sup_start or sup_start <= 0:
        return None
    if (res_now - sup_now) >= (res_start - sup_start) * 0.85:
        return None

    # Visual line endpoint: clamp at apex if lines converged 1-3 bars ago so rails don't cross
    x_end = x_now
    if apex_pos is not None and apex_pos < x_now:
        x_end = max(x_start + 2, int(round(apex_pos)))
    res_end = float(base_price * (slope_h * x_end + intercept_h))
    sup_end = float(base_price * (slope_l * x_end + intercept_l))

    dates = arrs["dates"]
    return {
        "slope_h": float(slope_h),
        "slope_l": float(slope_l),
        "r2_h": r2_h,
        "r2_l": r2_l,
        "apex_pos": apex_pos,
        "lookback": lb,
        "x_now": x_now,
        "res_now": res_now,
        "sup_now": sup_now,
        "start_date": dates[win_start + x_start],
        "end_date": dates[win_start + x_end],
        "res_start": round(res_start, 2),
        "res_end": round(res_end, 2),
        "sup_start": round(sup_start, 2),
        "sup_end": round(sup_end, 2),
        "last_close": float(c[-1]),
    }


# ==========================================
# 1. ACTION TRIGGERS (DAILY CANDLE TIMING)
# ==========================================
def detect_inside_bar(arrs):
    if arrs["n"] < 15 or not math.isfinite(arrs["atr14"]):
        return None
    h, l, v = arrs["h"], arrs["l"], arrs["v"]
    rng = h[-1] - l[-1]

    # Strict inside bar + exclude 0-range frozen circuit stocks + tight range < ATR14 + vol dry-up
    if h[-1] <= h[-2] and l[-1] >= l[-2] and 0 < rng < arrs["atr14"]:
        vol_ok = (v[-1] > 0) and (arrs["vol_sma50"] <= 0 or v[-1] <= arrs["vol_sma50"] * 1.10)
        if vol_ok:
            return {
                "time": arrs["dates"][-1],
                "position": "belowBar",
                "color": "#F59E0B",
                "shape": "arrowUp",
                "text": "IB",
                "size": 1,
            }
    return None


def detect_ema21_shakeout(arrs):
    if arrs["n"] < 25 or not math.isfinite(arrs["atr14"]) or arrs["ema21"] <= 0:
        return None
    h, l, c = arrs["h"], arrs["l"], arrs["c"]
    day_range = h[-1] - l[-1]
    if l[-1] < arrs["ema21"] and c[-1] >= arrs["ema21"] and 0 < day_range < arrs["atr14"]:
        close_loc = (c[-1] - l[-1]) / day_range
        if close_loc >= 0.60:
            return {
                "time": arrs["dates"][-1],
                "position": "belowBar",
                "color": "#10B981",
                "shape": "arrowUp",
                "text": "21E",
                "size": 1,
            }
    return None


def detect_ema10_shakeout(arrs):
    if arrs["n"] < 15 or not math.isfinite(arrs["atr14"]) or arrs["ema10"] <= 0:
        return None
    h, l, c = arrs["h"], arrs["l"], arrs["c"]
    day_range = h[-1] - l[-1]
    if l[-1] < arrs["ema10"] and c[-1] >= arrs["ema10"] and 0 < day_range < arrs["atr14"]:
        close_loc = (c[-1] - l[-1]) / day_range
        if close_loc >= 0.60:
            return {
                "time": arrs["dates"][-1],
                "position": "belowBar",
                "color": "#22C55E",
                "shape": "arrowUp",
                "text": "10E",
                "size": 1,
            }
    return None


def detect_gap_down_reversal(arrs):
    if arrs["n"] < 15 or not math.isfinite(arrs["atr14"]):
        return None
    o, h, l, c = arrs["o"], arrs["h"], arrs["l"], arrs["c"]
    day_range = h[-1] - l[-1]

    # Genuine gap down (>= 0.5% below prior close), closing above open in upper 40% with tight range
    if c[-2] > 0 and o[-1] <= c[-2] * 0.995 and c[-1] > o[-1] and 0 < day_range < arrs["atr14"]:
        close_loc = (c[-1] - l[-1]) / day_range
        if close_loc >= 0.60:
            return {
                "time": arrs["dates"][-1],
                "position": "belowBar",
                "color": "#06B6D4",
                "shape": "arrowUp",
                "text": "GAP",
                "size": 1,
            }
    return None


# ==========================================
# 2. BASE STRUCTURES (THE OVERALL SETUP)
# ==========================================
def detect_flat_base(arrs):
    n = arrs["n"]
    if n < 15:
        return None
    h, l, c, v, dates = arrs["h"], arrs["l"], arrs["c"], arrs["v"], arrs["dates"]

    vol_ok = arrs["vol_sma50"] <= 0 or float(np.mean(v[-5:])) <= arrs["vol_sma50"] * 1.25
    if not vol_ok:
        return None

    max_lookback = min(65, n)
    for period in range(max_lookback, 9, -1):
        max_h = float(np.max(h[-period:]))
        min_l = float(np.min(l[-period:]))

        if min_l > 0 and (max_h - min_l) / min_l <= 0.15:
            # Confirm close is holding constructively (not broken down at the very floor)
            if c[-1] >= min_l + 0.25 * (max_h - min_l):
                start_d = dates[-period]
                end_d = dates[-1]
                return [
                    {
                        "points": [{"time": start_d, "value": round(max_h, 2)}, {"time": end_d, "value": round(max_h, 2)}],
                        "color": "#0EA5E9",
                        "lineStyle": 2,
                        "lineWidth": 1.5,
                        "title": "Flat Res",
                    },
                    {
                        "points": [{"time": start_d, "value": round(min_l, 2)}, {"time": end_d, "value": round(min_l, 2)}],
                        "color": "#0EA5E9",
                        "lineStyle": 2,
                        "lineWidth": 1.5,
                        "title": "Flat Sup",
                    },
                ]
    return None


def detect_bull_flag(arrs):
    n = arrs["n"]
    if n < 25:
        return None
    h, l, c, v, dates = arrs["h"], arrs["l"], arrs["c"], arrs["v"], arrs["dates"]

    win_start = max(0, n - 30)
    pole_top_pos = win_start + int(np.argmax(h[win_start:]))
    flag_len = (n - 1) - pole_top_pos
    if not (3 <= flag_len <= 15):
        return None

    # Measure pole start from LOWS in the 15 bars leading into the pole top
    pre_start = max(0, pole_top_pos - 15)
    if pole_top_pos <= pre_start:
        return None
    pole_start_pos = pre_start + int(np.argmin(l[pre_start:pole_top_pos]))
    pole_start = float(l[pole_start_pos])
    pole_top = float(h[pole_top_pos])

    if pole_start <= 0 or (pole_top - pole_start) / pole_start < 0.20:
        return None

    # Flag consolidation strictly AFTER the pole-top bar
    flag_start_pos = pole_top_pos + 1
    flag_lows = l[flag_start_pos:]
    flag_highs = h[flag_start_pos:]
    flag_low = float(np.min(flag_lows))
    ret_pct = (pole_top - flag_low) / (pole_top - pole_start)

    if ret_pct > 0.382:
        return None

    # Ensure current close hasn't violated the flag retracement floor
    if c[-1] < pole_top - 0.382 * (pole_top - pole_start):
        return None

    vol_pole = float(np.mean(v[max(0, pole_top_pos - 9) : pole_top_pos + 1]))
    vol_flag = float(np.mean(v[flag_start_pos:]))
    if vol_pole > 0 and vol_flag > vol_pole * 0.85:
        return None

    # Build clean chart overlay: Pole + Flag Upper/Lower channel
    flag_x = np.arange(flag_len + 1, dtype=np.float64)
    flag_h_with_top = h[pole_top_pos:]
    slope_u, int_u = np.polyfit(flag_x, flag_h_with_top, 1)
    # Keep upper rail gently sloping downward or flat
    slope_u = min(slope_u, 0.0)
    u_start = pole_top
    u_end = max(float(flag_highs[-1]), float(u_start + slope_u * flag_len))

    flag_x_sub = np.arange(len(flag_lows), dtype=np.float64)
    slope_d, int_d = np.polyfit(flag_x_sub, flag_lows, 1) if len(flag_lows) >= 2 else (0.0, flag_low)
    d_start = float(int_d)
    d_end = float(slope_d * (len(flag_lows) - 1) + int_d)
    if d_end > u_end:
        d_start = flag_low
        d_end = flag_low

    return [
        {
            "points": [
                {"time": dates[pole_start_pos], "value": round(pole_start, 2)},
                {"time": dates[pole_top_pos], "value": round(pole_top, 2)},
            ],
            "color": "#22C55E",
            "lineStyle": 1,
            "lineWidth": 1.6,
            "title": "Pole",
        },
        {
            "points": [
                {"time": dates[pole_top_pos], "value": round(u_start, 2)},
                {"time": dates[-1], "value": round(u_end, 2)},
            ],
            "color": "#F59E0B",
            "lineStyle": 2,
            "lineWidth": 1.6,
            "title": "Flag Top",
        },
        {
            "points": [
                {"time": dates[flag_start_pos], "value": round(d_start, 2)},
                {"time": dates[-1], "value": round(d_end, 2)},
            ],
            "color": "#F59E0B",
            "lineStyle": 2,
            "lineWidth": 1.5,
            "title": "Flag Bot",
        },
    ]


def _check_triangle_apex_and_price(geom, allow_breakout_pct=1.06, floor_tol_pct=0.975):
    """Validates that the apex is converging nearby and current close hasn't broken down."""
    apex = geom.get("apex_pos")
    x_now = geom["x_now"]
    if apex is None or not (x_now - 3 <= apex <= x_now + 35):
        return False

    c_now = geom["last_close"]
    if c_now < geom["sup_now"] * floor_tol_pct:
        return False
    if c_now > geom["res_now"] * allow_breakout_pct:
        return False
    return True


def detect_ascending_triangle(arrs, geom):
    if not geom:
        return None
    is_upper_flat = abs(geom["slope_h"]) <= 0.003
    is_lower_rising = geom["slope_l"] >= 0.002

    if is_upper_flat and is_lower_rising and _check_triangle_apex_and_price(geom):
        vol_ok = arrs["vol_sma50"] <= 0 or float(np.mean(arrs["v"][-5:])) <= arrs["vol_sma50"] * 1.25
        if vol_ok:
            return [
                {
                    "points": [
                        {"time": geom["start_date"], "value": geom["res_start"]},
                        {"time": geom["end_date"], "value": geom["res_end"]},
                    ],
                    "color": "#F59E0B",
                    "lineStyle": 2,
                    "lineWidth": 1.6,
                    "title": "Asc Res",
                },
                {
                    "points": [
                        {"time": geom["start_date"], "value": geom["sup_start"]},
                        {"time": geom["end_date"], "value": geom["sup_end"]},
                    ],
                    "color": "#10B981",
                    "lineStyle": 0,
                    "lineWidth": 1.6,
                    "title": "Asc Sup",
                },
            ]
    return None


def detect_descending_triangle(arrs, geom):
    if not geom:
        return None
    is_lower_flat = abs(geom["slope_l"]) <= 0.003
    is_upper_falling = geom["slope_h"] <= -0.002

    if is_lower_flat and is_upper_falling and _check_triangle_apex_and_price(
        geom, allow_breakout_pct=1.03, floor_tol_pct=0.95
    ):
        return [
            {
                "points": [
                    {"time": geom["start_date"], "value": geom["res_start"]},
                    {"time": geom["end_date"], "value": geom["res_end"]},
                ],
                "color": "#EF4444",
                "lineStyle": 0,
                "lineWidth": 1.6,
                "title": "Desc Res",
            },
            {
                "points": [
                    {"time": geom["start_date"], "value": geom["sup_start"]},
                    {"time": geom["end_date"], "value": geom["sup_end"]},
                ],
                "color": "#F59E0B",
                "lineStyle": 2,
                "lineWidth": 1.6,
                "title": "Desc Sup",
            },
        ]
    return None


def detect_symmetrical_triangle(arrs, geom):
    if not geom:
        return None
    is_upper_falling = geom["slope_h"] <= -0.002
    is_lower_rising = geom["slope_l"] >= 0.002

    if is_upper_falling and is_lower_rising:
        ratio = abs(geom["slope_h"] / geom["slope_l"]) if geom["slope_l"] != 0 else 0.0
        if 0.40 <= ratio <= 2.50 and _check_triangle_apex_and_price(geom):
            vol_ok = arrs["vol_sma50"] <= 0 or float(np.mean(arrs["v"][-5:])) <= arrs["vol_sma50"] * 1.25
            if vol_ok:
                return [
                    {
                        "points": [
                            {"time": geom["start_date"], "value": geom["res_start"]},
                            {"time": geom["end_date"], "value": geom["res_end"]},
                        ],
                        "color": "#A855F7",
                        "lineStyle": 2,
                        "lineWidth": 1.6,
                        "title": "Sym Res",
                    },
                    {
                        "points": [
                            {"time": geom["start_date"], "value": geom["sup_start"]},
                            {"time": geom["end_date"], "value": geom["sup_end"]},
                        ],
                        "color": "#A855F7",
                        "lineStyle": 2,
                        "lineWidth": 1.6,
                        "title": "Sym Sup",
                    },
                ]
    return None


# ==========================================
# 3. MASTER PATTERN ENGINE CONTROLLER
# ==========================================
def run_pattern_engine(df_screener, pat_config, combo_mode):
    """
    Scans stocks using the shared per-symbol OHLCV RAM cache (fast concurrent Yahoo v8 JSON)
    and stores structured chart trendline/marker overlays in st.session_state.pattern_overlays
    so both Chart View and Stock Research render the detected setups natively.
    """
    if df_screener is None or df_screener.empty or not any(pat_config.values()):
        return df_screener

    df_work = df_screener.copy()

    # Resolve clean official NSE symbols without mutating or corrupting TV_Symbol / name badges
    has_tv = "TV_Symbol" in df_work.columns
    has_name = "name" in df_work.columns
    raw_list = (
        df_work["TV_Symbol"].tolist()
        if has_tv
        else (df_work["name"].tolist() if has_name else [])
    )
    fallback_list = df_work["name"].tolist() if has_name else [None] * len(df_work)

    row_official_syms = []
    for r_val, f_val in zip(raw_list, fallback_list):
        pick = r_val if (r_val is not None and not pd.isna(r_val) and str(r_val).strip()) else f_val
        clean_s = _extract_clean_sym(pick)
        off_s = resolve_official_nse_symbol(clean_s) if clean_s else ""
        row_official_syms.append(off_s or clean_s)

    unique_syms = tuple(dict.fromkeys([s for s in row_official_syms if s]))
    if not unique_syms:
        df_work["Detected_Pattern"] = ""
        return df_work

    # Uses shared per-symbol RAM cache (dl_period='2y'), warming Chart View simultaneously
    ohlcv_map = fetch_batch_chart_ohlcv(unique_syms, period="6M", interval="1d")

    if not ohlcv_map:
        st.error("⚠️ Historical OHLCV data unavailable right now. Pattern scanning bypassed.")
        df_work["Detected_Pattern"] = ""
        return df_work

    want_tri = bool(
        pat_config.get("asc_tri")
        or pat_config.get("desc_tri")
        or pat_config.get("sym_tri")
    )

    if "pattern_overlays" not in st.session_state or not isinstance(st.session_state.pattern_overlays, dict):
        st.session_state.pattern_overlays = {}

    pattern_labels = {}
    pattern_overlays_local = {}

    for off_sym in unique_syms:
        df_ohlcv = ohlcv_map.get(off_sym)
        arrs = _prepare_stock_arrays(df_ohlcv)
        if not arrs:
            pattern_labels[off_sym] = ""
            continue

        # 1. Action Triggers
        triggers = []
        trig_markers = []
        if pat_config.get("inside"):
            m = detect_inside_bar(arrs)
            if m:
                triggers.append("🎯 NR14 Inside")
                trig_markers.append(m)
        if pat_config.get("ema21"):
            m = detect_ema21_shakeout(arrs)
            if m:
                triggers.append("⚡ 21 EMA Shakeout")
                trig_markers.append(m)
        if pat_config.get("ema10"):
            m = detect_ema10_shakeout(arrs)
            if m:
                triggers.append("🔥 10 EMA Shakeout")
                trig_markers.append(m)
        if pat_config.get("gap_rev"):
            m = detect_gap_down_reversal(arrs)
            if m:
                triggers.append("🔄 Gap Reversal")
                trig_markers.append(m)

        # 2. Base Structures
        structures = []
        base_lines = []
        if pat_config.get("flat"):
            lines = detect_flat_base(arrs)
            if lines:
                structures.append("📐 Flat Base")
                base_lines.extend(lines)
        if pat_config.get("flag"):
            lines = detect_bull_flag(arrs)
            if lines:
                structures.append("🚩 Bull Flag")
                base_lines.extend(lines)

        geom = extract_pivots_and_slopes(arrs, lookback=40) if want_tri else None
        if pat_config.get("asc_tri"):
            lines = detect_ascending_triangle(arrs, geom)
            if lines:
                structures.append("📐 Asc Triangle")
                base_lines.extend(lines)
        if pat_config.get("desc_tri"):
            lines = detect_descending_triangle(arrs, geom)
            if lines:
                structures.append("🔻 Desc Triangle")
                base_lines.extend(lines)
        if pat_config.get("sym_tri"):
            lines = detect_symmetrical_triangle(arrs, geom)
            if lines:
                structures.append("🔷 Sym Triangle")
                base_lines.extend(lines)

        # 3. Apply Match Logic & Build Chart Overlay Payload
        if combo_mode == "Require Action Trigger INSIDE a Base":
            if structures and triggers:
                label = " | ".join(structures) + " + " + " | ".join(triggers)
                overlay = {"label": label, "lines": base_lines, "markers": trig_markers}
            else:
                label = ""
                overlay = None
        else:
            all_detected = structures + triggers
            if all_detected:
                label = " | ".join(all_detected)
                overlay = {"label": label, "lines": base_lines, "markers": trig_markers}
            else:
                label = ""
                overlay = None

        pattern_labels[off_sym] = label
        if overlay:
            pattern_overlays_local[off_sym] = overlay
            st.session_state.pattern_overlays[off_sym] = overlay
            st.session_state.pattern_overlays[normalize_ticker_key(off_sym)] = overlay

    df_work["Detected_Pattern"] = [pattern_labels.get(s, "") for s in row_official_syms]
    df_work["_pattern_overlay"] = [pattern_overlays_local.get(s) for s in row_official_syms]

    if not has_tv and has_name:
        exch = df_work["exchange"].tolist() if "exchange" in df_work.columns else ["NSE"] * len(df_work)
        df_work["TV_Symbol"] = [
            f"{e}:{normalize_ticker_key(s)}" for e, s in zip(exch, row_official_syms)
        ]

    df_work = df_work[df_work["Detected_Pattern"] != ""].reset_index(drop=True)
    return df_work
