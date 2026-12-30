import html as _html
import json
import math
import re
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from modules.data import (
    BENCHMARK_TICKER_MAP,
    fetch_grid_page_data,
    prefetch_chart_ohlcv_async,
    resolve_official_nse_symbol,
    normalize_ticker_key,
    build_screener_url,
    get_nse_rs_rating_map,
)
from modules.state import DEFAULT_CHART_SETTINGS, save_chart_settings, save_watchlists


_fragment = getattr(st, "fragment", lambda fn: fn)


def _rerun_app():
    """Triggers a full-app rerun even when called from inside a @st.fragment."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def _safe_num(val):
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return round(f, 4) if math.isfinite(f) else None


def _extract_clean_symbol(raw_val):
    """Strips exchange prefixes, watchlist dots, star/alarm emojis, and whitespace."""
    if raw_val is None or pd.isna(raw_val):
        return ""
    s = str(raw_val).split(":")[-1].strip().upper()
    m = re.search(r"[A-Z0-9][A-Z0-9&._-]*", s)
    return m.group(0) if m else ""


def _extract_page_symbols(df_slice, symbol_col="TV_Symbol", fallback_symbol_col="name"):
    """Extracts ordered unique official NSE symbols from a DataFrame slice."""
    if df_slice is None or df_slice.empty:
        return []
    has_sym = symbol_col in df_slice.columns
    has_fb = fallback_symbol_col in df_slice.columns
    if not has_sym and not has_fb:
        return []

    raw_vals = df_slice[symbol_col].tolist() if has_sym else [None] * len(df_slice)
    fb_vals = df_slice[fallback_symbol_col].tolist() if has_fb else [None] * len(df_slice)

    syms = []
    seen = set()
    for r_val, f_val in zip(raw_vals, fb_vals):
        pick = r_val if (r_val is not None and not pd.isna(r_val) and str(r_val).strip()) else f_val
        clean_s = _extract_clean_symbol(pick)
        if not clean_s:
            continue
        off_s = resolve_official_nse_symbol(clean_s) or clean_s
        if off_s and off_s not in seen:
            seen.add(off_s)
            syms.append(off_s)
    return syms


def snap_pattern_overlay_to_bars(pattern_overlay, df_index, times, valid_mask_list, is_weekly=False):
    """
    Snaps daily-computed pattern trendlines/channels, bounded Tradebook Entry/SL/Exit segments,
    and action/trade candle markers to the exact trading timestamps present in `times` using
    unit-independent calendar ordinals (immune to pandas datetime64[s] vs datetime64[ns]).
    Supports `time="LAST"` for open-trade lines and preserves distinct belowBar/aboveBar markers
    on the same candle. Returns (snapped_lines, snapped_markers).
    """
    if not isinstance(pattern_overlay, dict) or not times or df_index is None or len(df_index) == 0:
        return [], []

    try:
        bar_ords = np.fromiter((d.toordinal() for d in df_index.date), dtype=np.int64, count=len(df_index))
    except Exception:
        bar_ords = np.fromiter(
            (pd.Timestamp(t).date().toordinal() for t in times),
            dtype=np.int64,
            count=len(times),
        )

    n_bars = len(bar_ords)
    if n_bars == 0:
        return [], []

    valid_indices = [i for i, ok in enumerate(valid_mask_list) if ok]
    if not valid_indices:
        return [], []

    first_valid_idx = valid_indices[0]
    last_valid_idx = valid_indices[-1]
    first_ord = int(bar_ords[first_valid_idx])
    last_ord = int(bar_ords[last_valid_idx])

    def _closest_valid_idx(target_ord):
        pos = int(np.searchsorted(bar_ords, target_ord))
        best_i = None
        best_diff = None
        for cand_i in (pos - 1, pos, pos + 1):
            if 0 <= cand_i < n_bars and valid_mask_list[cand_i]:
                diff = abs(int(bar_ords[cand_i]) - target_ord)
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best_i = cand_i
        return best_i, best_diff

    snapped_lines = []
    for ln in (pattern_overlay.get("lines") or []):
        pts = ln.get("points") or []
        if len(pts) < 2:
            continue
        try:
            raw_t0 = str(pts[0]["time"]).strip()
            raw_t1 = str(pts[-1]["time"]).strip()
            t0_ord = last_ord if raw_t0.upper() == "LAST" else pd.Timestamp(raw_t0).date().toordinal()
            t1_ord = last_ord if raw_t1.upper() == "LAST" else pd.Timestamp(raw_t1).date().toordinal()
            v0 = float(pts[0]["value"])
            v1 = float(pts[-1]["value"])
        except Exception:
            continue

        if not (math.isfinite(v0) and math.isfinite(v1)) or v0 <= 0 or v1 <= 0:
            continue
        if t1_ord < t0_ord:
            t0_ord, t1_ord = t1_ord, t0_ord
            v0, v1 = v1, v0

        # Skip lines entirely outside the visible chart buffer
        if t1_ord < first_ord or t0_ord > last_ord:
            continue

        # Linearly interpolate left edge if line started before visible buffer
        if t0_ord < first_ord and t1_ord > t0_ord:
            frac = (first_ord - t0_ord) / float(t1_ord - t0_ord)
            v0 = v0 + frac * (v1 - v0)
            t0_ord = first_ord

        idx0, _ = _closest_valid_idx(t0_ord)
        idx1 = last_valid_idx if raw_t1.upper() == "LAST" else _closest_valid_idx(t1_ord)[0]
        if idx0 is None or idx1 is None:
            continue

        # Same-day trade or tight flag on weekly chart collapsing to 1 bar: widen by 1 bar so line renders
        if idx0 == idx1:
            if idx1 + 1 < n_bars and valid_mask_list[idx1 + 1]:
                idx1 += 1
            elif idx0 > 0 and valid_mask_list[idx0 - 1]:
                idx0 -= 1
            else:
                continue
        if idx0 > idx1:
            idx0, idx1 = idx1, idx0
            v0, v1 = v1, v0

        # Interpolate across every valid bar between idx0 and idx1
        span = max(1, idx1 - idx0)
        line_pts = []
        for bi in range(idx0, idx1 + 1):
            if not valid_mask_list[bi]:
                continue
            frac_b = (bi - idx0) / float(span)
            val_b = v0 + frac_b * (v1 - v0)
            line_pts.append({"time": times[bi], "value": round(val_b, 4)})

        if len(line_pts) < 2:
            continue

        snapped_lines.append({
            "data": line_pts,
            "color": ln.get("color", "#EA580C"),
            "lineStyle": int(ln.get("lineStyle", 2)),
            "lineWidth": max(2, int(round(float(ln.get("lineWidth", 2))))),
            "title": str(ln.get("title", "")),
        })

    # Snap & merge markers per (bar, position) so same-day Entry (belowBar) and Exit (aboveBar) both render
    max_days = 7 if is_weekly else 4
    markers_by_key = {}
    for mk in (pattern_overlay.get("markers") or []):
        try:
            raw_mt = str(mk["time"]).strip()
            mk_ord = last_ord if raw_mt.upper() == "LAST" else pd.Timestamp(raw_mt).date().toordinal()
        except Exception:
            continue
        best_i, best_diff = _closest_valid_idx(mk_ord)
        if best_i is None or best_diff is None or best_diff > max_days:
            continue
        t_hit = times[best_i]
        pos_key = str(mk.get("position", "belowBar"))
        txt = str(mk.get("text", "")).strip()
        m_key = (t_hit, pos_key)
        if m_key in markers_by_key:
            prev_txt = markers_by_key[m_key]["text"]
            if txt and txt not in prev_txt.split(" · "):
                markers_by_key[m_key]["text"] = f"{prev_txt} · {txt}" if prev_txt else txt
        else:
            markers_by_key[m_key] = {
                "time": t_hit,
                "position": pos_key,
                "color": mk.get("color", "#F59E0B"),
                "shape": mk.get("shape", "arrowUp"),
                "text": txt,
                "size": int(mk.get("size", 1)),
            }

    snapped_markers = sorted(
        markers_by_key.values(),
        key=lambda x: (x["time"], 0 if x["position"] == "belowBar" else 1),
    )
    return snapped_lines, snapped_markers


def prefetch_table_top_charts(
    df_source,
    symbol_col="TV_Symbol",
    fallback_symbol_col="name",
    default_per_page=8,
):
    """
    Silently pre-warms Page 1 stocks + active RS benchmark into the shared OHLCV RAM cache
    while the user is viewing Table View, making Table -> Chart View switches sub-second.
    """
    if df_source is None or df_source.empty:
        return

    cfg = st.session_state.get("chart_settings")
    if not isinstance(cfg, dict):
        cfg = DEFAULT_CHART_SETTINGS

    grid_tf = cfg.get("grid_interval", cfg.get("interval", "1 Day"))
    grid_range = cfg.get("grid_range", cfg.get("date_range", "6M"))
    try:
        per_page = int(cfg.get("grid_per_page", default_per_page))
    except Exception:
        per_page = default_per_page
    per_page = max(1, min(per_page, 16))

    show_rs = bool(cfg.get("grid_show_rs", True))
    yf_interval = "1wk" if grid_tf == "1 Week" else "1d"
    bench_ticker = BENCHMARK_TICKER_MAP.get(cfg.get("rs_benchmark", "Nifty 500 (^CRSLDX)"), "^CRSLDX")

    top_syms = _extract_page_symbols(
        df_source.iloc[:per_page],
        symbol_col=symbol_col,
        fallback_symbol_col=fallback_symbol_col,
    )
    if top_syms:
        prefetch_chart_ohlcv_async(
            top_syms,
            period=grid_range,
            interval=yf_interval,
            benchmark_ticker=bench_ticker,
            include_benchmark=show_rs,
            max_symbols=per_page,
        )


def _on_grid_pref_change(setting_key, widget_key, page_key=None, page_sel_key=None):
    """Auto-persists any Chart View toolbar option to chart_settings (Firestore/DB) and syncs all tabs."""
    val = st.session_state.get(widget_key)
    if "chart_settings" not in st.session_state or not isinstance(st.session_state.chart_settings, dict):
        st.session_state.chart_settings = dict(DEFAULT_CHART_SETTINGS)

    if st.session_state.chart_settings.get(setting_key) != val:
        st.session_state.chart_settings[setting_key] = val
        save_chart_settings(st.session_state.chart_settings)

    if setting_key == "grid_per_page":
        if page_key:
            st.session_state[page_key] = 1
        if page_sel_key:
            st.session_state[page_sel_key] = 1


def _step_grid_page(page_key, page_sel_key, delta, total_pages):
    """Callback for Prev/Next buttons: atomically updates both page state and dropdown widget key."""
    cur = int(st.session_state.get(page_key, 1))
    nxt = max(1, min(int(total_pages), cur + int(delta)))
    st.session_state[page_key] = nxt
    st.session_state[page_sel_key] = nxt


def _on_page_sel_change(page_key, page_sel_key, total_pages):
    """Callback for the Page dropdown: syncs chosen page into page_key before widgets render."""
    chosen = int(st.session_state.get(page_sel_key, 1))
    clamped = max(1, min(int(total_pages), chosen))
    st.session_state[page_key] = clamped
    st.session_state[page_sel_key] = clamped


def render_mini_lightweight_chart(
    symbol,
    df_full,
    df_bench,
    cfg,
    rs_rating=None,
    interval_override="1 Day",
    date_range_override="6M",
    show_rs_override=True,
    wheel_zoom=False,
    price_lines=None,
    pattern_overlay=None,
    height=350,
    chart_uid="grid",
):
    """
    Renders a lightweight interactive TradingView Lightweight Charts v5.2.0 card optimized
    for multi-chart grids using vectorized serialization, trimmed JSON payloads, and
    native Pattern Engine / Tradebook bounded line & candle marker overlays.
    """
    if df_full is None or df_full.empty:
        st.caption(f"⚠️ Chart data unavailable for {symbol}.")
        return

    is_weekly = interval_override == "1 Week"
    df = df_full.copy()
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        st.caption(f"⚠️ Chart data empty for {symbol}.")
        return

    # 1. Moving Averages on full history (so SMA 150 / SMA 200 are 100% exact)
    ma_configs = []
    for i in range(1, 6):
        if cfg.get(f"ma{i}_en", False):
            m_len = max(2, int(cfg.get(f"ma{i}_len", 50)))
            m_type = cfg.get(f"ma{i}_type", "SMA")
            col = f"_ma_{i}"
            if m_type == "EMA":
                df[col] = df["Close"].ewm(span=m_len, adjust=False).mean()
            else:
                df[col] = df["Close"].rolling(m_len, min_periods=min(5, m_len)).mean()
            ma_configs.append({
                "key": col,
                "label": f"{m_type}{m_len}",
                "color": cfg.get(f"ma{i}_color", "#2563EB"),
            })

    # 2. Volume MA + Pocket Pivots + Previous Close on full history
    vol_s = df["Volume"].fillna(0.0) if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    vol_ma_len = max(5, int(cfg.get("vol_ma_len", 30)))
    df["_vol_ma"] = vol_s.rolling(vol_ma_len, min_periods=5).mean()

    prev_c = df["Close"].shift(1)
    df["_prev_c"] = prev_c
    is_down = df["Close"] < prev_c
    down_vol = vol_s.where(is_down, 0.0)
    max_down_vol_10 = down_vol.shift(1).rolling(10, min_periods=3).max()
    bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
    close_pos = (df["Close"] - df["Low"]) / bar_range
    df["_is_pp"] = (df["Close"] > prev_c) & (vol_s > max_down_vol_10) & (close_pos >= 0.50)

    # 3. Relative Strength Line vs Benchmark on full history
    show_rs = (
        bool(show_rs_override)
        and cfg.get("rs_benchmark", "None") != "None"
        and df_bench is not None
        and not df_bench.empty
    )
    if show_rs:
        bench_c = df_bench["Close"].reindex(df.index, method="ffill").bfill()
        df["_rs_line"] = (df["Close"] / bench_c) * 100.0
        rs_lb = 52 if is_weekly else 252
        df["_rs_new_hi"] = df["_rs_line"] >= df["_rs_line"].rolling(rs_lb, min_periods=20).max()

    bars_per_range = (
        {"3M": 13, "6M": 26, "1Y": 52, "2Y": 104}
        if is_weekly
        else {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504}
    )
    init_bars = bars_per_range.get(date_range_override, 26 if is_weekly else 126)

    # Trim serialized slice to visible window + 90 bars left pan buffer (60-75% smaller HTML payload)
    keep_bars = init_bars + 90
    df_v = df.iloc[-keep_bars:] if len(df) > keep_bars else df

    # 4. Fast vectorized array extraction (no df.iterrows)
    times = df_v.index.strftime("%Y-%m-%d").tolist()
    opens = np.round(df_v["Open"].to_numpy(dtype=np.float64), 4)
    highs = np.round(df_v["High"].to_numpy(dtype=np.float64), 4)
    lows = np.round(df_v["Low"].to_numpy(dtype=np.float64), 4)
    closes = np.round(df_v["Close"].to_numpy(dtype=np.float64), 4)
    vols = np.round(
        (df_v["Volume"].fillna(0.0) if "Volume" in df_v.columns else pd.Series(0.0, index=df_v.index)).to_numpy(dtype=np.float64),
        2,
    )
    prev_cs = df_v["_prev_c"].to_numpy(dtype=np.float64)
    is_pps = df_v["_is_pp"].fillna(False).to_numpy(dtype=bool)
    vol_mas = np.round(df_v["_vol_ma"].to_numpy(dtype=np.float64), 2)

    valid_mask = np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
    if not valid_mask.any():
        st.caption(f"⚠️ Chart data empty for {symbol}.")
        return

    chart_type = cfg.get("chart_type", "Candles")
    is_line_chart = chart_type == "Line"
    show_markers = bool(cfg.get("scanner_markers", True))
    show_vol_ma = bool(cfg.get("show_vol_ma", True))
    vol_up_c = cfg.get("vol_up_color", "#26A69A")
    vol_dn_c = cfg.get("vol_down_color", "#EF5350")
    pp_c = cfg.get("pp_color", "#2563EB")

    candles = []
    line_close = []
    vol_data = []
    hud_map = {}

    valid_list = valid_mask.tolist()
    for t_str, o, h, l, c, v, pc, pp, ok in zip(
        times,
        opens.tolist(),
        highs.tolist(),
        lows.tolist(),
        closes.tolist(),
        vols.tolist(),
        prev_cs.tolist(),
        is_pps.tolist(),
        valid_list,
    ):
        if not ok:
            continue

        if is_line_chart:
            line_close.append({"time": t_str, "value": c})
        else:
            candles.append({"time": t_str, "open": o, "high": h, "low": l, "close": c})

        has_pc = math.isfinite(pc) and pc > 0.0
        is_up = (c >= pc) if has_pc else (c >= o)
        is_pp = bool(pp) if show_markers else False
        v_col = pp_c if is_pp else (vol_up_c if is_up else vol_dn_c)
        v_clean = v if math.isfinite(v) else 0.0
        vol_data.append({"time": t_str, "value": v_clean, "color": v_col})

        chg_pct = ((c - pc) / pc * 100.0) if has_pc else 0.0
        hud_map[t_str] = {
            "c": round(c, 2),
            "chgp": round(chg_pct, 2),
            "v": int(v_clean),
            "pp": is_pp,
        }

    vol_ma_data = (
        [
            {"time": t_str, "value": vma}
            for t_str, vma, ok in zip(times, vol_mas.tolist(), valid_list)
            if ok and math.isfinite(vma)
        ]
        if show_vol_ma
        else []
    )

    ma_series_payload = []
    for m_cfg in ma_configs:
        ma_arr = np.round(df_v[m_cfg["key"]].to_numpy(dtype=np.float64), 4).tolist()
        ma_pts = [
            {"time": t_str, "value": mv}
            for t_str, mv, ok in zip(times, ma_arr, valid_list)
            if ok and math.isfinite(mv)
        ]
        if ma_pts:
            ma_series_payload.append({"label": m_cfg["label"], "color": m_cfg["color"], "data": ma_pts})

    rs_data = []
    rs_markers = []
    if show_rs and "_rs_line" in df_v.columns:
        rs_arr = np.round(df_v["_rs_line"].to_numpy(dtype=np.float64), 4).tolist()
        rs_hi_arr = df_v["_rs_new_hi"].fillna(False).to_numpy(dtype=bool).tolist()
        for t_str, rv, rhi, ok in zip(times, rs_arr, rs_hi_arr, valid_list):
            if ok and math.isfinite(rv):
                rs_data.append({"time": t_str, "value": rv})
                if show_markers and rhi:
                    rs_markers.append({
                        "time": t_str,
                        "position": "inBar",
                        "color": "#7C3AED",
                        "shape": "circle",
                        "size": 0.35,
                    })

    clean_price_lines = []
    if price_lines:
        for pl in price_lines:
            pv = _safe_num(pl.get("price"))
            if pv is not None and pv > 0:
                clean_price_lines.append({
                    "price": pv,
                    "color": pl.get("color", "#22C55E"),
                    "title": str(pl.get("title", "")),
                    "lineStyle": int(pl.get("lineStyle", 2)),
                })

    pattern_lines, pattern_markers = snap_pattern_overlay_to_bars(
        pattern_overlay, df_v.index, times, valid_list, is_weekly=is_weekly
    )

    is_light = cfg.get("theme", "Light") == "Light"
    payload = {
        "symbol": symbol,
        "tf": "1W" if is_weekly else "1D",
        "chartType": chart_type,
        "isLog": cfg.get("price_scale", "Logarithmic") == "Logarithmic",
        "isLight": is_light,
        "showRS": show_rs and len(rs_data) > 0,
        "rsRating": int(rs_rating) if (rs_rating is not None and pd.notna(rs_rating)) else None,
        "volPlotType": cfg.get("vol_plot_type", "Columns"),
        "showVolMA": show_vol_ma,
        "bodyUp": cfg.get("body_up_color", "#089981"),
        "bodyDn": cfg.get("body_down_color", "#F23645"),
        "wickUp": cfg.get("wick_up_color", "#089981"),
        "wickDn": cfg.get("wick_down_color", "#F23645"),
        "volUp": vol_up_c,
        "wheelZoom": bool(wheel_zoom),
        "initBars": init_bars,
        "candles": candles,
        "lineClose": line_close,
        "maSeries": ma_series_payload,
        "rsData": rs_data,
        "rsMarkers": rs_markers,
        "volData": vol_data,
        "volMaData": vol_ma_data,
        "priceLines": clean_price_lines,
        "patternLines": pattern_lines,
        "patternMarkers": pattern_markers,
        "hudMap": hud_map,
        "height": height,
    }

    payload_json = json.dumps(payload, separators=(",", ":"))
    bg = "#FFFFFF" if is_light else "#0E1117"
    fg = "#1E293B" if is_light else "#E2E8F0"
    sub_fg = "#475569" if is_light else "#94A3B8"
    border = "#CBD5E1" if is_light else "#2B2F3E"

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        html, body {{
          margin: 0; padding: 0; width: 100%; height: 100%;
          background: {bg}; color: {fg};
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          overflow: hidden;
        }}
        .wrap {{
          position: relative;
          width: 100%;
          height: {height}px;
          border: 1px solid {border};
          border-radius: 6px;
          box-sizing: border-box;
          overflow: hidden;
          background: {bg};
        }}
        #cg_{chart_uid} {{
          width: 100%;
          height: 100%;
        }}
        .hud {{
          position: absolute;
          top: 5px; left: 8px;
          z-index: 20;
          pointer-events: none;
          background: {bg}D9;
          padding: 2px 6px;
          border-radius: 4px;
          font-size: 11px;
          font-weight: 600;
          max-width: 78%;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        .rs-pill {{
          position: absolute;
          top: 5px; right: 58px;
          z-index: 20;
          pointer-events: none;
          background: rgba(37, 99, 235, 0.14);
          color: {fg};
          border: 1px solid #2563EB;
          border-radius: 4px;
          padding: 1px 6px;
          font-size: 11px;
          font-weight: 700;
        }}
      </style>
      <script src="https://unpkg.com/lightweight-charts@5.2.0/dist/lightweight-charts.standalone.production.js"
              onerror="var s=document.createElement('script');s.src='https://cdn.jsdelivr.net/npm/lightweight-charts@5.2.0/dist/lightweight-charts.standalone.production.js';s.onload=window.__initCG_{chart_uid};document.head.appendChild(s);"></script>
    </head>
    <body>
      <div class="wrap">
        <div class="hud" id="hud_{chart_uid}"></div>
        <div class="rs-pill" id="rs_{chart_uid}" style="display:none;"></div>
        <div id="cg_{chart_uid}"></div>
      </div>

      <script>
        (function() {{
          const P = {payload_json};
          let initialized = false;

          function fmtVol(v) {{
            if (v >= 1e7) return (v / 1e7).toFixed(1) + "Cr";
            if (v >= 1e5) return (v / 1e5).toFixed(1) + "L";
            if (v >= 1e3) return (v / 1e3).toFixed(0) + "K";
            return String(v);
          }}

          function updateHud(tStr) {{
            const b = P.hudMap[tStr];
            if (!b) return;
            const cHex = b.chgp >= 0 ? "#089981" : "#F23645";
            const sign = b.chgp >= 0 ? "+" : "";
            const ppTag = b.pp ? " <span style='color:#2563EB;'>●PP</span>" : "";
            document.getElementById("hud_{chart_uid}").innerHTML =
              "<b>" + P.symbol + "·" + P.tf + "</b> " +
              "<span style='color:{sub_fg};font-weight:500;'>" + tStr + "</span> " +
              "<span style='color:" + cHex + ";'>C:" + b.c.toFixed(2) + " (" + sign + b.chgp.toFixed(1) + "%)</span> " +
              "<span style='color:{sub_fg};'>V:" + fmtVol(b.v) + "</span>" + ppTag;
          }}

          function initChart() {{
            if (initialized || typeof LightweightCharts === "undefined") return;
            initialized = true;

            const container = document.getElementById("cg_{chart_uid}");
            const bg = P.isLight ? "#FFFFFF" : "#0E1117";
            const fg = P.isLight ? "#1E293B" : "#E2E8F0";
            const grid = P.isLight ? "#F1F5F9" : "#1E222D";
            const border = P.isLight ? "#CBD5E1" : "#2B2F3E";

            const chart = LightweightCharts.createChart(container, {{
              width: container.clientWidth || 500,
              height: P.height - 2,
              layout: {{
                background: {{ type: LightweightCharts.ColorType.Solid, color: bg }},
                textColor: fg,
                fontSize: 10,
                attributionLogo: false,
                panes: {{
                  separatorColor: border,
                  enableResize: false,
                }},
              }},
              grid: {{
                vertLines: {{ color: grid }},
                horzLines: {{ color: grid }},
              }},
              crosshair: {{
                mode: LightweightCharts.CrosshairMode.Normal,
              }},
              rightPriceScale: {{
                borderColor: border,
                mode: LightweightCharts.PriceScaleMode.Normal,
                autoScale: true,
              }},
              timeScale: {{
                borderColor: border,
                rightOffset: 4,
                barSpacing: 5,
                minBarSpacing: 1.2,
                timeVisible: false,
              }},
              handleScroll: {{
                mouseWheel: P.wheelZoom,
                pressedMouseMove: true,
                horzTouchDrag: true,
                vertTouchDrag: false,
              }},
              handleScale: {{
                axisPressedMouseMove: true,
                mouseWheel: P.wheelZoom,
                pinch: true,
              }},
            }});

            // Pane 0: Main Price Series
            let mainSeries;
            if (P.chartType === "HLC Bars") {{
              const hlcColor = P.isLight ? "#111827" : "#E2E8F0";
              mainSeries = chart.addSeries(LightweightCharts.BarSeries, {{
                upColor: hlcColor,
                downColor: hlcColor,
                openVisible: false,
                thinBars: true,
              }}, 0);
              mainSeries.setData(P.candles);
            }} else if (P.chartType === "OHLC Bars") {{
              mainSeries = chart.addSeries(LightweightCharts.BarSeries, {{
                upColor: P.bodyUp,
                downColor: P.bodyDn,
                openVisible: true,
                thinBars: true,
              }}, 0);
              mainSeries.setData(P.candles);
            }} else if (P.chartType === "Line") {{
              mainSeries = chart.addSeries(LightweightCharts.LineSeries, {{
                color: "#2563EB",
                lineWidth: 1.8,
              }}, 0);
              mainSeries.setData(P.lineClose);
            }} else {{
              mainSeries = chart.addSeries(LightweightCharts.CandlestickSeries, {{
                upColor: P.bodyUp,
                downColor: P.bodyDn,
                borderUpColor: P.bodyUp,
                borderDownColor: P.bodyDn,
                wickUpColor: P.wickUp,
                wickDownColor: P.wickDn,
              }}, 0);
              mainSeries.setData(P.candles);
            }}

            // Pattern Engine & Tradebook Candle Markers on Pane 0
            if (P.patternMarkers && P.patternMarkers.length > 0) {{
              try {{
                if (typeof LightweightCharts.createSeriesMarkers === "function") {{
                  LightweightCharts.createSeriesMarkers(mainSeries, P.patternMarkers);
                }} else if (typeof mainSeries.setMarkers === "function") {{
                  mainSeries.setMarkers(P.patternMarkers);
                }}
              }} catch (e) {{}}
            }}

            // Optional Full-Width Price Lines
            if (P.priceLines && P.priceLines.length > 0) {{
              for (const pl of P.priceLines) {{
                try {{
                  mainSeries.createPriceLine({{
                    price: pl.price,
                    color: pl.color,
                    lineWidth: 1.5,
                    lineStyle: pl.lineStyle,
                    axisLabelVisible: true,
                    title: pl.title,
                  }});
                }} catch (e) {{}}
              }}
            }}

            // Moving Averages on Pane 0
            for (const m of P.maSeries) {{
              if (!m.data || m.data.length === 0) continue;
              const s = chart.addSeries(LightweightCharts.LineSeries, {{
                color: m.color,
                lineWidth: 1.2,
                priceLineVisible: false,
                lastValueVisible: false,
                crosshairMarkerVisible: false,
              }}, 0);
              s.setData(m.data);
            }}

            // Bounded Pattern Trendlines & Tradebook Entry/SL/Exit Segments on Pane 0
            if (P.patternLines && P.patternLines.length > 0) {{
              for (const pl of P.patternLines) {{
                if (!pl.data || pl.data.length < 2) continue;
                const ps = chart.addSeries(LightweightCharts.LineSeries, {{
                  color: pl.color || "#EA580C",
                  lineWidth: pl.lineWidth || 2,
                  lineStyle: pl.lineStyle !== undefined ? pl.lineStyle : 2,
                  priceLineVisible: false,
                  lastValueVisible: false,
                  crosshairMarkerVisible: false,
                }}, 0);
                ps.setData(pl.data);
              }}
            }}

            // Pane 1 (optional): RS Line
            let volPaneIdx = 1;
            let rsSeries = null;
            if (P.showRS && P.rsData.length > 0) {{
              rsSeries = chart.addSeries(LightweightCharts.LineSeries, {{
                color: "#2563EB",
                lineWidth: 1.5,
                priceLineVisible: false,
                lastValueVisible: false,
              }}, 1);
              rsSeries.setData(P.rsData);

              if (P.rsMarkers && P.rsMarkers.length > 0) {{
                try {{
                  if (typeof LightweightCharts.createSeriesMarkers === "function") {{
                    LightweightCharts.createSeriesMarkers(rsSeries, P.rsMarkers);
                  }} else if (typeof rsSeries.setMarkers === "function") {{
                    rsSeries.setMarkers(P.rsMarkers);
                  }}
                }} catch (e) {{}}
              }}
              volPaneIdx = 2;
            }}

            // Bottom Pane: Volume + 30D Vol MA
            let volSeries;
            if (P.volPlotType === "Line") {{
              volSeries = chart.addSeries(LightweightCharts.LineSeries, {{
                color: P.volUp,
                lineWidth: 1.2,
                priceFormat: {{ type: "volume" }},
                priceLineVisible: false,
              }}, volPaneIdx);
              volSeries.setData(P.volData.map(d => ({{ time: d.time, value: d.value }})));
            }} else {{
              volSeries = chart.addSeries(LightweightCharts.HistogramSeries, {{
                base: 0,
                priceFormat: {{ type: "volume" }},
                priceLineVisible: false,
              }}, volPaneIdx);
              volSeries.setData(P.volData);
            }}

            if (P.showVolMA && P.volMaData && P.volMaData.length > 0) {{
              const vmaSeries = chart.addSeries(LightweightCharts.LineSeries, {{
                color: "#64748B",
                lineWidth: 1.0,
                priceFormat: {{ type: "volume" }},
                priceLineVisible: false,
                lastValueVisible: false,
                crosshairMarkerVisible: false,
              }}, volPaneIdx);
              vmaSeries.setData(P.volMaData);
            }}

            // Independent per-pane PriceScaleMode (Log ONLY on Pane 0; Linear on RS & Volume)
            try {{
              chart.priceScale("right", 0).applyOptions({{
                mode: P.isLog ? LightweightCharts.PriceScaleMode.Logarithmic : LightweightCharts.PriceScaleMode.Normal,
                autoScale: true,
                scaleMargins: {{ top: 0.14, bottom: 0.08 }},
              }});
              if (P.showRS && rsSeries) {{
                chart.priceScale("right", 1).applyOptions({{
                  mode: LightweightCharts.PriceScaleMode.Normal,
                  autoScale: true,
                  scaleMargins: {{ top: 0.12, bottom: 0.12 }},
                }});
              }}
              chart.priceScale("right", volPaneIdx).applyOptions({{
                mode: LightweightCharts.PriceScaleMode.Normal,
                autoScale: true,
                scaleMargins: {{ top: 0.14, bottom: 0.0 }},
              }});
            }} catch (e) {{}}

            // LWC v5 Pane Stretch Factors
            try {{
              const panes = chart.panes();
              if (P.showRS && panes.length >= 3) {{
                panes[0].setStretchFactor(0.62);
                panes[1].setStretchFactor(0.18);
                panes[2].setStretchFactor(0.20);
              }} else if (!P.showRS && panes.length >= 2) {{
                panes[0].setStretchFactor(0.77);
                panes[1].setStretchFactor(0.23);
              }}
            }} catch (e) {{}}

            if (P.rsRating !== null) {{
              const b = document.getElementById("rs_{chart_uid}");
              b.textContent = "RS " + P.rsRating;
              b.style.display = "block";
            }}

            const baseData = P.chartType === "Line" ? P.lineClose : P.candles;
            const n = baseData.length;
            if (n > 0) {{
              if (P.initBars >= n) {{
                chart.timeScale().fitContent();
              }} else {{
                chart.timeScale().setVisibleLogicalRange({{ from: Math.max(0, n - P.initBars), to: n + 4 }});
              }}
            }}

            const lastTime = n > 0 ? baseData[n - 1].time : null;
            if (lastTime) updateHud(lastTime);

            chart.subscribeCrosshairMove(param => {{
              if (!param || !param.time) {{
                if (lastTime) updateHud(lastTime);
                return;
              }}
              let tKey = param.time;
              if (typeof tKey === "object" && tKey.year) {{
                tKey = tKey.year + "-" + String(tKey.month).padStart(2, "0") + "-" + String(tKey.day).padStart(2, "0");
              }}
              if (P.hudMap[tKey]) updateHud(tKey);
            }});

            if (typeof ResizeObserver !== "undefined") {{
              const ro = new ResizeObserver(entries => {{
                for (const entry of entries) {{
                  const w = Math.floor(entry.contentRect.width);
                  if (w > 80) chart.applyOptions({{ width: w }});
                }}
              }});
              ro.observe(container);
            }}
          }}

          window.__initCG_{chart_uid} = initChart;
          if (typeof LightweightCharts !== "undefined") {{
            initChart();
          }} else {{
            window.addEventListener("load", initChart);
          }}
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=height + 4, scrolling=False)


def render_chart_grid_body(
    df_source,
    key_prefix,
    symbol_col="TV_Symbol",
    fallback_symbol_col="name",
    rs_col="RS Rating",
    chg_col="Change %",
    close_col="Close",
    subtitle_col="Basic Industry",
    price_lines_fn=None,
    meta_badge_fn=None,
    default_per_page=8,
    default_cols=2,
    show_watchlist_add=True,
):
    """
    Core Chart View grid renderer (undecorated so parent tabs can embed it inside a unified
    Table/Chart View @st.fragment without nested-fragment errors).
    Uses shared per-symbol RAM caching + concurrent page/benchmark fetch + Page N+1 prefetch,
    and automatically draws Pattern Engine or Tradebook bounded overlays whenever present on rows.
    """
    if df_source is None or df_source.empty:
        st.info("No stocks available to display in Chart View.")
        return

    if "chart_settings" not in st.session_state or not isinstance(st.session_state.chart_settings, dict):
        st.session_state.chart_settings = dict(DEFAULT_CHART_SETTINGS)

    cfg = st.session_state.chart_settings
    rs_map = st.session_state.get("rs_rating_map") or get_nse_rs_rating_map()
    page_state_key = f"{key_prefix}_cg_page_num"
    page_sel_key = f"{key_prefix}_cg_page_sel"

    # Grid Controls Bar (auto-synced & auto-saved on every change)
    c1, c2, c3, c4, c5, c6, c7 = st.columns([0.95, 0.85, 0.85, 0.85, 0.8, 0.85, 1.35])

    with c1:
        tf_opts = ["1 Day", "1 Week"]
        saved_tf = cfg.get("grid_interval", cfg.get("interval", "1 Day"))
        if saved_tf not in tf_opts:
            saved_tf = "1 Day"
        tf_key = f"{key_prefix}_cg_tf"
        st.session_state[tf_key] = saved_tf
        grid_tf = st.selectbox(
            "Interval",
            options=tf_opts,
            key=tf_key,
            on_change=_on_grid_pref_change,
            args=("grid_interval", tf_key),
        )

    with c2:
        range_opts = ["3M", "6M", "1Y", "2Y"]
        saved_rng = cfg.get("grid_range", cfg.get("date_range", "6M"))
        if saved_rng not in range_opts:
            saved_rng = "6M"
        rng_key = f"{key_prefix}_cg_range"
        st.session_state[rng_key] = saved_rng
        grid_range = st.selectbox(
            "Range",
            options=range_opts,
            key=rng_key,
            on_change=_on_grid_pref_change,
            args=("grid_range", rng_key),
        )

    with c3:
        col_opts = [1, 2, 3]
        try:
            saved_cols = int(cfg.get("grid_cols", default_cols))
        except Exception:
            saved_cols = default_cols
        if saved_cols not in col_opts:
            saved_cols = 2
        cols_key = f"{key_prefix}_cg_cols"
        st.session_state[cols_key] = saved_cols
        n_cols = st.selectbox(
            "Columns",
            options=col_opts,
            format_func=lambda x: f"{x} Col" if x == 1 else f"{x} Cols",
            key=cols_key,
            on_change=_on_grid_pref_change,
            args=("grid_cols", cols_key),
        )

    with c4:
        pp_opts = [6, 8, 12, 16]
        try:
            saved_pp = int(cfg.get("grid_per_page", default_per_page))
        except Exception:
            saved_pp = default_per_page
        if saved_pp not in pp_opts:
            saved_pp = 8
        pp_key = f"{key_prefix}_cg_pp"
        st.session_state[pp_key] = saved_pp
        per_page = st.selectbox(
            "Per Page",
            options=pp_opts,
            key=pp_key,
            on_change=_on_grid_pref_change,
            args=("grid_per_page", pp_key, page_state_key, page_sel_key),
        )

    with c5:
        st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
        rs_key = f"{key_prefix}_cg_rs"
        st.session_state[rs_key] = bool(cfg.get("grid_show_rs", True))
        show_rs = st.checkbox(
            "RS Line",
            key=rs_key,
            on_change=_on_grid_pref_change,
            args=("grid_show_rs", rs_key),
        )

    with c6:
        st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
        wheel_key = f"{key_prefix}_cg_wheel"
        st.session_state[wheel_key] = bool(cfg.get("grid_wheel_zoom", False))
        wheel_zoom = st.checkbox(
            "Wheel Zoom",
            key=wheel_key,
            on_change=_on_grid_pref_change,
            args=("grid_wheel_zoom", wheel_key),
            help="Off by default so page scrolling stays smooth; drag chart or price axis to pan/zoom.",
        )

    wl_names = list(st.session_state.watchlists.keys())
    target_wl = wl_names[0] if wl_names else None
    with c7:
        if show_watchlist_add and wl_names:
            saved_wl = cfg.get("grid_target_wl")
            if saved_wl not in wl_names:
                active_wl = st.session_state.get("active_watchlist_name")
                saved_wl = active_wl if active_wl in wl_names else wl_names[0]
            wl_key = f"{key_prefix}_cg_wl"
            st.session_state[wl_key] = saved_wl
            target_wl = st.selectbox(
                "Quick-Add Watchlist",
                options=wl_names,
                key=wl_key,
                on_change=_on_grid_pref_change,
                args=("grid_target_wl", wl_key),
            )
        else:
            st.caption("Uses saved **Chart Settings** from Stock Research tab.")

    total_rows = len(df_source)
    total_pages = max(1, math.ceil(total_rows / per_page))

    # Clamp & synchronize both page_state_key and page_sel_key before rendering pagination widgets
    curr_page = max(1, min(total_pages, int(st.session_state.get(page_state_key, 1))))
    st.session_state[page_state_key] = curr_page
    st.session_state[page_sel_key] = curr_page

    # Pagination Strip (Top) — callback-driven so Next/Prev never conflict with dropdown state
    if total_pages > 1:
        p1, p2, p3 = st.columns([1.0, 2.2, 1.0])
        with p1:
            st.button(
                "⬅️ Prev Page",
                disabled=(curr_page <= 1),
                use_container_width=True,
                key=f"{key_prefix}_cg_prev_top",
                on_click=_step_grid_page,
                args=(page_state_key, page_sel_key, -1, total_pages),
            )
        with p2:
            st.selectbox(
                "Page",
                options=list(range(1, total_pages + 1)),
                format_func=lambda p: f"Page {p} of {total_pages}  ({(p - 1) * per_page + 1}–{min(p * per_page, total_rows)} of {total_rows} stocks)",
                key=page_sel_key,
                on_change=_on_page_sel_change,
                args=(page_state_key, page_sel_key, total_pages),
                label_visibility="collapsed",
            )
        with p3:
            st.button(
                "Next Page ➡️",
                disabled=(curr_page >= total_pages),
                use_container_width=True,
                key=f"{key_prefix}_cg_next_top",
                on_click=_step_grid_page,
                args=(page_state_key, page_sel_key, 1, total_pages),
            )
    else:
        st.caption(f"📈 Showing all **{total_rows}** charts · Drag to pan · Drag right price axis to scale.")

    start_idx = (curr_page - 1) * per_page
    end_idx = min(start_idx + per_page, total_rows)
    df_page = df_source.iloc[start_idx:end_idx].reset_index(drop=True)

    # Resolve clean official symbols for current page
    page_items = []
    has_sym_col = symbol_col in df_page.columns
    has_fb_col = fallback_symbol_col in df_page.columns
    for idx, row in enumerate(df_page.to_dict(orient="records")):
        raw_s = row.get(symbol_col) if has_sym_col else None
        if not raw_s or pd.isna(raw_s):
            raw_s = row.get(fallback_symbol_col) if has_fb_col else ""
        clean_s = _extract_clean_symbol(raw_s)
        off_s = resolve_official_nse_symbol(clean_s) if clean_s else ""
        page_items.append((idx, row, off_s or clean_s))

    unique_syms = tuple(dict.fromkeys([sym for _, _, sym in page_items if sym]))
    yf_interval = "1wk" if grid_tf == "1 Week" else "1d"
    bench_ticker = BENCHMARK_TICKER_MAP.get(cfg.get("rs_benchmark", "Nifty 500 (^CRSLDX)"), "^CRSLDX")

    # Fetch page stocks + active RS benchmark concurrently (0ms when already in per-symbol RAM cache)
    ohlcv_map, df_bench, _ = fetch_grid_page_data(
        unique_syms,
        period=grid_range,
        interval=yf_interval,
        benchmark_ticker=bench_ticker,
        include_benchmark=show_rs,
    )

    # Silently prefetch Page N+1 in the background so Next Page clicks have 0ms network wait
    if curr_page < total_pages:
        next_start = end_idx
        next_end = min(next_start + per_page, total_rows)
        next_syms = _extract_page_symbols(
            df_source.iloc[next_start:next_end],
            symbol_col=symbol_col,
            fallback_symbol_col=fallback_symbol_col,
        )
        if next_syms:
            prefetch_chart_ohlcv_async(
                next_syms,
                period=grid_range,
                interval=yf_interval,
                benchmark_ticker=bench_ticker,
                include_benchmark=show_rs,
                max_symbols=per_page,
            )

    card_height = 450 if n_cols == 1 else (360 if n_cols == 2 else 310)
    wl_existing_norm = (
        {normalize_ticker_key(x) for x in st.session_state.watchlists.get(target_wl, [])}
        if target_wl
        else set()
    )

    # Render Cards in Grid
    for row_start in range(0, len(page_items), n_cols):
        cols = st.columns(n_cols)
        for col_i in range(n_cols):
            pos = row_start + col_i
            if pos >= len(page_items):
                break
            item_idx, row, off_sym = page_items[pos]
            norm_s = normalize_ticker_key(off_sym)
            tv_sym = f"NSE:{norm_s}" if norm_s else ""

            rs_val = row.get(rs_col)
            if rs_val is None or pd.isna(rs_val):
                rs_val = rs_map.get(off_sym) or rs_map.get(norm_s)

            chg_val = pd.to_numeric(row.get(chg_col), errors="coerce")
            close_val = pd.to_numeric(row.get(close_col), errors="coerce")
            sub_txt = str(row.get(subtitle_col, "") or "")
            extra_badge = meta_badge_fn(row) if callable(meta_badge_fn) else ""
            p_lines = price_lines_fn(row) if callable(price_lines_fn) else None

            pat_ov = row.get("_pattern_overlay")
            if not isinstance(pat_ov, dict):
                pat_ov = None
            hide_banner = bool(pat_ov.get("hide_card_banner", False)) if pat_ov else False
            pat_label = str(row.get("Detected_Pattern", "") or "").strip()
            if pat_ov is None and pat_label:
                store_ov = st.session_state.get("pattern_overlays")
                if isinstance(store_ov, dict):
                    cand_ov = store_ov.get(off_sym) or store_ov.get(norm_s)
                    if isinstance(cand_ov, dict):
                        pat_ov = cand_ov
            if not pat_label and pat_ov and not hide_banner:
                pat_label = str(pat_ov.get("label", "") or "").strip()

            with cols[col_i]:
                with st.container(border=True):
                    # Card Header
                    price_part = f"₹{close_val:,.2f}" if pd.notna(close_val) else ""
                    chg_part = (
                        f" (<span style='color:{'#22c55e' if chg_val >= 0 else '#ef4444'};'>{chg_val:+.2f}%</span>)"
                        if pd.notna(chg_val)
                        else ""
                    )
                    rs_part = f" · <b>RS {int(rs_val)}</b>" if (rs_val is not None and pd.notna(rs_val)) else ""
                    badge_part = f" · {extra_badge}" if extra_badge else ""

                    st.markdown(
                        f"<div style='display:flex; justify-content:space-between; align-items:baseline; "
                        f"font-size:13px; margin-bottom:2px;'>"
                        f"<span><b>{off_sym}</b> {price_part}{chg_part}{rs_part}{badge_part}</span>"
                        f"<span style='font-size:11px; color:#94a3b8; max-width:45%; overflow:hidden; "
                        f"text-overflow:ellipsis; white-space:nowrap;'>{_html.escape(sub_txt)}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    if pat_label and not hide_banner:
                        st.markdown(
                            f"<div style='font-size:11px; font-weight:600; color:#fbbf24; "
                            f"background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.35); "
                            f"border-radius:4px; padding:2px 7px; margin-bottom:4px; "
                            f"white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>"
                            f"{_html.escape(pat_label)}</div>",
                            unsafe_allow_html=True,
                        )

                    # Lightweight Chart
                    df_sym_ohlcv = ohlcv_map.get(off_sym, pd.DataFrame())
                    uid = f"{key_prefix}_{curr_page}_{item_idx}_{norm_s.lower()}"
                    render_mini_lightweight_chart(
                        symbol=off_sym,
                        df_full=df_sym_ohlcv,
                        df_bench=df_bench,
                        cfg=cfg,
                        rs_rating=rs_val,
                        interval_override=grid_tf,
                        date_range_override=grid_range,
                        show_rs_override=show_rs,
                        wheel_zoom=wheel_zoom,
                        price_lines=p_lines,
                        pattern_overlay=pat_ov,
                        height=card_height,
                        chart_uid=uid,
                    )

                    # Card Footer Actions
                    tv_url = f"https://www.tradingview.com/chart/?symbol={tv_sym}"
                    scr_url = build_screener_url(off_sym)
                    if show_watchlist_add and target_wl:
                        fb1, fb2, fb3 = st.columns([1.1, 1.0, 1.1])
                        with fb1:
                            if st.button("🔍 Research", use_container_width=True, key=f"{uid}_res_btn"):
                                st.session_state._pending_research_sym = off_sym
                                st.session_state._switch_to_research_tab = True
                                st.session_state._research_scroll_top = True
                                if pat_ov:
                                    if "pattern_overlays" not in st.session_state or not isinstance(st.session_state.pattern_overlays, dict):
                                        st.session_state.pattern_overlays = {}
                                    st.session_state.pattern_overlays[off_sym] = pat_ov
                                    st.session_state.pattern_overlays[norm_s] = pat_ov
                                _rerun_app()
                        with fb2:
                            already_in = norm_s in wl_existing_norm
                            if st.button(
                                "✅ In WL" if already_in else "⭐ +WL",
                                disabled=already_in,
                                use_container_width=True,
                                key=f"{uid}_wl_btn",
                            ):
                                if tv_sym and tv_sym not in st.session_state.watchlists[target_wl]:
                                    st.session_state.watchlists[target_wl].append(tv_sym)
                                    save_watchlists(st.session_state.watchlists)
                                    st.toast(f"Added {tv_sym} to {target_wl}!", icon="⭐")
                                    st.rerun()
                        with fb3:
                            st.markdown(
                                f"<div style='text-align:right; padding-top:6px; font-size:12px;'>"
                                f"<a href='{tv_url}' target='_blank' style='text-decoration:none;'>↗️ TV</a> · "
                                f"<a href='{scr_url}' target='_blank' style='text-decoration:none;'>↗️ Scr</a>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        fb1, fb2 = st.columns([1.2, 1.2])
                        with fb1:
                            if st.button("🔍 Research", use_container_width=True, key=f"{uid}_res_btn"):
                                st.session_state._pending_research_sym = off_sym
                                st.session_state._switch_to_research_tab = True
                                st.session_state._research_scroll_top = True
                                if pat_ov:
                                    if "pattern_overlays" not in st.session_state or not isinstance(st.session_state.pattern_overlays, dict):
                                        st.session_state.pattern_overlays = {}
                                    st.session_state.pattern_overlays[off_sym] = pat_ov
                                    st.session_state.pattern_overlays[norm_s] = pat_ov
                                _rerun_app()
                        with fb2:
                            st.markdown(
                                f"<div style='text-align:right; padding-top:6px; font-size:12px;'>"
                                f"<a href='{tv_url}' target='_blank' style='text-decoration:none;'>↗️ TradingView</a> · "
                                f"<a href='{scr_url}' target='_blank' style='text-decoration:none;'>↗️ Screener</a>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

    # Bottom Pagination Repeat — synchronized via the same callbacks
    if total_pages > 1:
        b1, b2, b3 = st.columns([1.0, 2.2, 1.0])
        with b1:
            st.button(
                "⬅️ Prev Page",
                disabled=(curr_page <= 1),
                use_container_width=True,
                key=f"{key_prefix}_cg_prev_bot",
                on_click=_step_grid_page,
                args=(page_state_key, page_sel_key, -1, total_pages),
            )
        with b2:
            st.markdown(
                f"<div style='text-align:center; padding-top:6px; color:#94a3b8; font-size:13px;'>"
                f"Page <b>{curr_page}</b> of <b>{total_pages}</b> ({start_idx + 1}–{end_idx} of {total_rows})"
                f"</div>",
                unsafe_allow_html=True,
            )
        with b3:
            st.button(
                "Next Page ➡️",
                disabled=(curr_page >= total_pages),
                use_container_width=True,
                key=f"{key_prefix}_cg_next_bot",
                on_click=_step_grid_page,
                args=(page_state_key, page_sel_key, 1, total_pages),
            )


@_fragment
def render_chart_grid_view(
    df_source,
    key_prefix,
    symbol_col="TV_Symbol",
    fallback_symbol_col="name",
    rs_col="RS Rating",
    chg_col="Change %",
    close_col="Close",
    subtitle_col="Basic Industry",
    price_lines_fn=None,
    meta_badge_fn=None,
    default_per_page=8,
    default_cols=2,
    show_watchlist_add=True,
):
    """Standalone @st.fragment wrapper around render_chart_grid_body()."""
    render_chart_grid_body(
        df_source=df_source,
        key_prefix=key_prefix,
        symbol_col=symbol_col,
        fallback_symbol_col=fallback_symbol_col,
        rs_col=rs_col,
        chg_col=chg_col,
        close_col=close_col,
        subtitle_col=subtitle_col,
        price_lines_fn=price_lines_fn,
        meta_badge_fn=meta_badge_fn,
        default_per_page=default_per_page,
        default_cols=default_cols,
        show_watchlist_add=show_watchlist_add,
    )
