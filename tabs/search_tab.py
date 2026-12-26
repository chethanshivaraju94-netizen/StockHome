from concurrent.futures import ThreadPoolExecutor
import html as _html
import json
import math
import threading
import time
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from modules.config import parse_table_selection_multi
from modules.data import (
    BENCHMARK_TICKER_MAP,
    get_nse_stock_directory,
    get_nse_rs_rating_map,
    get_nse_circuit_bands,
    resolve_official_nse_symbol,
    apply_sector_industry_mapping,
    build_screener_url,
    fetch_stock_chart_data,
    fetch_stock_company_and_fundamentals,
    fetch_peer_group_table,
    normalize_ticker_key,
)
from modules.state import (
    DEFAULT_CHART_SETTINGS,
    save_chart_settings,
    save_watchlists,
)
from modules.styling import (
    get_left_aligned_column_config,
    get_circuit_badge_series,
    render_fundamentals_html_table,
)
from modules.chart_grid import (
    render_chart_grid_body,
    prefetch_table_top_charts,
    snap_pattern_overlay_to_bars,
)
from modules.ai_analyst import (
    show_fundamental_modal,
    run_gemini_fundamental_analysis,
    show_catalyst_modal,
)


_fragment = getattr(st, "fragment", lambda fn: fn)

try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except ImportError:
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            add_script_run_ctx,
            get_script_run_ctx,
        )
    except ImportError:
        add_script_run_ctx = None
        get_script_run_ctx = None


def _run_with_ctx(ctx, fn, *args, **kwargs):
    """Attaches Streamlit's ScriptRunContext to a short-lived worker thread before calling cached loaders."""
    if ctx is not None and add_script_run_ctx is not None:
        try:
            add_script_run_ctx(threading.current_thread(), ctx)
        except Exception:
            pass
    return fn(*args, **kwargs)


def _rerun_app():
    """Triggers a full-app rerun even when called from inside a @st.fragment."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def _compute_stage2_telemetry(df_daily, rs_rating):
    """Computes Minervini 8-Point Stage 2 Trend Template + ATR/Extension swing metrics."""
    if df_daily is None or df_daily.empty or len(df_daily) < 25:
        return None

    c = df_daily["Close"].astype(float)
    h = df_daily["High"].astype(float)
    l = df_daily["Low"].astype(float)

    close_now = float(c.iloc[-1])
    prev_close = float(c.iloc[-2]) if len(c) >= 2 else close_now
    chg_pct = ((close_now - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0

    adr_20 = float((((h / l) - 1.0) * 100.0).tail(20).mean())
    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_14 = float(tr.rolling(14, min_periods=5).mean().iloc[-1])

    sma50 = float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else np.nan
    sma150 = float(c.rolling(150).mean().iloc[-1]) if len(c) >= 150 else np.nan
    sma200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else np.nan
    sma200_1m_ago = float(c.rolling(200).mean().iloc[-22]) if len(c) >= 222 else np.nan

    lookback_52w = min(len(df_daily), 252)
    hi_52w = float(h.tail(lookback_52w).max())
    lo_52w = float(l.tail(lookback_52w).min())

    pct_off_52h = ((close_now - hi_52w) / hi_52w) * 100.0 if hi_52w > 0 else np.nan
    pct_above_52l = ((close_now - lo_52w) / lo_52w) * 100.0 if lo_52w > 0 else np.nan
    dist_50_pct = ((close_now - sma50) / sma50) * 100.0 if pd.notna(sma50) and sma50 > 0 else np.nan
    dist_50_atr = ((close_now - sma50) / atr_14) if (pd.notna(sma50) and atr_14 > 0) else np.nan

    rs_val = float(rs_rating) if (rs_rating is not None and pd.notna(rs_rating)) else np.nan
    checks = {
        "Price > 150 & 200 SMA": pd.notna(sma150) and pd.notna(sma200) and close_now > sma150 and close_now > sma200,
        "150 SMA > 200 SMA": pd.notna(sma150) and pd.notna(sma200) and sma150 > sma200,
        "200 SMA Trending Up (1M)": pd.notna(sma200) and pd.notna(sma200_1m_ago) and sma200 > sma200_1m_ago,
        "50 SMA > 150 & 200 SMA": pd.notna(sma50) and pd.notna(sma150) and pd.notna(sma200) and sma50 > sma150 and sma50 > sma200,
        "Price > 50 SMA": pd.notna(sma50) and close_now > sma50,
        "≥ 30% Above 52W Low": pd.notna(pct_above_52l) and pct_above_52l >= 30.0,
        "Within 25% of 52W High": pd.notna(pct_off_52h) and pct_off_52h >= -25.0,
        "RS Rating ≥ 70": pd.notna(rs_val) and rs_val >= 70.0,
    }
    score = sum(1 for v in checks.values() if v)

    return {
        "close": close_now,
        "chg_pct": chg_pct,
        "adr_20": adr_20,
        "atr_14": atr_14,
        "pct_off_52h": pct_off_52h,
        "pct_above_52l": pct_above_52l,
        "dist_50_pct": dist_50_pct,
        "dist_50_atr": dist_50_atr,
        "stage2_score": score,
        "stage2_checks": checks,
    }


def _render_lightweight_chart(
    symbol,
    df_full,
    df_bench,
    earnings_dates,
    cfg,
    rs_rating=None,
    interval_override=None,
    height=590,
    chart_uid="main",
    pattern_overlay=None,
):
    """
    Renders a native interactive TradingView Lightweight Charts v5.2.0 widget with
    vectorized NumPy/zip serialization, per-pane price scales, 5 MAs, AVWAP, RS New High dots,
    Pocket Pivots, Earnings markers, and optional Pattern Engine trendlines/trigger markers.
    """
    if df_full is None or df_full.empty:
        st.warning("Chart OHLCV data is currently unavailable on Yahoo Finance for this symbol.")
        return

    interval_lbl = interval_override or cfg.get("interval", "1 Day")
    is_weekly = interval_lbl == "1 Week"

    df = df_full.copy()
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        st.warning("Chart OHLCV data is empty for this symbol.")
        return

    # 1. Moving Averages on full history (5 configurable slots)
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

    # 2. Volume MA + Pocket Pivot scanner markers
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

    # 3. Relative Strength Line vs Benchmark + 52W RS New High dots
    show_rs = (
        cfg.get("rs_benchmark", "None") != "None"
        and df_bench is not None
        and not df_bench.empty
    )
    if show_rs:
        bench_c = df_bench["Close"].reindex(df.index, method="ffill").bfill()
        df["_rs_line"] = (df["Close"] / bench_c) * 100.0
        rs_lb = 52 if is_weekly else 252
        df["_rs_new_hi"] = df["_rs_line"] >= df["_rs_line"].rolling(rs_lb, min_periods=20).max()

    # 4. Initial visible window bar count
    bars_per_range = (
        {"3M": 13, "6M": 26, "1Y": 52, "2Y": 104, "3Y": 156, "5Y": 260}
        if is_weekly
        else {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504, "3Y": 756, "5Y": 1260}
    )
    init_bars = bars_per_range.get(cfg.get("date_range", "1Y"), 52 if is_weekly else 252)

    # 5. Anchored VWAP from Swing High inside the initial visible window
    avwap_data = []
    if cfg.get("show_avwap", False) and len(df) > 5:
        win_start = max(0, len(df) - init_bars)
        win_slice = df.iloc[win_start:]
        hi_dt = win_slice["High"].idxmax()
        anchor_pos = int(df.index.get_loc(hi_dt))
        tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
        vol_slice = vol_s.iloc[anchor_pos:]
        cum_pv = (tp.iloc[anchor_pos:] * vol_slice).cumsum()
        cum_v = vol_slice.cumsum().replace(0, np.nan)
        avwap_s = cum_pv / cum_v
        av_times = avwap_s.index.strftime("%Y-%m-%d").tolist()
        av_vals = np.round(avwap_s.to_numpy(dtype=np.float64), 4).tolist()
        avwap_data = [
            {"time": t_s, "value": v}
            for t_s, v in zip(av_times, av_vals)
            if math.isfinite(v)
        ]

    # 6. Fast vectorized array extraction (replaces df.iterrows)
    times = df.index.strftime("%Y-%m-%d").tolist()
    opens = np.round(df["Open"].to_numpy(dtype=np.float64), 4)
    highs = np.round(df["High"].to_numpy(dtype=np.float64), 4)
    lows = np.round(df["Low"].to_numpy(dtype=np.float64), 4)
    closes = np.round(df["Close"].to_numpy(dtype=np.float64), 4)
    vols = np.round(vol_s.to_numpy(dtype=np.float64), 2)
    prev_cs = df["_prev_c"].to_numpy(dtype=np.float64)
    is_pps = df["_is_pp"].fillna(False).to_numpy(dtype=bool)
    vol_mas = np.round(df["_vol_ma"].to_numpy(dtype=np.float64), 2)

    valid_mask = np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
    if not valid_mask.any():
        st.warning("Chart OHLCV data is empty for this symbol.")
        return

    chart_type = cfg.get("chart_type", "Candles")
    is_line_chart = chart_type == "Line"
    show_markers = bool(cfg.get("scanner_markers", True))
    show_vol_ma = bool(cfg.get("show_vol_ma", True))
    vol_up_c = cfg.get("vol_up_color", "#26A69A")
    vol_dn_c = cfg.get("vol_down_color", "#EF5350")
    pp_c = cfg.get("pp_color", "#2563EB")

    # Pre-extract MA arrays once
    ma_arrays = [
        (m["label"], m["color"], np.round(df[m["key"]].to_numpy(dtype=np.float64), 4).tolist())
        for m in ma_configs
    ]
    ma_series_payload = [{"label": lbl, "color": col, "data": []} for lbl, col, _ in ma_arrays]

    candles = []
    line_close = []
    vol_data = []
    hud_map = {}

    opens_l = opens.tolist()
    highs_l = highs.tolist()
    lows_l = lows.tolist()
    closes_l = closes.tolist()
    vols_l = vols.tolist()
    prev_cs_l = prev_cs.tolist()
    is_pps_l = is_pps.tolist()
    valid_l = valid_mask.tolist()

    for idx_b, (t_str, o, h, l, c, v, pc, pp, ok) in enumerate(zip(
        times, opens_l, highs_l, lows_l, closes_l, vols_l, prev_cs_l, is_pps_l, valid_l
    )):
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

        ma_vals_for_hud = {}
        for m_idx, (m_lbl, _, m_arr) in enumerate(ma_arrays):
            mv = m_arr[idx_b]
            if math.isfinite(mv):
                ma_series_payload[m_idx]["data"].append({"time": t_str, "value": mv})
                ma_vals_for_hud[m_lbl] = round(mv, 2)

        chg_abs = (c - pc) if has_pc else (c - o)
        chg_pct = (chg_abs / pc * 100.0) if has_pc else 0.0
        hud_map[t_str] = {
            "o": round(o, 2),
            "h": round(h, 2),
            "l": round(l, 2),
            "c": round(c, 2),
            "chg": round(chg_abs, 2),
            "chgp": round(chg_pct, 2),
            "v": int(v_clean),
            "pp": is_pp,
            "mas": ma_vals_for_hud,
        }

    vol_ma_data = (
        [
            {"time": t_str, "value": vma}
            for t_str, vma, ok in zip(times, vol_mas.tolist(), valid_l)
            if ok and math.isfinite(vma)
        ]
        if show_vol_ma
        else []
    )

    rs_data = []
    rs_markers = []
    if show_rs and "_rs_line" in df.columns:
        rs_arr = np.round(df["_rs_line"].to_numpy(dtype=np.float64), 4).tolist()
        rs_hi_arr = df["_rs_new_hi"].fillna(False).to_numpy(dtype=bool).tolist()
        for t_str, rv, rhi, ok in zip(times, rs_arr, rs_hi_arr, valid_l):
            if ok and math.isfinite(rv):
                rs_data.append({"time": t_str, "value": rv})
                if show_markers and rhi:
                    rs_markers.append({
                        "time": t_str,
                        "position": "inBar",
                        "color": "#7C3AED",
                        "shape": "circle",
                        "size": 0.4,
                    })

    # 7. Earnings markers (unit-safe calendar ordinal binary search snapped to nearest trading bar)
    earnings_markers = []
    if show_markers and earnings_dates and len(times) > 0:
        try:
            bar_ords = np.fromiter((d.toordinal() for d in df.index.date), dtype=np.int64, count=len(df.index))
        except Exception:
            bar_ords = np.fromiter((pd.Timestamp(t).date().toordinal() for t in times), dtype=np.int64, count=len(times))
        max_days = 7 if is_weekly else 3
        seen_e = set()
        for ed in sorted(set(earnings_dates)):
            try:
                ed_ord = pd.Timestamp(ed).date().toordinal()
            except Exception:
                continue
            pos = int(np.searchsorted(bar_ords, ed_ord))
            best_i = None
            best_diff = max_days + 1
            for cand_i in (pos - 1, pos, pos + 1):
                if 0 <= cand_i < len(bar_ords) and valid_l[cand_i]:
                    diff = abs(int(bar_ords[cand_i]) - ed_ord)
                    if diff < best_diff:
                        best_diff = diff
                        best_i = cand_i
            if best_i is not None and best_diff <= max_days:
                t_hit = times[best_i]
                if t_hit not in seen_e:
                    seen_e.add(t_hit)
                    earnings_markers.append({
                        "time": t_hit,
                        "position": "belowBar",
                        "color": "#4F46E5",
                        "shape": "square",
                        "text": "E",
                        "size": 1,
                    })

    # 8. Pattern Engine trendlines & trigger markers (merged cleanly with Earnings markers)
    pattern_lines, pattern_markers = snap_pattern_overlay_to_bars(
        pattern_overlay, df.index, times, valid_l, is_weekly=is_weekly
    )
    pane0_markers = sorted(earnings_markers + pattern_markers, key=lambda x: x["time"])

    is_light = cfg.get("theme", "Light") == "Light"
    payload = {
        "symbol": symbol,
        "tf": "1W" if is_weekly else "1D",
        "isWeekly": is_weekly,
        "chartType": chart_type,
        "isLog": cfg.get("price_scale", "Logarithmic") == "Logarithmic",
        "isLight": is_light,
        "showRS": show_rs and len(rs_data) > 0,
        "rsBench": cfg.get("rs_benchmark", "").split(" (")[0],
        "rsRating": int(rs_rating) if (rs_rating is not None and pd.notna(rs_rating)) else None,
        "volPlotType": cfg.get("vol_plot_type", "Columns"),
        "showVolMA": show_vol_ma,
        "bodyUp": cfg.get("body_up_color", "#089981"),
        "bodyDn": cfg.get("body_down_color", "#F23645"),
        "wickUp": cfg.get("wick_up_color", "#089981"),
        "wickDn": cfg.get("wick_down_color", "#F23645"),
        "volUp": vol_up_c,
        "initBars": init_bars,
        "rangeButtons": bars_per_range,
        "candles": candles,
        "lineClose": line_close,
        "maSeries": ma_series_payload,
        "avwap": avwap_data,
        "patternLines": pattern_lines,
        "rsData": rs_data,
        "rsMarkers": rs_markers,
        "volData": vol_data,
        "volMaData": vol_ma_data,
        "pane0Markers": pane0_markers,
        "hudMap": hud_map,
        "height": height,
    }

    payload_json = json.dumps(payload, separators=(",", ":"))
    bg = "#FFFFFF" if is_light else "#0E1117"
    fg = "#1E293B" if is_light else "#E2E8F0"
    sub_fg = "#475569" if is_light else "#94A3B8"
    btn_bg = "#F1F5F9" if is_light else "#1E222D"
    btn_border = "#CBD5E1" if is_light else "#334155"
    btn_hover = "#E2E8F0" if is_light else "#2B3245"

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
          border: 1px solid {btn_border};
          border-radius: 8px;
          box-sizing: border-box;
          overflow: hidden;
          background: {bg};
        }}
        #chart_{chart_uid} {{
          width: 100%;
          height: 100%;
        }}
        .hud-top {{
          position: absolute;
          top: 8px; left: 12px;
          z-index: 20;
          pointer-events: none;
          background: {bg}D9;
          padding: 4px 8px;
          border-radius: 6px;
          max-width: 72%;
        }}
        .hud-main {{
          font-size: 13px;
          font-weight: 600;
          line-height: 1.35;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        .hud-sub {{
          font-size: 11.5px;
          color: {sub_fg};
          line-height: 1.35;
          margin-top: 2px;
        }}
        .toolbar {{
          position: absolute;
          top: 8px; right: 72px;
          z-index: 25;
          display: flex;
          align-items: center;
          gap: 4px;
        }}
        .tb-btn {{
          background: {btn_bg};
          color: {fg};
          border: 1px solid {btn_border};
          border-radius: 5px;
          padding: 3px 7px;
          font-size: 11px;
          font-weight: 600;
          cursor: pointer;
          transition: background 0.15s;
        }}
        .tb-btn:hover {{
          background: {btn_hover};
        }}
        .rs-badge {{
          background: rgba(37, 99, 235, 0.14);
          color: {fg};
          border: 1px solid #2563EB;
          border-radius: 5px;
          padding: 3px 8px;
          font-size: 12px;
          font-weight: 700;
          margin-left: 4px;
        }}
      </style>
      <script src="https://unpkg.com/lightweight-charts@5.2.0/dist/lightweight-charts.standalone.production.js"
              onerror="var s=document.createElement('script');s.src='https://cdn.jsdelivr.net/npm/lightweight-charts@5.2.0/dist/lightweight-charts.standalone.production.js';s.onload=window.__initLWC_{chart_uid};document.head.appendChild(s);"></script>
    </head>
    <body>
      <div class="wrap">
        <div class="hud-top">
          <div class="hud-main" id="hud_main_{chart_uid}"></div>
          <div class="hud-sub" id="hud_sub_{chart_uid}"></div>
        </div>
        <div class="toolbar" id="tb_{chart_uid}">
          <button class="tb-btn" data-range="3M">3M</button>
          <button class="tb-btn" data-range="6M">6M</button>
          <button class="tb-btn" data-range="1Y">1Y</button>
          <button class="tb-btn" data-range="2Y">2Y</button>
          <button class="tb-btn" data-range="ALL">All</button>
          <button class="tb-btn" data-range="FIT">Reset</button>
          <span class="rs-badge" id="rs_badge_{chart_uid}" style="display:none;"></span>
        </div>
        <div id="chart_{chart_uid}"></div>
      </div>

      <script>
        (function() {{
          const P = {payload_json};
          let initialized = false;

          function fmtVol(v) {{
            if (v >= 1e7) return (v / 1e7).toFixed(2) + " Cr";
            if (v >= 1e5) return (v / 1e5).toFixed(2) + " L";
            if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
            return String(v);
          }}

          function updateHud(tStr) {{
            const b = P.hudMap[tStr];
            if (!b) return;
            const cHex = b.chg >= 0 ? "#089981" : "#F23645";
            const sign = b.chg >= 0 ? "+" : "";
            const ppTag = b.pp ? " <span style='color:#2563EB;font-weight:700;'>● PP</span>" : "";
            document.getElementById("hud_main_{chart_uid}").innerHTML =
              "<b>" + P.symbol + " · " + P.tf + " · NSE</b> &nbsp;" +
              "<span style='font-weight:500;color:{sub_fg};'>" + tStr + "</span> &nbsp;" +
              "<span style='color:" + cHex + ";'>" +
              "O:" + b.o.toFixed(2) + " H:" + b.h.toFixed(2) + " L:" + b.l.toFixed(2) + " C:" + b.c.toFixed(2) +
              " (" + sign + b.chg.toFixed(2) + " / " + sign + b.chgp.toFixed(2) + "%)</span>" +
              " &nbsp; Vol:" + fmtVol(b.v) + ppTag;

            let maHtml = "";
            for (const m of P.maSeries) {{
              if (b.mas && b.mas[m.label] !== undefined) {{
                maHtml += "<span style='color:" + m.color + ";font-weight:600;margin-right:10px;'>" +
                          m.label + ": " + b.mas[m.label].toFixed(2) + "</span>";
              }}
            }}
            if (P.showRS) {{
              maHtml += "<span style='color:#2563EB;font-weight:600;'>RS vs " + P.rsBench + "</span>";
            }}
            document.getElementById("hud_sub_{chart_uid}").innerHTML = maHtml;
          }}

          function initChart() {{
            if (initialized || typeof LightweightCharts === "undefined") return;
            initialized = true;

            const container = document.getElementById("chart_{chart_uid}");
            const bg = P.isLight ? "#FFFFFF" : "#0E1117";
            const fg = P.isLight ? "#1E293B" : "#E2E8F0";
            const grid = P.isLight ? "#F1F5F9" : "#1E222D";
            const border = P.isLight ? "#CBD5E1" : "#2B2F3E";

            const chart = LightweightCharts.createChart(container, {{
              width: container.clientWidth || 900,
              height: P.height - 2,
              layout: {{
                background: {{ type: LightweightCharts.ColorType.Solid, color: bg }},
                textColor: fg,
                fontSize: 11,
                attributionLogo: true,
                panes: {{
                  separatorColor: border,
                  separatorHoverColor: "#2563EB",
                  enableResize: true,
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
                rightOffset: 6,
                barSpacing: 7,
                minBarSpacing: 1.5,
                fixLeftEdge: false,
                timeVisible: false,
              }},
              handleScroll: {{
                mouseWheel: true,
                pressedMouseMove: true,
                horzTouchDrag: true,
                vertTouchDrag: true,
              }},
              handleScale: {{
                axisPressedMouseMove: true,
                mouseWheel: true,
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
                lineWidth: 2,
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

            // Earnings + Pattern Engine trigger markers on Pane 0
            if (P.pane0Markers && P.pane0Markers.length > 0) {{
              try {{
                if (typeof LightweightCharts.createSeriesMarkers === "function") {{
                  LightweightCharts.createSeriesMarkers(mainSeries, P.pane0Markers);
                }} else if (typeof mainSeries.setMarkers === "function") {{
                  mainSeries.setMarkers(P.pane0Markers);
                }}
              }} catch (e) {{}}
            }}

            // Moving Averages on Pane 0 (up to 5 MAs)
            for (const m of P.maSeries) {{
              if (!m.data || m.data.length === 0) continue;
              const s = chart.addSeries(LightweightCharts.LineSeries, {{
                color: m.color,
                lineWidth: 1.5,
                priceLineVisible: false,
                lastValueVisible: false,
                crosshairMarkerVisible: false,
              }}, 0);
              s.setData(m.data);
            }}

            // Anchored VWAP from Swing High on Pane 0
            if (P.avwap && P.avwap.length > 0) {{
              const av = chart.addSeries(LightweightCharts.LineSeries, {{
                color: "#9333EA",
                lineWidth: 1.6,
                lineStyle: LightweightCharts.LineStyle.Dashed,
                priceLineVisible: false,
                lastValueVisible: false,
                crosshairMarkerVisible: false,
              }}, 0);
              av.setData(P.avwap);
            }}

            // Pattern Engine Trendlines & Base Channels on Pane 0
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

            // Pane 1 (optional): Relative Strength Line + 52W RS New High Dots
            let volPaneIdx = 1;
            let rsSeries = null;
            if (P.showRS && P.rsData.length > 0) {{
              rsSeries = chart.addSeries(LightweightCharts.LineSeries, {{
                color: "#2563EB",
                lineWidth: 1.8,
                priceLineVisible: false,
                lastValueVisible: true,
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

            // Bottom Pane: Volume + Pocket Pivot highlights + 30D Volume MA
            let volSeries;
            if (P.volPlotType === "Line") {{
              volSeries = chart.addSeries(LightweightCharts.LineSeries, {{
                color: P.volUp,
                lineWidth: 1.5,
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
                lineWidth: 1.2,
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
                scaleMargins: {{ top: 0.12, bottom: 0.08 }},
              }});
              if (P.showRS && rsSeries) {{
                chart.priceScale("right", 1).applyOptions({{
                  mode: LightweightCharts.PriceScaleMode.Normal,
                  autoScale: true,
                  scaleMargins: {{ top: 0.14, bottom: 0.14 }},
                }});
              }}
              chart.priceScale("right", volPaneIdx).applyOptions({{
                mode: LightweightCharts.PriceScaleMode.Normal,
                autoScale: true,
                scaleMargins: {{ top: 0.14, bottom: 0.0 }},
              }});
            }} catch (e) {{}}

            // Proportionally size panes using LWC v5 setStretchFactor
            try {{
              const panes = chart.panes();
              if (P.showRS && panes.length >= 3) {{
                panes[0].setStretchFactor(0.60);
                panes[1].setStretchFactor(0.20);
                panes[2].setStretchFactor(0.20);
              }} else if (!P.showRS && panes.length >= 2) {{
                panes[0].setStretchFactor(0.76);
                panes[1].setStretchFactor(0.24);
              }}
            }} catch (e) {{}}

            // RS Rating Badge
            if (P.rsRating !== null) {{
              const badge = document.getElementById("rs_badge_{chart_uid}");
              badge.textContent = "RS: " + P.rsRating;
              badge.style.display = "inline-block";
            }}

            const baseData = P.chartType === "Line" ? P.lineClose : P.candles;
            function setVisibleBars(count) {{
              const n = baseData.length;
              if (n === 0) return;
              if (count >= n) {{
                chart.timeScale().fitContent();
              }} else {{
                chart.timeScale().setVisibleLogicalRange({{ from: Math.max(0, n - count), to: n + 5 }});
              }}
            }}

            setVisibleBars(P.initBars);

            document.querySelectorAll("#tb_{chart_uid} .tb-btn").forEach(btn => {{
              btn.addEventListener("click", () => {{
                const r = btn.getAttribute("data-range");
                if (r === "ALL") {{
                  chart.timeScale().fitContent();
                }} else if (r === "FIT") {{
                  setVisibleBars(P.initBars);
                }} else if (P.rangeButtons[r]) {{
                  setVisibleBars(P.rangeButtons[r]);
                }}
              }});
            }});

            const lastTime = baseData.length > 0 ? baseData[baseData.length - 1].time : null;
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
              if (P.hudMap[tKey]) {{
                updateHud(tKey);
              }}
            }});

            if (typeof ResizeObserver !== "undefined") {{
              const ro = new ResizeObserver(entries => {{
                for (const entry of entries) {{
                  const w = Math.floor(entry.contentRect.width);
                  if (w > 100) chart.applyOptions({{ width: w }});
                }}
              }});
              ro.observe(container);
            }}
          }}

          window.__initLWC_{chart_uid} = initChart;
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
    components.html(html_code, height=height + 6, scrolling=False)


@st.dialog("⚙️ Chart Settings", width="medium")
def _show_chart_settings_dialog():
    cfg = dict(st.session_state.chart_settings)

    c1, c2 = st.columns(2)
    with c1:
        interval = st.selectbox("Interval:", ["1 Day", "1 Week"], index=["1 Day", "1 Week"].index(cfg.get("interval", "1 Day")))
        scanner_markers = st.checkbox("Scanner Markers (Pocket Pivots, RS New High, Earnings)", value=bool(cfg.get("scanner_markers", True)))
    with c2:
        ranges = ["3M", "6M", "1Y", "2Y", "3Y", "5Y"]
        date_range = st.selectbox("Initial Date Range:", ranges, index=ranges.index(cfg.get("date_range", "1Y")))
        multi_tf = st.checkbox("Multi Timeframe Charts (1 × 2 Daily + Weekly)", value=bool(cfg.get("multi_timeframe", False)))

    st.markdown("##### Moving Averages (5 Slots)")
    ma_updates = {}
    for i in range(1, 6):
        mc1, mc2, mc3, mc4 = st.columns([0.55, 1.1, 1.1, 0.75])
        with mc1:
            ma_updates[f"ma{i}_en"] = st.checkbox(f"MA{i}", value=bool(cfg.get(f"ma{i}_en", True)), key=f"cs_ma{i}_en")
        with mc2:
            curr_t = cfg.get(f"ma{i}_type", "SMA")
            ma_updates[f"ma{i}_type"] = st.selectbox("Type", ["EMA", "SMA"], index=0 if curr_t == "EMA" else 1, key=f"cs_ma{i}_type", label_visibility="collapsed")
        with mc3:
            default_len = 150 if i == 5 else 50
            ma_updates[f"ma{i}_len"] = st.number_input("Len", min_value=2, max_value=400, value=int(cfg.get(f"ma{i}_len", default_len)), step=1, key=f"cs_ma{i}_len", label_visibility="collapsed")
        with mc4:
            default_col = "#8E24AA" if i == 5 else "#2563EB"
            ma_updates[f"ma{i}_color"] = st.color_picker("Color", value=cfg.get(f"ma{i}_color", default_col), key=f"cs_ma{i}_color", label_visibility="collapsed")

    st.markdown("##### Scale, Style & Custom Indicators")
    s1, s2 = st.columns(2)
    with s1:
        chart_types = ["Candles", "HLC Bars", "OHLC Bars", "Line"]
        chart_type = st.selectbox("Chart Type:", chart_types, index=chart_types.index(cfg.get("chart_type", "Candles")))
        price_scale = st.selectbox("Price Scale:", ["Logarithmic", "Linear"], index=0 if cfg.get("price_scale", "Logarithmic") == "Logarithmic" else 1)
        theme = st.selectbox("Chart Theme:", ["Light", "Dark"], index=0 if cfg.get("theme", "Light") == "Light" else 1)
    with s2:
        bench_opts = list(BENCHMARK_TICKER_MAP.keys())
        curr_b = cfg.get("rs_benchmark", bench_opts[0])
        rs_benchmark = st.selectbox("Custom Indicator (RS Relative To):", bench_opts, index=bench_opts.index(curr_b) if curr_b in bench_opts else 0)
        vol_plot_type = st.selectbox("Volume Plot Type:", ["Columns", "Line"], index=0 if cfg.get("vol_plot_type", "Columns") == "Columns" else 1)
        show_avwap = st.checkbox("Anchored VWAP (from Swing High)", value=bool(cfg.get("show_avwap", False)))
        show_vol_ma = st.checkbox("Show 30D Volume MA", value=bool(cfg.get("show_vol_ma", True)))

    st.markdown("##### Colors")
    cl1, cl2, cl3, cl4, cl5 = st.columns(5)
    with cl1: body_up = st.color_picker("Up Body", value=cfg.get("body_up_color", "#089981"))
    with cl2: body_dn = st.color_picker("Down Body", value=cfg.get("body_down_color", "#F23645"))
    with cl3: vol_up = st.color_picker("Vol Up", value=cfg.get("vol_up_color", "#26A69A"))
    with cl4: vol_dn = st.color_picker("Vol Down", value=cfg.get("vol_down_color", "#EF5350"))
    with cl5: pp_col = st.color_picker("Pocket Pivot", value=cfg.get("pp_color", "#2563EB"))

    b_reset, b_save = st.columns(2)
    with b_reset:
        if st.button("🔄 Reset Defaults", use_container_width=True):
            st.session_state.chart_settings = dict(DEFAULT_CHART_SETTINGS)
            save_chart_settings(st.session_state.chart_settings)
            st.rerun()
    with b_save:
        if st.button("💾 Save Settings", type="primary", use_container_width=True):
            new_cfg = dict(cfg)
            new_cfg.update(ma_updates)
            new_cfg.update({
                "interval": interval,
                "date_range": date_range,
                "scanner_markers": scanner_markers,
                "multi_timeframe": multi_tf,
                "chart_layout": "1 x 2" if multi_tf else "1 x 1",
                "chart_type": chart_type,
                "price_scale": price_scale,
                "theme": theme,
                "rs_benchmark": rs_benchmark,
                "vol_plot_type": vol_plot_type,
                "show_avwap": show_avwap,
                "show_vol_ma": show_vol_ma,
                "body_up_color": body_up,
                "body_down_color": body_dn,
                "wick_up_color": body_up,
                "wick_down_color": body_dn,
                "vol_up_color": vol_up,
                "vol_down_color": vol_dn,
                "pp_color": pp_col,
            })
            st.session_state.chart_settings = new_cfg
            save_chart_settings(new_cfg)
            st.success("Chart settings saved!")
            st.rerun()


@_fragment
def _render_peer_group_fragment(official_sym, vol_period_days, wl_names):
    """
    Isolated @st.fragment for Peer Scope (Basic Industry / Industry / Sector),
    Table View <-> Chart View toggle, row selection, Watchlist bulk-add, and Chart View pagination
    without re-rendering the main Lightweight Chart or fundamentals tables above.
    """
    peer_level = st.session_state.get("research_peer_level", "Basic Industry")
    peer_df, _, group_name, total_peers = fetch_peer_group_table(
        official_sym, peer_level=peer_level, vol_period_days=vol_period_days
    )

    ph1, ph2, ph3 = st.columns([2.2, 1.35, 1.25])
    with ph1:
        st.markdown(f"#### 🏆 Peer Group — **{group_name}** ({total_peers} Stocks)")
    with ph2:
        st.radio(
            "Peer Scope:",
            options=["Basic Industry", "Industry", "Sector"],
            horizontal=True,
            key="research_peer_level",
            label_visibility="collapsed",
        )
    with ph3:
        peer_view_mode = st.radio(
            "Display Mode:",
            options=["📋 Table View", "📈 Chart View"],
            horizontal=True,
            key="research_peer_view_mode",
            label_visibility="collapsed",
        )

    if peer_df is None or peer_df.empty:
        st.info("No peer group data found for this classification.")
        return

    valid_rs = peer_df["RS Rating"].dropna()
    med_rs = int(valid_rs.median()) if not valid_rs.empty else "N/A"
    above_50 = int((peer_df["Close"] > peer_df["SMA50"]).sum()) if "SMA50" in peer_df.columns else 0
    pct_above_50 = round((above_50 / max(len(peer_df), 1)) * 100.0, 1)

    df_rs_ranked = peer_df.assign(
        _rs_s=pd.to_numeric(peer_df["RS Rating"], errors="coerce").fillna(-1),
        _mc_s=peer_df["Market Cap (₹ Cr)"].fillna(-1),
    ).sort_values(by=["_rs_s", "_mc_s"], ascending=[False, False])
    leader_row = df_rs_ranked.iloc[0] if not df_rs_ranked.empty else None
    leader_rs = int(leader_row["RS Rating"]) if (leader_row is not None and pd.notna(leader_row["RS Rating"])) else "N/A"
    leader_txt = f"{leader_row['name']} (RS {leader_rs})" if leader_row is not None else "N/A"

    df_p = peer_df.copy()
    if "_norm_name" not in df_p.columns:
        df_p["_norm_name"] = df_p["name"].apply(normalize_ticker_key)

    wl_dot_map = {}
    for wl_name, sym_list in st.session_state.watchlists.items():
        wl_lower = wl_name.lower()
        dot = (
            "🔵" if "breakout" in wl_lower else
            "🟡" if "weekly" in wl_lower else
            "🟢" if "focus" in wl_lower else
            "🟠" if "bulk" in wl_lower else
            "🔴" if "sold" in wl_lower else "🟣"
        )
        for s in sym_list:
            bare_s = normalize_ticker_key(s)
            if dot not in wl_dot_map.get(bare_s, ""):
                wl_dot_map[bare_s] = wl_dot_map.get(bare_s, "") + dot

    nse_bands_map = get_nse_circuit_bands()
    is_circuit = get_circuit_badge_series(df_p, nse_bands_map)
    df_p["_is_circuit"] = is_circuit

    def _fmt_verdict(v_str):
        if v_str == "PASS 🟢": return "🟢 PASS"
        if v_str == "WATCHLIST 🟡": return "🟡 WATCHLIST"
        if v_str == "FAIL 🔴": return "🔴 FAIL"
        return v_str

    fund_badge_map = {
        normalize_ticker_key(k): f"{_fmt_verdict(v.get('verdict', ''))} ({v.get('date', '')})"
        for k, v in st.session_state.fundamental_reports.items()
    }
    df_p["Fundamental"] = df_p["_norm_name"].map(fund_badge_map).fillna("⚪ Not Analyzed")

    df_p["name"] = [
        f"{'⭐ ' if is_t else ''}{nm}{' 🚨' if circ else ''}{(' ' + wl_dot_map[nn]) if nn in wl_dot_map else ''}".strip()
        for is_t, nm, nn, circ in zip(
            df_p["_is_target"].tolist(),
            df_p["name"].tolist(),
            df_p["_norm_name"].tolist(),
            is_circuit.tolist(),
        )
    ]

    if peer_view_mode == "📈 Chart View":
        st.caption(
            f"📊 **Group Health:** #1 RS Leader: **{leader_txt}** &nbsp;|&nbsp; "
            f"Median RS: **{med_rs}** &nbsp;|&nbsp; "
            f"Peers > 50 SMA: **{above_50}/{len(peer_df)} ({pct_above_50}%)** &nbsp;|&nbsp; "
            f"Sorted by RS Rating (searched stock first)."
        )
        render_chart_grid_body(
            df_p,
            key_prefix=f"peer_{normalize_ticker_key(official_sym)}_{normalize_ticker_key(peer_level)}",
            symbol_col="TV_Symbol",
            fallback_symbol_col="name",
            rs_col="RS Rating",
            chg_col="Change %",
            close_col="Close",
            subtitle_col="Basic Industry",
            default_per_page=8,
            default_cols=2,
            show_watchlist_add=True,
        )
    else:
        # Silently pre-warm Page 1 peer stocks + RS benchmark while viewing Peer Table
        prefetch_table_top_charts(
            df_p,
            symbol_col="TV_Symbol",
            fallback_symbol_col="name",
            default_per_page=8,
        )

        gh_l, gh_r = st.columns([3.4, 1.35])
        with gh_r:
            peer_click_mode = st.radio(
                "Click Mode:",
                options=["🖱️ 1-Click Open", "☑️ Multi-Select"],
                horizontal=True,
                key="research_peer_click_mode",
                label_visibility="collapsed",
            )
        with gh_l:
            st.caption(
                f"📊 **Group Health:** #1 RS Leader: **{leader_txt}** &nbsp;|&nbsp; "
                f"Median RS: **{med_rs}** &nbsp;|&nbsp; "
                f"Peers > 50 SMA: **{above_50}/{len(df_p)} ({pct_above_50}%)** &nbsp;|&nbsp; "
                f"{'🖱️ Click any row to open it above.' if peer_click_mode.startswith('🖱️') else '☑️ Check rows to bulk-add to Watchlist or copy to TV.'}"
            )

        vol_display_label = f"{vol_period_days}D Close×AvgVol (₹ Cr)"
        peer_cols = [
            "TV_Symbol", "name", "RS Rating", "Fundamental",
            "Close", "Change %", "ADR %", "EPS Q YoY %", "Sales Q YoY %",
            "Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M",
            vol_display_label, "Rel Vol", "Market Cap (₹ Cr)", "IPO Date",
            "Sector", "Industry", "Basic Industry", "TV_Link", "Screener_Link",
        ]
        peer_cols = [c for c in peer_cols if c in df_p.columns]

        is_one_click = peer_click_mode.startswith("🖱️")
        sel_mode = "single-row" if is_one_click else "multi-row"

        peer_event = st.dataframe(
            df_p[peer_cols],
            use_container_width=True,
            hide_index=True,
            height=430,
            on_select="rerun",
            selection_mode=sel_mode,
            column_config=get_left_aligned_column_config(peer_cols),
            key=f"research_peer_tbl_{official_sym}_{peer_level}_{sel_mode}",
        )

        sel_peers = parse_table_selection_multi(peer_event, df_p, "TV_Symbol")

        if is_one_click and len(sel_peers) == 1:
            clicked_sym = resolve_official_nse_symbol(sel_peers[0])
            if normalize_ticker_key(clicked_sym) != normalize_ticker_key(official_sym):
                st.session_state._pending_research_sym = clicked_sym
                st.session_state._research_scroll_top = True
                _rerun_app()

        if not is_one_click:
            pa1, pa2, pa3 = st.columns([1.6, 1.4, 2.2])
            with pa1:
                peer_wl_target = st.selectbox("Target Watchlist:", options=wl_names, key="peer_wl_target_sel", label_visibility="collapsed")
            with pa2:
                if st.button(f"➕ Add Selected ({len(sel_peers)})", type="primary", disabled=(len(sel_peers) == 0), use_container_width=True, key="peer_add_wl_btn"):
                    added = 0
                    for ps in sel_peers:
                        if ps not in st.session_state.watchlists[peer_wl_target]:
                            st.session_state.watchlists[peer_wl_target].append(ps)
                            added += 1
                    save_watchlists(st.session_state.watchlists)
                    st.success(f"Added {added} peer(s) to **{peer_wl_target}**!")
            with pa3:
                if sel_peers:
                    st.code(", ".join(sel_peers), language="text")
                else:
                    st.caption("☑️ Check one or more peer rows above to add to Watchlist or copy to TradingView.")


def render_search_tab():
    # Scroll smoothly back to top after 1-click peer navigation
    if st.session_state.pop("_research_scroll_top", False):
        components.html(
            """
            <script>
              try {
                const mainSec = window.parent.document.querySelector('section.main')
                             || window.parent.document.querySelector('[data-testid="stAppViewContainer"]');
                if (mainSec) mainSec.scrollTo({ top: 0, behavior: 'smooth' });
                window.parent.scrollTo({ top: 0, behavior: 'smooth' });
              } catch (e) {}
            </script>
            """,
            height=0,
        )

    st.subheader("🔍 Stock Research, Fundamentals & Peer Group Studio")

    # 1. Build Searchable NSE Stock Directory
    directory = get_nse_stock_directory()
    rs_map = st.session_state.get("rs_rating_map") or get_nse_rs_rating_map()
    st.session_state.rs_rating_map = rs_map

    all_syms = sorted(set(directory.keys()) | set(rs_map.keys()))
    options = [f"{s} — {directory.get(s, s)}" for s in all_syms]
    sym_to_opt = {s: f"{s} — {directory.get(s, s)}" for s in all_syms}

    # Handle pending 1-click selection (from Peer table/chart or other tabs)
    pending_sym = st.session_state.pop("_pending_research_sym", None)
    if pending_sym:
        p_clean = resolve_official_nse_symbol(pending_sym)
        if p_clean in sym_to_opt:
            st.session_state.research_selected_sym = p_clean
            st.session_state.research_stock_selectbox = sym_to_opt[p_clean]
        elif pending_sym in sym_to_opt:
            st.session_state.research_selected_sym = pending_sym
            st.session_state.research_stock_selectbox = sym_to_opt[pending_sym]

    if "research_selected_sym" not in st.session_state:
        st.session_state.research_selected_sym = "360ONE" if "360ONE" in sym_to_opt else (all_syms[0] if all_syms else "RELIANCE")

    default_sym = st.session_state.research_selected_sym
    default_idx = options.index(sym_to_opt[default_sym]) if default_sym in sym_to_opt else 0

    # Top Search & Action Bar
    col_search, col_wl_sel, col_wl_btn, col_cfg = st.columns([2.6, 1.2, 0.9, 0.9])
    with col_search:
        chosen_opt = st.selectbox(
            "Search NSE Stock (by Ticker or Company Name):",
            options=options,
            index=default_idx,
            key="research_stock_selectbox",
        )
        selected_sym = chosen_opt.split(" — ")[0].strip().upper() if chosen_opt else default_sym
        st.session_state.research_selected_sym = selected_sym

    official_sym = resolve_official_nse_symbol(selected_sym)
    norm_official = normalize_ticker_key(official_sym)
    tv_sym_clean = f"NSE:{norm_official}"
    screener_url = build_screener_url(official_sym)
    tv_url = f"https://www.tradingview.com/chart/?symbol={tv_sym_clean}"

    wl_names = list(st.session_state.watchlists.keys())
    with col_wl_sel:
        add_target_wl = st.selectbox("Add to Watchlist:", options=wl_names, key="research_add_wl_sel")
    with col_wl_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⭐ + Watchlist", use_container_width=True, key="research_add_wl_btn"):
            if tv_sym_clean not in st.session_state.watchlists[add_target_wl]:
                st.session_state.watchlists[add_target_wl].append(tv_sym_clean)
                save_watchlists(st.session_state.watchlists)
                st.toast(f"Added {tv_sym_clean} to {add_target_wl}!", icon="⭐")
            else:
                st.toast(f"{tv_sym_clean} is already in {add_target_wl}.", icon="ℹ️")
    with col_cfg:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⚙️ Chart Settings", type="primary", use_container_width=True, key="research_chart_cfg_btn"):
            _show_chart_settings_dialog()

    # Load chart OHLCV, RS benchmark, earnings, weekly series (if needed) & Screener fundamentals in parallel
    cfg = st.session_state.chart_settings
    bench_ticker = BENCHMARK_TICKER_MAP.get(cfg.get("rs_benchmark", "Nifty 500 (^CRSLDX)"), "^CRSLDX")
    vol_period_days = st.session_state.get("f_vol_period", 60)
    want_earnings = bool(cfg.get("scanner_markers", True))
    date_range_cfg = cfg.get("date_range", "1Y")
    need_weekly = bool(cfg.get("multi_timeframe", False)) or (cfg.get("interval", "1 Day") == "1 Week")

    cls_row = apply_sector_industry_mapping(pd.DataFrame({"name": [official_sym]})).iloc[0]
    target_class = {
        "Macro": cls_row.get("Macro", "Unclassified"),
        "Sector": cls_row.get("Sector", "Unclassified"),
        "Industry": cls_row.get("Industry", "Unclassified"),
        "Basic Industry": cls_row.get("Basic Industry", "Unclassified"),
    }

    ctx = get_script_run_ctx() if get_script_run_ctx is not None else None
    with st.spinner(f"📡 Loading live chart & fundamentals for {official_sym}..."):
        with ThreadPoolExecutor(max_workers=3 if need_weekly else 2) as pool:
            fut_daily = pool.submit(
                _run_with_ctx,
                ctx,
                fetch_stock_chart_data,
                official_sym,
                period=date_range_cfg,
                interval="1d",
                benchmark_ticker=bench_ticker,
                include_earnings=want_earnings,
            )
            fut_fund = pool.submit(
                _run_with_ctx,
                ctx,
                fetch_stock_company_and_fundamentals,
                official_sym,
            )
            fut_weekly = (
                pool.submit(
                    _run_with_ctx,
                    ctx,
                    fetch_stock_chart_data,
                    official_sym,
                    period=date_range_cfg,
                    interval="1wk",
                    benchmark_ticker=bench_ticker,
                    include_earnings=False,
                )
                if need_weekly
                else None
            )

            df_daily, df_bench_d, earnings_dates = fut_daily.result()
            fund_data = fut_fund.result()
            if fut_weekly is not None:
                df_weekly, df_bench_w, _ = fut_weekly.result()
            else:
                df_weekly, df_bench_w = pd.DataFrame(), pd.DataFrame()

    stock_rs = rs_map.get(official_sym) or rs_map.get(norm_official)
    telemetry = _compute_stage2_telemetry(df_daily, stock_rs)

    # Stock Header & Classification Breadcrumb
    st.markdown(
        f"### {fund_data.get('company_name', official_sym)} (`{tv_sym_clean}`) &nbsp; "
        f"[↗️ TradingView]({tv_url}) · [↗️ Screener.in]({screener_url})"
    )
    st.caption(
        f"🏛️ **{target_class.get('Macro', 'Unclassified')}** › "
        f"**{target_class.get('Sector', 'Unclassified')}** › "
        f"**{target_class.get('Industry', 'Unclassified')}** › "
        f"**{target_class.get('Basic Industry', 'Unclassified')}**"
    )

    # Swing Trading Telemetry Bar (6 focused metrics)
    if telemetry:
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Last Close", f"₹{telemetry['close']:,.2f}", f"{telemetry['chg_pct']:+.2f}%")
        m2.metric("RS Rating", f"{stock_rs}" if stock_rs else "N/A")
        m3.metric("20D ADR %", f"{telemetry['adr_20']:.2f}%")
        m4.metric("From 52W High", f"{telemetry['pct_off_52h']:+.1f}%" if pd.notna(telemetry["pct_off_52h"]) else "N/A")
        ext_str = f"{telemetry['dist_50_atr']:+.1f}x ATR" if pd.notna(telemetry["dist_50_atr"]) else ""
        m5.metric("vs 50 SMA", f"{telemetry['dist_50_pct']:+.1f}%" if pd.notna(telemetry["dist_50_pct"]) else "N/A", ext_str)
        s2_score = telemetry["stage2_score"]
        m6.metric("Stage 2 Score", f"{s2_score} / 8", "🟢 PASS" if s2_score >= 7 else ("🟡 WATCH" if s2_score >= 5 else "🔴 WEAK"))

        with st.expander("📋 Minervini 8-Point Stage 2 Checklist", expanded=False):
            chk_cols = st.columns(4)
            for idx_c, (rule, passed) in enumerate(telemetry["stage2_checks"].items()):
                chk_cols[idx_c % 4].markdown(f"{'✅' if passed else '❌'} {rule}")

    # Carry over Pattern Engine markings if detected for this ticker
    pat_store = st.session_state.get("pattern_overlays")
    saved_pat_overlay = None
    if isinstance(pat_store, dict):
        saved_pat_overlay = pat_store.get(official_sym) or pat_store.get(norm_official)

    active_pat_overlay = None
    if isinstance(saved_pat_overlay, dict):
        pb1, pb2 = st.columns([3.5, 1.0])
        with pb1:
            pat_lbl = str(saved_pat_overlay.get("label", "Detected Pattern")).strip()
            st.markdown(
                f"<div style='font-size:12.5px; font-weight:600; color:#fbbf24; "
                f"background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.35); "
                f"border-radius:6px; padding:5px 10px; margin-bottom:4px;'>"
                f"📐 Pattern Engine Match: {_html.escape(pat_lbl)}</div>",
                unsafe_allow_html=True,
            )
        with pb2:
            show_pat_ov = st.checkbox(
                "Show Pattern Lines",
                value=True,
                key=f"research_show_pat_{norm_official}",
            )
        if show_pat_ov:
            active_pat_overlay = saved_pat_overlay

    # ==========================================
    # 1. INTERACTIVE TRADINGVIEW LIGHTWEIGHT CHARTS v5
    # ==========================================
    uid_base = norm_official.lower()
    if cfg.get("multi_timeframe", False):
        ch_l, ch_r = st.columns(2)
        with ch_l:
            _render_lightweight_chart(
                official_sym, df_daily, df_bench_d, earnings_dates, cfg,
                rs_rating=stock_rs, interval_override="1 Day", height=560,
                chart_uid=f"{uid_base}_d", pattern_overlay=active_pat_overlay,
            )
        with ch_r:
            _render_lightweight_chart(
                official_sym, df_weekly, df_bench_w, earnings_dates, cfg,
                rs_rating=stock_rs, interval_override="1 Week", height=560,
                chart_uid=f"{uid_base}_w", pattern_overlay=active_pat_overlay,
            )
    else:
        if cfg.get("interval", "1 Day") == "1 Week":
            df_plot, df_b_plot = df_weekly, df_bench_w
        else:
            df_plot, df_b_plot = df_daily, df_bench_d

        _render_lightweight_chart(
            official_sym, df_plot, df_b_plot, earnings_dates, cfg,
            rs_rating=stock_rs, height=600, chart_uid=f"{uid_base}_m",
            pattern_overlay=active_pat_overlay,
        )

    st.caption("🖱️ **Chart Controls:** Drag to pan across multi-year history · Scroll wheel to zoom · Drag pane borders to resize · Click **3M / 6M / 1Y / 2Y / All / Reset** to snap timeframe.")
    st.markdown("---")

    # ==========================================
    # 2. FUNDAMENTALS + COMPANY INFO + AI SUMMARY
    # ==========================================
    col_fund, col_info = st.columns([1.4, 1.05])

    with col_fund:
        st.markdown("#### 📊 Institutional Fundamentals (Quarterly & Annual)")
        opm_note = fund_data.get("opm_basis", "OPM %")
        header_meta = (
            f"<b>Sector:</b> {target_class.get('Sector', 'Unclassified')} &nbsp;|&nbsp; "
            f"<b>Industry:</b> {target_class.get('Industry', 'Unclassified')} &nbsp;|&nbsp; "
            f"<b>FF:</b> {fund_data.get('free_float_str', 'N/A')} &nbsp;|&nbsp; "
            f"<b>OPM:</b> {opm_note}"
        )
        ftab_q, ftab_a, ftab_cagr, ftab_sh = st.tabs([
            "📅 Quarterly",
            "📆 Annual",
            "📈 CAGR & ROE",
            "🏦 Shareholding (CAN SLIM 'I')",
        ])

        with ftab_q:
            st.markdown(render_fundamentals_html_table(fund_data.get("quarterly_df"), header_meta), unsafe_allow_html=True)
        with ftab_a:
            st.markdown(render_fundamentals_html_table(fund_data.get("annual_df"), header_meta), unsafe_allow_html=True)
        with ftab_cagr:
            gm_df = fund_data.get("growth_matrix_df")
            if gm_df is not None and not gm_df.empty:
                st.dataframe(gm_df, use_container_width=True, hide_index=True)
            else:
                st.info("Compounded growth matrix unavailable on Screener.in for this ticker.")
        with ftab_sh:
            sh_df = fund_data.get("shareholding_df")
            if sh_df is not None and not sh_df.empty:
                st.dataframe(sh_df, use_container_width=True, hide_index=True)
            else:
                st.info("Shareholding trend table unavailable on Screener.in for this ticker.")

        ratios = fund_data.get("ratios", {})
        if ratios:
            st.write("")
            key_order = [k for k in ["Market Cap", "Stock P/E", "ROCE", "ROE", "Book Value", "Dividend Yield"] if k in ratios]
            if key_order:
                r_cols = st.columns(len(key_order))
                for r_c, k_name in zip(r_cols, key_order):
                    r_c.metric(k_name, ratios[k_name])

    with col_info:
        st.markdown("#### 🏢 Company Intelligence & AI Research")
        tab_comp, tab_pros, tab_docs, tab_ai = st.tabs([
            "🏢 Profile",
            "⚖️ Pros & Cons",
            "📄 Concalls & Filings",
            "🧠 AI Summary",
        ])

        with tab_comp:
            about_txt = fund_data.get("about", "")
            key_pts = fund_data.get("key_points", [])
            with st.container(height=315):
                if about_txt:
                    st.markdown(
                        f"<div style='background:#161b26; border:1px solid #2b2f3e; border-radius:8px; "
                        f"padding:12px; font-size:13.5px; line-height:1.6; color:#e2e8f0;'>{about_txt}</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Company business overview unavailable.")

                if key_pts:
                    st.markdown("**Key Business Highlights:**")
                    for pt in key_pts:
                        st.markdown(f"- {pt}")

                if fund_data.get("website"):
                    st.caption(f"🌐 Website: [{fund_data['website']}]({fund_data['website']})")

        with tab_pros:
            pros = fund_data.get("pros", [])
            cons = fund_data.get("cons", [])
            with st.container(height=315):
                p_col, c_col = st.columns(2)
                with p_col:
                    st.markdown("##### 🟢 Strengths")
                    if pros:
                        for pr in pros:
                            st.markdown(f"- {pr}")
                    else:
                        st.caption("No automated strengths listed.")
                with c_col:
                    st.markdown("##### 🔴 Watchouts")
                    if cons:
                        for co in cons:
                            st.markdown(f"- {co}")
                    else:
                        st.caption("No automated watchouts listed.")

        with tab_docs:
            docs = fund_data.get("documents", {})
            concalls = docs.get("concalls", [])
            annual_reports = docs.get("annual_reports", [])
            with st.container(height=315):
                if concalls:
                    st.markdown("**🎙️ Recent Earnings Concalls & Presentations**")
                    for period_txt, links in concalls:
                        link_md = " · ".join(f"[{lbl}]({url})" for lbl, url in links)
                        st.markdown(f"- **{period_txt}:** {link_md}")
                if annual_reports:
                    st.markdown("**📘 Annual Reports**")
                    for lbl, url in annual_reports:
                        st.markdown(f"- [{lbl}]({url})")
                if not concalls and not annual_reports:
                    st.info(f"No direct filings parsed. Open full filings on [Screener.in]({screener_url}#documents).")

        with tab_ai:
            clean_key = norm_official
            saved_fund = (
                st.session_state.fundamental_reports.get(official_sym)
                or st.session_state.fundamental_reports.get(clean_key)
            )
            saved_cat = (
                st.session_state.get("catalyst_reports", {}).get(official_sym)
                or st.session_state.get("catalyst_reports", {}).get(clean_key)
            )

            ai_b1, ai_b2, ai_b3 = st.columns([1.2, 1.1, 1.1])
            with ai_b1:
                run_ai_btn = st.button(
                    "⚡ Refresh AI Report" if saved_fund else "⚡ Run AI Analysis",
                    type="primary",
                    use_container_width=True,
                    key="research_run_ai_btn",
                )
            with ai_b2:
                if st.button("📖 Full Report Modal", disabled=(saved_fund is None), use_container_width=True, key="research_open_fund_modal"):
                    show_fundamental_modal(tv_sym_clean)
            with ai_b3:
                if st.button("💎 Catalyst Modal", disabled=(saved_cat is None), use_container_width=True, key="research_open_cat_modal"):
                    show_catalyst_modal(tv_sym_clean)

            if run_ai_btn:
                with st.status(f"🧠 Running Minervini AI Fundamental Analysis for {official_sym}...", expanded=True) as ai_box:
                    run_gemini_fundamental_analysis(official_sym, st.session_state.fundamental_reports, status_log=ai_box)
                    ai_box.update(label="✅ AI Fundamental Report Ready!", state="complete")
                time.sleep(0.8)
                st.rerun()

            if saved_fund:
                st.success(f"**AI Verdict:** {saved_fund.get('verdict', 'Analyzed')} &nbsp;·&nbsp; **Date:** {saved_fund.get('date', '')}")
                report_body = (
                    saved_fund.get("report_md")
                    or saved_fund.get("report")
                    or saved_fund.get("summary")
                    or saved_fund.get("analysis")
                    or ""
                )
                if report_body:
                    with st.container(height=230):
                        st.markdown(report_body)
            else:
                st.info("No saved AI Fundamental report yet. Click **⚡ Run AI Analysis** above to analyze Screener PDFs & earnings quality.")

            if saved_cat and saved_cat.get("report_md"):
                with st.expander(f"💎 Saved Catalyst Report ({saved_cat.get('date', '')})", expanded=False):
                    st.markdown(saved_cat["report_md"])

    st.markdown("---")

    # ==========================================
    # 3. PEER GROUP (ISOLATED @st.fragment — TABLE VIEW / CHART VIEW)
    # ==========================================
    _render_peer_group_fragment(official_sym, vol_period_days, wl_names)
