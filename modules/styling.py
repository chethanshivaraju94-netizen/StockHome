import numpy as np
import pandas as pd
import streamlit as st


def get_left_aligned_column_config(col_list):
    cfg = {}
    for col in col_list:
        if col == "TV_Link":
            cfg[col] = st.column_config.LinkColumn(
                "TradingView", display_text="↗️ Chart", alignment="left", width=85
            )
        elif col == "Screener_Link":
            cfg[col] = st.column_config.LinkColumn(
                "Screener.in", display_text="↗️ Screener", alignment="left", width=95
            )
        elif col in ["S.No.", "S.No._num"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=75)
        elif col == "Rank":
            cfg[col] = st.column_config.NumberColumn(
                "Rank", alignment="left", format="#%d", width=70
            )
        elif col in ["Stocks", "Passing"]:
            cfg[col] = st.column_config.NumberColumn(
                col, alignment="left", format="%d", width=75
            )
        elif col == "Median RS":
            cfg[col] = st.column_config.NumberColumn(
                "Median RS", alignment="left", format="%.0f", width=95
            )
        elif col == "6M→1M Jump":
            cfg[col] = st.column_config.NumberColumn(
                "6M→1M Jump", alignment="left", format="%+d", width=110
            )
        elif col in ["1W %", "1M %", "3M %", "6M %"]:
            cfg[col] = st.column_config.NumberColumn(
                col, alignment="left", format="%+.1f%%", width=85
            )
        elif str(col).startswith("% of stocks with RS ≥") or col == "High RS %":
            cfg[col] = st.column_config.NumberColumn(
                col, alignment="left", format="%.1f%%", width=180
            )
        elif col in [
            "Near 52WH %", "> 21E %", "> 20S %",
            "> 50S %", "> 200S %", "Contribution %", "Passing %",
        ]:
            cfg[col] = st.column_config.NumberColumn(
                col, alignment="left", format="%.1f%%", width=105
            )
        elif col == "% Off 52WH":
            cfg[col] = st.column_config.NumberColumn(
                "% Off 52WH", alignment="left", format="%.1f%%", width=100
            )
        elif col == "Group MCap (₹ Cr)":
            cfg[col] = st.column_config.NumberColumn(
                "Group MCap (₹ Cr)", alignment="left", format="%.0f", width=140
            )
        elif col == "Top Leader":
            cfg[col] = st.column_config.Column("Top Leader", alignment="left", width=165)
        elif col in ["TV_Symbol", "Ticker"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=135)
        elif col == "name":
            cfg[col] = st.column_config.Column(col, alignment="left", width=140)
        elif col == "RS Rating":
            cfg[col] = st.column_config.NumberColumn(
                "RS Rating", alignment="left", format="%d", width=95
            )
        elif col in ["Date", "Date Bought", "Date Sold", "Status"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=130)
        elif col in ["Fundamental", "Catalyst"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=155)
        elif col == "Detected_Pattern":
            cfg[col] = st.column_config.Column(col, alignment="left", width=210)
        elif "Rank Velocity" in col:
            cfg[col] = st.column_config.NumberColumn(
                col, alignment="left", format="%+d", width=125
            )
        elif col == "Macro":
            cfg[col] = st.column_config.Column(col, alignment="left", width=175)
        elif col == "Sector":
            cfg[col] = st.column_config.Column(col, alignment="left", width=215)
        elif col == "Industry":
            cfg[col] = st.column_config.Column(col, alignment="left", width=230)
        elif col == "Basic Industry":
            cfg[col] = st.column_config.Column(col, alignment="left", width=250)
        elif col in ["Close", "Change %", "ADR %", "Rel Vol"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=85)
        elif col in ["EPS Q YoY %", "Sales Q YoY %", "IPO Date"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=110)
        elif "Perf %" in col or "EMA" in col or "SMA" in col:
            cfg[col] = st.column_config.Column(col, alignment="left", width=85)
        elif col in [
            "Market Cap (₹ Cr)", "Buy Price (₹)", "Initial SL (₹)",
            "Current / Sold Price (₹)", "Capital Invested (₹)", "Current Value (₹)",
            "Booked Value (₹)", "Unrealised Value (₹)", "Gain / Loss (₹)",
            "Realised Gains (₹)", "Total Return (₹)",
        ]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=140)
        elif col in ["Abs Return %", "Allocation %", "Realized R", "Win Rate %", "Day"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=110)
        elif col in ["Stocks Passed", "Trades", "Wins", "ISO Week"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=115)
        elif col == "% Share":
            cfg[col] = st.column_config.Column(col, alignment="left", width=90)
        elif col in ["% of Sector Total", "% of Industry Total", "% of Basic Industry Total"]:
            cfg[col] = st.column_config.Column(col, alignment="left", width=155)
        else:
            cfg[col] = st.column_config.Column(col, alignment="left", width=110)
    return cfg


def color_scale_3pt(val, v_min, v_mid, v_max, c_min=(248, 105, 107), c_mid=(255, 255, 255), c_max=(99, 190, 123)):
    if pd.isna(val) or val == "" or str(val).strip() == "":
        return ""
    try:
        v = float(val)
    except Exception:
        return ""

    if v <= v_min:
        r, g, b = c_min
    elif v >= v_max:
        r, g, b = c_max
    elif v < v_mid:
        ratio = (v - v_min) / max((v_mid - v_min), 1e-6)
        r = int(c_min[0] + (c_mid[0] - c_min[0]) * ratio)
        g = int(c_min[1] + (c_mid[1] - c_min[1]) * ratio)
        b = int(c_min[2] + (c_mid[2] - c_min[2]) * ratio)
    else:
        ratio = (v - v_mid) / max((v_max - v_mid), 1e-6)
        r = int(c_mid[0] + (c_max[0] - c_mid[0]) * ratio)
        g = int(c_mid[1] + (c_max[1] - c_mid[1]) * ratio)
        b = int(c_mid[2] + (c_max[2] - c_mid[2]) * ratio)
    return f"background-color: #{r:02X}{g:02X}{b:02X}; color: #000000;"


def color_scale_2pt(val, v_min, v_max, c_min=(255, 255, 255), c_max=(99, 190, 123)):
    if pd.isna(val) or val == "" or str(val).strip() == "":
        return ""
    try:
        v = float(val)
    except Exception:
        return ""

    if v <= v_min:
        r, g, b = c_min
    elif v >= v_max:
        r, g, b = c_max
    else:
        ratio = (v - v_min) / max((v_max - v_min), 1e-6)
        r = int(c_min[0] + (c_max[0] - c_min[0]) * ratio)
        g = int(c_min[1] + (c_max[1] - c_min[1]) * ratio)
        b = int(c_min[2] + (c_max[2] - c_min[2]) * ratio)
    return f"background-color: #{r:02X}{g:02X}{b:02X}; color: #000000;"


def color_binary_badge(val):
    v_str = str(val).strip().lower()
    if v_str in ["yes", "up"]:
        return "background-color: #63BE7B; color: #000000; font-weight: bold;"
    elif v_str in ["no", "down"]:
        return "background-color: #F8696B; color: #000000; font-weight: bold;"
    return ""


def safe_map(styler, func, subset=None):
    if hasattr(styler, "map"):
        return styler.map(func, subset=subset)
    else:
        return styler.applymap(func, subset=subset)


def style_market_monitor(df):
    styler = df.style
    format_dict = {}
    int_cols = ["Up 4% Today", "Down 4% Today", "Advances", "Declines", "52W Highs", "52W Lows"]
    float_cols = [
        "5 Day Ratio", "10 Day Ratio", "A/D Ratio", "Volume Breadth",
        "> 200 SMA (%)", "> 50 SMA (%)", "> 20 EMA (%)", "> 10 EMA (%)",
        "Nifty 500 Close", "Nifty 500 Chg %",
    ]
    for col in int_cols:
        if col in df.columns:
            format_dict[col] = "{:.0f}"
    for col in float_cols:
        if col in df.columns:
            format_dict[col] = "{:.2f}"
    styler = styler.format(format_dict, na_rep="N/A")

    for c in ["Up 4% Today", "Advances", "52W Highs"]:
        if c in df.columns:
            max_v = 750 if c == "Advances" else 200
            styler = safe_map(styler, lambda v, mv=max_v: color_scale_2pt(v, 0, mv, (255, 255, 255), (99, 190, 123)), subset=[c])
    for c in ["Down 4% Today", "Declines", "52W Lows"]:
        if c in df.columns:
            max_v = 750 if c == "Declines" else 200
            styler = safe_map(styler, lambda v, mv=max_v: color_scale_2pt(v, 0, mv, (255, 255, 255), (248, 105, 107)), subset=[c])
    for c in ["5 Day Ratio", "10 Day Ratio", "A/D Ratio", "Volume Breadth"]:
        if c in df.columns:
            styler = safe_map(styler, lambda v: color_scale_3pt(v, 0.5, 1.0, 2.0), subset=[c])
    for c in ["> 200 SMA (%)", "> 50 SMA (%)", "> 20 EMA (%)", "> 10 EMA (%)"]:
        if c in df.columns:
            styler = safe_map(styler, lambda v: color_scale_3pt(v, 0.0, 50.0, 100.0), subset=[c])
    if "Nifty 500 Chg %" in df.columns:
        styler = safe_map(styler, lambda v: color_scale_3pt(v, -2.0, 0.0, 2.0), subset=["Nifty 500 Chg %"])
    try:
        styler = styler.hide(axis="index")
    except Exception:
        pass
    return styler


def style_sector_heatmap(df):
    styler = df.style
    format_dict = {}
    int_cols = ["65D RS Rank"]
    vel_cols = ["5D Rank Velocity", "10D Rank Velocity", "21D Rank Velocity", "65D Rank Velocity"]
    float_cols = ["Close", "% Chg", "5D RS %", "21D RS %", "65D RS %", "% Off RS High"]
    for col in int_cols:
        if col in df.columns:
            format_dict[col] = "{:.0f}"
    for col in vel_cols:
        if col in df.columns:
            format_dict[col] = "{:+.0f}"
    for col in float_cols:
        if col in df.columns:
            format_dict[col] = "{:.2f}"
    styler = styler.format(format_dict, na_rep="N/A")

    for c in vel_cols:
        if c in df.columns:
            styler = safe_map(styler, lambda v: color_scale_3pt(v, -10, 0, 10), subset=[c])
    for c in ["5D RS %", "21D RS %", "65D RS %"]:
        if c in df.columns:
            styler = safe_map(styler, lambda v: color_scale_3pt(v, -10, 0, 10), subset=[c])
    if "% Off RS High" in df.columns:
        styler = safe_map(styler, lambda v: color_scale_3pt(v, -15.0, -5.0, 0.0), subset=["% Off RS High"])
    for c in ["RS Trend (>50 SMA)", "> 10 EMA", "> 20 EMA", "> 50 SMA", "> 200 SMA"]:
        if c in df.columns:
            styler = safe_map(styler, color_binary_badge, subset=[c])
    try:
        styler = styler.hide(axis="index")
    except Exception:
        pass
    return styler


def style_rotation_tracker(df):
    styler = df.style
    sec_cols = [c for c in df.columns if c != "Date"]
    format_dict = {c: "{:.0f}" for c in sec_cols}
    styler = styler.format(format_dict, na_rep="N/A")

    num_sec = max(len(sec_cols), 1)
    mid_rank = max((num_sec // 2) + 1, 1)
    for c in sec_cols:
        styler = safe_map(
            styler,
            lambda v, ms=num_sec, mr=mid_rank: color_scale_3pt(
                v, 1, mr, ms, c_min=(99, 190, 123), c_mid=(255, 255, 255), c_max=(248, 105, 107)
            ),
            subset=[c],
        )
    try:
        styler = styler.hide(axis="index")
    except Exception:
        pass
    return styler


def is_circuit_stock_badge(row, bands_map):
    sym = str(row.get("name", "")).replace("🚨", "").strip().upper()
    band_val = bands_map.get(sym, "")
    if band_val in ["2", "5", "10"]:
        return True

    high = pd.to_numeric(row.get("high"), errors="coerce")
    low = pd.to_numeric(row.get("low"), errors="coerce")
    open_p = pd.to_numeric(row.get("open"), errors="coerce")
    close_p = pd.to_numeric(row.get("close"), errors="coerce")
    change_p = abs(pd.to_numeric(row.get("change"), errors="coerce"))

    if pd.notna(high) and pd.notna(low) and high == low and high > 0 and pd.notna(change_p) and change_p > 1.5:
        return True

    is_locked = (
        pd.notna(close_p) and pd.notna(high) and pd.notna(low)
        and (close_p == high or close_p == low) and (high != open_p)
    )
    if is_locked and ((1.97 <= change_p <= 2.00) or (4.97 <= change_p <= 5.00) or (9.97 <= change_p <= 10.00)):
        return True

    return False


def get_circuit_badge_series(df, bands_map):
    """Vectorized equivalent of is_circuit_stock_badge() across an entire DataFrame (~50-100x faster)."""
    if df is None or df.empty:
        return pd.Series(False, index=df.index if df is not None else None, dtype=bool)

    idx = df.index
    if "name" in df.columns:
        syms = df["name"].astype(str).str.replace("🚨", "", regex=False).str.strip().str.upper()
    else:
        syms = pd.Series("", index=idx)

    band_hit = syms.map(bands_map).isin(["2", "5", "10"]).fillna(False) if bands_map else pd.Series(False, index=idx)

    high = pd.to_numeric(df["high"], errors="coerce") if "high" in df.columns else pd.Series(np.nan, index=idx)
    low = pd.to_numeric(df["low"], errors="coerce") if "low" in df.columns else pd.Series(np.nan, index=idx)
    open_p = pd.to_numeric(df["open"], errors="coerce") if "open" in df.columns else pd.Series(np.nan, index=idx)
    close_p = pd.to_numeric(df["close"], errors="coerce") if "close" in df.columns else pd.Series(np.nan, index=idx)
    change_abs = (
        pd.to_numeric(df["change"], errors="coerce").abs()
        if "change" in df.columns
        else pd.Series(np.nan, index=idx)
    )

    freeze_hit = (high == low) & (high > 0) & (change_abs > 1.5)
    is_locked = (
        close_p.notna() & high.notna() & low.notna()
        & ((close_p == high) | (close_p == low))
        & (high != open_p)
    )
    band_chg_hit = (
        change_abs.between(1.97, 2.00)
        | change_abs.between(4.97, 5.00)
        | change_abs.between(9.97, 10.00)
    )

    return (band_hit | freeze_hit | (is_locked & band_chg_hit)).fillna(False)


def get_circuit_exclude_mask(df, bands_map, circuit_choice):
    """Vectorized Screener circuit-limit exclusion mask (matches 2%/5%/10% band + full-day freeze)."""
    if df is None or df.empty or not circuit_choice:
        return pd.Series(False, index=df.index if df is not None else None, dtype=bool)

    idx = df.index
    selected_band_nums = [str(b).replace("%", "").strip() for b in circuit_choice]

    syms = df["name"].astype(str).str.strip().str.upper() if "name" in df.columns else pd.Series("", index=idx)
    high = pd.to_numeric(df["high"], errors="coerce") if "high" in df.columns else pd.Series(np.nan, index=idx)
    low = pd.to_numeric(df["low"], errors="coerce") if "low" in df.columns else pd.Series(np.nan, index=idx)
    open_p = pd.to_numeric(df["open"], errors="coerce") if "open" in df.columns else pd.Series(np.nan, index=idx)
    close_p = pd.to_numeric(df["close"], errors="coerce") if "close" in df.columns else pd.Series(np.nan, index=idx)
    change_abs = (
        pd.to_numeric(df["change"], errors="coerce").abs()
        if "change" in df.columns
        else pd.Series(np.nan, index=idx)
    )

    is_full_day_freeze = high == low
    band_hit = syms.map(bands_map).isin(selected_band_nums).fillna(False) if bands_map else pd.Series(False, index=idx)
    is_locked = is_full_day_freeze | (((close_p == high) | (close_p == low)) & (high != open_p))

    chg_hit = pd.Series(False, index=idx)
    if "2" in selected_band_nums:
        chg_hit = chg_hit | change_abs.between(1.97, 2.00)
    if "5" in selected_band_nums:
        chg_hit = chg_hit | change_abs.between(4.97, 5.00)
    if "10" in selected_band_nums:
        chg_hit = chg_hit | change_abs.between(9.97, 10.00)

    return (band_hit | (is_locked & chg_hit) | is_full_day_freeze).fillna(False)


def render_fundamentals_html_table(df, header_meta_text=""):
    """Renders a clean, color-coded institutional fundamentals table matching Quarterly/Annual layout."""
    if df is None or df.empty:
        return "<div style='padding:12px; color:#94a3b8;'>No fundamental period data available.</div>"

    def _fmt_cell(col_name, val):
        if pd.isna(val) or val is None or str(val).strip() == "":
            return "<span style='color:#64748b;'>•</span>"
        if col_name == "Period":
            return f"<span style='font-weight:600; color:#e2e8f0;'>{val}</span>"
        try:
            v = float(val)
        except Exception:
            return str(val)

        if col_name in ("OPM %", "NPM %"):
            txt = f"{v:.2f}%"
            color = "#22c55e" if v >= 10 else ("#e879f9" if v < 5 else "#e2e8f0")
        else:
            txt = f"{v:+.0f}%" if abs(v) >= 1 else f"{v:+.1f}%"
            if v > 0.5:
                color = "#22c55e"
            elif v < -0.5:
                color = "#ec4899"
            else:
                color = "#f59e0b"
        return f"<span style='color:{color}; font-weight:600;'>{txt}</span>"

    cols = list(df.columns)
    header_bar = (
        f"<div style='background:#161b26; border:1px solid #2b2f3e; border-bottom:none; "
        f"padding:8px 14px; font-size:13px; color:#cbd5e1; border-radius:8px 8px 0 0;'>"
        f"{header_meta_text}</div>"
        if header_meta_text
        else ""
    )

    ths = "".join(
        f"<th style='padding:8px 12px; text-align:center; font-weight:600; color:#cbd5e1; "
        f"background:#1e222d; border-bottom:1px solid #2b2f3e; white-space:nowrap;'>{c}</th>"
        for c in cols
    )

    body_rows = []
    for _, row in df.iterrows():
        tds = "".join(
            f"<td style='padding:8px 12px; text-align:center; border-bottom:1px solid #262b38; "
            f"white-space:nowrap;'>{_fmt_cell(c, row[c])}</td>"
            for c in cols
        )
        body_rows.append(f"<tr>{tds}</tr>")

    radius = "0 0 8px 8px" if header_meta_text else "8px"
    return (
        f"{header_bar}"
        f"<div style='overflow-x:auto; border:1px solid #2b2f3e; border-radius:{radius}; background:#0f141e;'>"
        f"<table style='width:100%; border-collapse:collapse; font-size:13px; "
        f"font-family:-apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif;'>"
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )
