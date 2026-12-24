import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from modules.config import parse_table_selection_multi
from modules.data import (
    BENCHMARK_TICKER_MAP,
    get_nse_stock_directory,
    get_nse_rs_rating_map,
    get_nse_circuit_bands,
    resolve_official_nse_symbol,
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
    is_circuit_stock_badge,
    render_fundamentals_html_table,
)
from modules.ai_analyst import (
    show_fundamental_modal,
    run_gemini_fundamental_analysis,
    show_catalyst_modal,
)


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

    # 20D ADR% and 14D ATR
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


def _build_stock_chart_figure(
    symbol,
    df_full,
    df_bench,
    earnings_dates,
    cfg,
    rs_rating=None,
    interval_override=None,
    height=540,
):
    """Builds a gap-free Plotly technical chart with MAs, RS Line + New High dots, AVWAP, Pocket Pivots & Volume."""
    if df_full is None or df_full.empty:
        return None

    interval_lbl = interval_override or cfg.get("interval", "1 Day")
    is_weekly = interval_lbl == "1 Week"
    df = df_full.copy()

    # Compute indicators on full lead-in history BEFORE slicing to Date Range
    for i in range(1, 5):
        if cfg.get(f"ma{i}_en", False):
            m_len = max(2, int(cfg.get(f"ma{i}_len", 50)))
            m_type = cfg.get(f"ma{i}_type", "SMA")
            col = f"_ma_{i}"
            if m_type == "EMA":
                df[col] = df["Close"].ewm(span=m_len, adjust=False).mean()
            else:
                df[col] = df["Close"].rolling(m_len, min_periods=min(5, m_len)).mean()

    vol_ma_len = max(5, int(cfg.get("vol_ma_len", 30)))
    df["_vol_ma"] = df["Volume"].rolling(vol_ma_len, min_periods=5).mean()

    # Pocket Pivot scanner markers: Up-close, Close in upper 50%, Volume > max down-day vol in prior 10 bars
    prev_c = df["Close"].shift(1)
    is_down = df["Close"] < prev_c
    down_vol = df["Volume"].where(is_down, 0.0)
    max_down_vol_10 = down_vol.shift(1).rolling(10, min_periods=3).max()
    bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
    close_pos = (df["Close"] - df["Low"]) / bar_range
    df["_is_pp"] = (df["Close"] > prev_c) & (df["Volume"] > max_down_vol_10) & (close_pos >= 0.50)

    # Relative Strength line vs Benchmark + 52W RS New High dots
    show_rs = (
        cfg.get("rs_benchmark", "None") != "None"
        and df_bench is not None
        and not df_bench.empty
    )
    if show_rs:
        bench_c = df_bench["Close"].reindex(df.index).ffill()
        df["_rs_line"] = (df["Close"] / bench_c) * 100.0
        rs_lb = 52 if is_weekly else 252
        df["_rs_new_hi"] = df["_rs_line"] >= df["_rs_line"].rolling(rs_lb, min_periods=20).max()

    # Slice to requested Date Range
    range_days_map = {"3M": 92, "6M": 183, "1Y": 366, "2Y": 731, "3Y": 1096, "5Y": 1826}
    days_back = range_days_map.get(cfg.get("date_range", "1Y"), 366)
    cutoff_dt = df.index.max() - pd.Timedelta(days=days_back)
    df_view = df[df.index >= cutoff_dt].copy()
    if df_view.empty:
        df_view = df.tail(120).copy()

    df_view = df_view.reset_index()
    date_col = df_view.columns[0]
    df_view["_dt"] = pd.to_datetime(df_view[date_col])
    df_view["_date_str"] = df_view["_dt"].dt.strftime("%d %b %Y")
    x_idx = np.arange(len(df_view))

    # Anchored VWAP from Swing High inside displayed window
    if cfg.get("show_avwap", False) and not df_view.empty:
        hi_pos = int(df_view["High"].idxmax())
        tp = (df_view["High"] + df_view["Low"] + df_view["Close"]) / 3.0
        vol_slice = df_view["Volume"].iloc[hi_pos:].fillna(0.0)
        tp_vol = (tp.iloc[hi_pos:] * vol_slice).cumsum()
        cum_vol = vol_slice.cumsum().replace(0, np.nan)
        avwap = pd.Series(np.nan, index=df_view.index)
        avwap.iloc[hi_pos:] = tp_vol / cum_vol
        df_view["_avwap"] = avwap

    # Theme palette
    is_light = cfg.get("theme", "Light") == "Light"
    bg_color = "#FFFFFF" if is_light else "#0E1117"
    fg_color = "#1E293B" if is_light else "#E2E8F0"
    grid_color = "#F1F5F9" if is_light else "#1E222D"
    border_color = "#CBD5E1" if is_light else "#2B2F3E"

    rows = 3 if show_rs else 2
    row_heights = [0.62, 0.18, 0.20] if show_rs else [0.76, 0.24]
    vol_row = 3 if show_rs else 2

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=row_heights,
    )

    chart_type = cfg.get("chart_type", "Candles")
    up_col = cfg.get("body_up_color", "#089981")
    dn_col = cfg.get("body_down_color", "#F23645")

    hover_text = [
        f"<b>{d}</b><br>O: {o:,.2f} | H: {h:,.2f}<br>L: {l:,.2f} | C: {c:,.2f}<br>Vol: {v:,.0f}"
        for d, o, h, l, c, v in zip(
            df_view["_date_str"], df_view["Open"], df_view["High"],
            df_view["Low"], df_view["Close"], df_view["Volume"],
        )
    ]

    if chart_type == "Candles":
        fig.add_trace(
            go.Candlestick(
                x=x_idx,
                open=df_view["Open"],
                high=df_view["High"],
                low=df_view["Low"],
                close=df_view["Close"],
                name=symbol,
                increasing=dict(line=dict(color=cfg.get("wick_up_color", up_col), width=1), fillcolor=up_col),
                decreasing=dict(line=dict(color=cfg.get("wick_down_color", dn_col), width=1), fillcolor=dn_col),
                text=hover_text,
                hoverinfo="text",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    elif chart_type == "OHLC Bars":
        fig.add_trace(
            go.Ohlc(
                x=x_idx,
                open=df_view["Open"],
                high=df_view["High"],
                low=df_view["Low"],
                close=df_view["Close"],
                name=symbol,
                increasing=dict(line=dict(color=up_col, width=1.4)),
                decreasing=dict(line=dict(color=dn_col, width=1.4)),
                text=hover_text,
                hoverinfo="text",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    elif chart_type == "HLC Bars":
        # Authentic HLC Bars (High-Low stem + right-side Close tick, crisp black/white or colored)
        bar_col = "#111827" if is_light else "#E2E8F0"
        xs, ys = [], []
        for xi, hi, lo, cl in zip(x_idx, df_view["High"], df_view["Low"], df_view["Close"]):
            xs.extend([xi, xi, None, xi, xi + 0.36, None])
            ys.extend([lo, hi, None, cl, cl, None])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=bar_col, width=1.5),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        # Invisible hover anchor at Close
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=df_view["Close"],
                mode="markers",
                marker=dict(size=6, opacity=0),
                text=hover_text,
                hoverinfo="text",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=df_view["Close"],
                mode="lines",
                line=dict(color="#2563EB", width=2),
                text=hover_text,
                hoverinfo="text",
                name=symbol,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # Moving Averages (4 configurable slots)
    for i in range(1, 5):
        col = f"_ma_{i}"
        if cfg.get(f"ma{i}_en", False) and col in df_view.columns:
            m_lbl = f"{cfg.get(f'ma{i}_type', 'SMA')} {cfg.get(f'ma{i}_len', 50)}"
            fig.add_trace(
                go.Scatter(
                    x=x_idx,
                    y=df_view[col],
                    mode="lines",
                    name=m_lbl,
                    line=dict(color=cfg.get(f"ma{i}_color", "#2563EB"), width=1.3),
                    hovertemplate=f"{m_lbl}: %{{y:,.2f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # Anchored VWAP from Swing High
    if cfg.get("show_avwap", False) and "_avwap" in df_view.columns:
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=df_view["_avwap"],
                mode="lines",
                name="AVWAP (Swing Hi)",
                line=dict(color="#9333EA", width=1.5, dash="dot"),
                hovertemplate="AVWAP: %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Earnings Markers ('E' badges near bottom of price pane)
    if cfg.get("scanner_markers", True) and earnings_dates:
        min_price = float(df_view["Low"].min()) * 0.96
        e_x, e_txt = [], []
        view_dts = df_view["_dt"].dt.normalize().tolist()
        for ed in earnings_dates:
            if df_view["_dt"].min() <= ed <= df_view["_dt"].max():
                diffs = [abs((d - ed).days) for d in view_dts]
                best_i = int(np.argmin(diffs))
                if diffs[best_i] <= (7 if is_weekly else 3) and best_i not in e_x:
                    e_x.append(best_i)
                    e_txt.append(f"Earnings ({ed.strftime('%d %b %Y')})")
        if e_x:
            fig.add_trace(
                go.Scatter(
                    x=e_x,
                    y=[min_price] * len(e_x),
                    mode="markers+text",
                    marker=dict(symbol="square", size=16, color="#EFF6FF", line=dict(color="#4F46E5", width=1.5)),
                    text=["E"] * len(e_x),
                    textfont=dict(size=9, color="#4F46E5", family="Arial Black"),
                    hovertext=e_txt,
                    hoverinfo="text",
                    name="Earnings",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

    # Row 2: Relative Strength Line + 52W RS New High dots
    if show_rs and "_rs_line" in df_view.columns:
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=df_view["_rs_line"],
                mode="lines",
                name=f"RS vs {cfg.get('rs_benchmark', '').split(' (')[0]}",
                line=dict(color="#2563EB", width=1.6),
                hovertemplate="RS Line: %{y:.2f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        if cfg.get("scanner_markers", True) and "_rs_new_hi" in df_view.columns:
            nh_mask = df_view["_rs_new_hi"].fillna(False)
            if nh_mask.any():
                fig.add_trace(
                    go.Scatter(
                        x=x_idx[nh_mask],
                        y=df_view.loc[nh_mask, "_rs_line"],
                        mode="markers",
                        name="RS New High",
                        marker=dict(color="#7C3AED", size=5),
                        hovertemplate="52W RS New High<extra></extra>",
                        showlegend=False,
                    ),
                    row=2,
                    col=1,
                )

    # Bottom Row: Volume + Pocket Pivot highlights + 30D Volume MA
    up_mask = df_view["Close"] >= df_view["Close"].shift(1).fillna(df_view["Open"])
    pp_mask = df_view["_is_pp"].fillna(False) if cfg.get("scanner_markers", True) else pd.Series(False, index=df_view.index)
    vol_colors = [
        cfg.get("pp_color", "#2563EB") if is_pp else (cfg.get("vol_up_color", "#26A69A") if is_up else cfg.get("vol_down_color", "#EF5350"))
        for is_up, is_pp in zip(up_mask, pp_mask)
    ]

    if cfg.get("vol_plot_type", "Columns") == "Line":
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=df_view["Volume"],
                mode="lines",
                line=dict(color=cfg.get("vol_up_color", "#26A69A"), width=1.4),
                name="Volume",
                showlegend=False,
            ),
            row=vol_row,
            col=1,
        )
    else:
        fig.add_trace(
            go.Bar(
                x=x_idx,
                y=df_view["Volume"],
                marker_color=vol_colors,
                opacity=0.82,
                name="Volume",
                hovertemplate="Vol: %{y:,.0f}<extra></extra>",
                showlegend=False,
            ),
            row=vol_row,
            col=1,
        )

    if cfg.get("show_vol_ma", True) and "_vol_ma" in df_view.columns:
        fig.add_trace(
            go.Scatter(
                x=x_idx,
                y=df_view["_vol_ma"],
                mode="lines",
                name=f"Vol MA {vol_ma_len}",
                line=dict(color="#64748B", width=1.2),
                hovertemplate=f"Vol MA{vol_ma_len}: %{{y:,.0f}}<extra></extra>",
                showlegend=False,
            ),
            row=vol_row,
            col=1,
        )

    # Clean evenly-spaced x-axis date ticks
    n_pts = len(df_view)
    step = max(1, n_pts // 8)
    tick_pos = list(range(0, n_pts, step))
    tick_lbls = [df_view["_dt"].iloc[p].strftime("%b %y" if days_back > 400 else "%d %b") for p in tick_pos]

    last_bar = df_view.iloc[-1]
    prev_bar_c = float(df_view["Close"].iloc[-2]) if n_pts >= 2 else float(last_bar["Close"])
    chg_abs = float(last_bar["Close"]) - prev_bar_c
    chg_p = (chg_abs / prev_bar_c) * 100.0 if prev_bar_c > 0 else 0.0
    chg_hex = "#089981" if chg_abs >= 0 else "#F23645"

    title_str = (
        f"<b>{symbol} · {'1W' if is_weekly else '1D'} · NSE</b>  "
        f"<span style='font-size:12px; color:{chg_hex};'>"
        f"O:{last_bar['Open']:,.2f}  H:{last_bar['High']:,.2f}  L:{last_bar['Low']:,.2f}  "
        f"C:{last_bar['Close']:,.2f} ({chg_abs:+.2f} / {chg_p:+.2f}%)</span>"
    )

    annotations = []
    if rs_rating is not None and pd.notna(rs_rating):
        annotations.append(
            dict(
                text=f"<b>RS: {int(rs_rating)}</b>",
                xref="paper",
                yref="paper",
                x=0.985,
                y=0.985,
                showarrow=False,
                font=dict(size=14, color=fg_color),
                bgcolor="rgba(37, 99, 235, 0.12)",
                bordercolor="#2563EB",
                borderwidth=1,
                borderpad=4,
            )
        )

    fig.update_layout(
        title=dict(text=title_str, x=0.01, font=dict(size=14, color=fg_color)),
        height=height,
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        font=dict(color=fg_color),
        margin=dict(l=12, r=60, t=42, b=24),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=0.88, font=dict(size=11)),
        annotations=annotations,
    )

    y_type = "log" if cfg.get("price_scale", "Logarithmic") == "Logarithmic" else "linear"
    fig.update_yaxes(side="right", showgrid=True, gridcolor=grid_color, linecolor=border_color, row=1, col=1, type=y_type)
    if show_rs:
        fig.update_yaxes(side="right", showgrid=False, showticklabels=False, linecolor=border_color, row=2, col=1)
    fig.update_yaxes(side="right", showgrid=True, gridcolor=grid_color, linecolor=border_color, row=vol_row, col=1)

    for r in range(1, rows + 1):
        fig.update_xaxes(
            showgrid=True,
            gridcolor=grid_color,
            linecolor=border_color,
            tickmode="array",
            tickvals=tick_pos,
            ticktext=tick_lbls if r == rows else [""] * len(tick_pos),
            row=r,
            col=1,
        )

    return fig


@st.dialog("⚙️ Chart Settings", width="medium")
def _show_chart_settings_dialog():
    cfg = dict(st.session_state.chart_settings)

    c1, c2 = st.columns(2)
    with c1:
        interval = st.selectbox("Interval:", ["1 Day", "1 Week"], index=["1 Day", "1 Week"].index(cfg.get("interval", "1 Day")))
        scanner_markers = st.checkbox("Scanner Markers (Pocket Pivots, RS New High, Earnings)", value=bool(cfg.get("scanner_markers", True)))
    with c2:
        ranges = ["3M", "6M", "1Y", "2Y", "3Y", "5Y"]
        date_range = st.selectbox("Date Range:", ranges, index=ranges.index(cfg.get("date_range", "1Y")))
        multi_tf = st.checkbox("Multi Timeframe Charts (1 × 2 Daily + Weekly)", value=bool(cfg.get("multi_timeframe", False)))

    st.markdown("##### Moving Averages")
    ma_updates = {}
    for i in range(1, 5):
        mc1, mc2, mc3, mc4 = st.columns([0.55, 1.1, 1.1, 0.75])
        with mc1:
            ma_updates[f"ma{i}_en"] = st.checkbox(f"MA{i}", value=bool(cfg.get(f"ma{i}_en", True)), key=f"cs_ma{i}_en")
        with mc2:
            curr_t = cfg.get(f"ma{i}_type", "SMA")
            ma_updates[f"ma{i}_type"] = st.selectbox("Type", ["EMA", "SMA"], index=0 if curr_t == "EMA" else 1, key=f"cs_ma{i}_type", label_visibility="collapsed")
        with mc3:
            ma_updates[f"ma{i}_len"] = st.number_input("Len", min_value=2, max_value=400, value=int(cfg.get(f"ma{i}_len", 50)), step=1, key=f"cs_ma{i}_len", label_visibility="collapsed")
        with mc4:
            ma_updates[f"ma{i}_color"] = st.color_picker("Color", value=cfg.get(f"ma{i}_color", "#2563EB"), key=f"cs_ma{i}_color", label_visibility="collapsed")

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


def render_search_tab():
    st.subheader("🔍 Stock Research, Fundamentals & Peer Group Studio")

    # 1. Build Searchable NSE Stock Directory
    directory = get_nse_stock_directory()
    rs_map = st.session_state.get("rs_rating_map") or get_nse_rs_rating_map()
    st.session_state.rs_rating_map = rs_map

    all_syms = sorted(set(directory.keys()) | set(rs_map.keys()))
    options = [f"{s} — {directory.get(s, s)}" for s in all_syms]
    sym_to_opt = {s: f"{s} — {directory.get(s, s)}" for s in all_syms}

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
    tv_sym_clean = f"NSE:{normalize_ticker_key(official_sym)}"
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

    # Load core research datasets
    cfg = st.session_state.chart_settings
    bench_ticker = BENCHMARK_TICKER_MAP.get(cfg.get("rs_benchmark", "Nifty 500 (^CRSLDX)"), "^CRSLDX")
    vol_period_days = st.session_state.get("f_vol_period", 60)

    peer_level = st.session_state.get("research_peer_level", "Basic Industry")

    with st.spinner(f"📡 Loading live chart, fundamentals & peer rankings for {official_sym}..."):
        df_daily, df_bench_d, earnings_dates = fetch_stock_chart_data(
            official_sym, period=cfg.get("date_range", "1Y"), interval="1d", benchmark_ticker=bench_ticker
        )
        fund_data = fetch_stock_company_and_fundamentals(official_sym)
        peer_df, target_class, group_name, target_rank, total_peers = fetch_peer_group_table(
            official_sym, peer_level=peer_level, vol_period_days=vol_period_days
        )

    stock_rs = rs_map.get(official_sym) or rs_map.get(normalize_ticker_key(official_sym))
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

    # Swing Trading Telemetry Bar
    if telemetry:
        m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
        m1.metric("Last Close", f"₹{telemetry['close']:,.2f}", f"{telemetry['chg_pct']:+.2f}%")
        m2.metric("RS Rating", f"{stock_rs}" if stock_rs else "N/A")
        m3.metric("Peer Rank", f"#{target_rank} / {total_peers}" if target_rank else "N/A", peer_level)
        m4.metric("20D ADR %", f"{telemetry['adr_20']:.2f}%")
        m5.metric("From 52W High", f"{telemetry['pct_off_52h']:+.1f}%" if pd.notna(telemetry["pct_off_52h"]) else "N/A")
        ext_str = f"{telemetry['dist_50_atr']:+.1f}x ATR" if pd.notna(telemetry["dist_50_atr"]) else ""
        m6.metric("vs 50 SMA", f"{telemetry['dist_50_pct']:+.1f}%" if pd.notna(telemetry["dist_50_pct"]) else "N/A", ext_str)
        s2_score = telemetry["stage2_score"]
        m7.metric("Stage 2 Score", f"{s2_score} / 8", "🟢 PASS" if s2_score >= 7 else ("🟡 WATCH" if s2_score >= 5 else "🔴 WEAK"))

        with st.expander("📋 Minervini 8-Point Stage 2 Checklist", expanded=False):
            chk_cols = st.columns(4)
            for idx_c, (rule, passed) in enumerate(telemetry["stage2_checks"].items()):
                chk_cols[idx_c % 4].markdown(f"{'✅' if passed else '❌'} {rule}")

    # ==========================================
    # 1. INTERACTIVE CHARTING SECTION
    # ==========================================
    if cfg.get("multi_timeframe", False):
        df_weekly, df_bench_w, _ = fetch_stock_chart_data(
            official_sym, period=cfg.get("date_range", "1Y"), interval="1wk", benchmark_ticker=bench_ticker
        )
        ch_l, ch_r = st.columns(2)
        with ch_l:
            fig_d = _build_stock_chart_figure(official_sym, df_daily, df_bench_d, earnings_dates, cfg, rs_rating=stock_rs, interval_override="1 Day", height=520)
            if fig_d:
                st.plotly_chart(fig_d, use_container_width=True, config={"displayModeBar": True})
            else:
                st.warning("Daily chart data unavailable for this symbol on Yahoo Finance.")
        with ch_r:
            fig_w = _build_stock_chart_figure(official_sym, df_weekly, df_bench_w, earnings_dates, cfg, rs_rating=stock_rs, interval_override="1 Week", height=520)
            if fig_w:
                st.plotly_chart(fig_w, use_container_width=True, config={"displayModeBar": True})
            else:
                st.warning("Weekly chart data unavailable.")
    else:
        if cfg.get("interval", "1 Day") == "1 Week":
            df_plot, df_b_plot, _ = fetch_stock_chart_data(
                official_sym, period=cfg.get("date_range", "1Y"), interval="1wk", benchmark_ticker=bench_ticker
            )
        else:
            df_plot, df_b_plot = df_daily, df_bench_d

        fig_main = _build_stock_chart_figure(official_sym, df_plot, df_b_plot, earnings_dates, cfg, rs_rating=stock_rs, height=560)
        if fig_main:
            st.plotly_chart(fig_main, use_container_width=True, config={"displayModeBar": True})
        else:
            st.warning("Chart OHLCV data is currently unavailable on Yahoo Finance for this symbol.")

    st.markdown("---")

    # ==========================================
    # 2. FUNDAMENTALS + COMPANY INFO + AI SUMMARY
    # ==========================================
    col_fund, col_info = st.columns([1.45, 1.0])

    with col_fund:
        st.markdown("#### 📊 Institutional Fundamentals (Quarterly & Annual)")
        header_meta = (
            f"<b>Sector:</b> {target_class.get('Sector', 'Unclassified')} &nbsp;|&nbsp; "
            f"<b>Industry:</b> {target_class.get('Industry', 'Unclassified')} &nbsp;|&nbsp; "
            f"<b>FF:</b> {fund_data.get('free_float_str', 'N/A')}"
        )
        ftab_q, ftab_a, ftab_sh = st.tabs(["📅 Quarterly", "📆 Annual", "🏦 Shareholding (CAN SLIM 'I')"])

        with ftab_q:
            st.markdown(render_fundamentals_html_table(fund_data.get("quarterly_df"), header_meta), unsafe_allow_html=True)
        with ftab_a:
            st.markdown(render_fundamentals_html_table(fund_data.get("annual_df"), header_meta), unsafe_allow_html=True)
        with ftab_sh:
            sh_df = fund_data.get("shareholding_df")
            if sh_df is not None and not sh_df.empty:
                st.dataframe(sh_df, use_container_width=True, hide_index=True)
            else:
                st.info("Shareholding trend table unavailable on Screener.in for this ticker.")

        # Key Ratios Strip
        ratios = fund_data.get("ratios", {})
        if ratios:
            st.write("")
            key_order = [k for k in ["Market Cap", "Stock P/E", "ROCE", "ROE", "Book Value", "Dividend Yield"] if k in ratios]
            if key_order:
                r_cols = st.columns(len(key_order))
                for r_c, k_name in zip(r_cols, key_order):
                    r_c.metric(k_name, ratios[k_name])

    with col_info:
        st.markdown("#### 🏢 Company Info & AI Intelligence")
        tab_comp, tab_ai = st.tabs(["🏢 Company Info", "🧠 AI Summary & Catalysts"])

        with tab_comp:
            about_txt = fund_data.get("about", "")
            if about_txt:
                st.markdown(
                    f"<div style='background:#161b26; border:1px solid #2b2f3e; border-radius:8px; "
                    f"padding:14px; font-size:13.5px; line-height:1.6; color:#e2e8f0;'>{about_txt}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("Company business description unavailable.")
            if fund_data.get("website"):
                st.caption(f"🌐 Website: {fund_data['website']}")

        with tab_ai:
            clean_key = normalize_ticker_key(official_sym)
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
                    with st.container(height=270):
                        st.markdown(report_body)
            else:
                st.info("No saved AI Fundamental report yet. Click **⚡ Run AI Analysis** above to analyze Screener PDFs & earnings quality.")

            if saved_cat and saved_cat.get("report_md"):
                with st.expander(f"💎 Saved Catalyst Report ({saved_cat.get('date', '')})", expanded=False):
                    st.markdown(saved_cat["report_md"])

    st.markdown("---")

    # ==========================================
    # 3. PEER GROUP TABLE (WITH PEER RANK & FULL SCREENER COLUMNS)
    # ==========================================
    ph1, ph2 = st.columns([2.6, 1.4])
    with ph1:
        st.markdown(f"#### 🏆 Peer Group — **{group_name}** ({total_peers} NSE Stocks)")
    with ph2:
        st.radio(
            "Peer Scope:",
            options=["Basic Industry", "Industry", "Sector"],
            horizontal=True,
            key="research_peer_level",
            label_visibility="collapsed",
        )

    if peer_df is None or peer_df.empty:
        st.info("No peer group data found for this classification.")
    else:
        # Group breadth summary strip
        valid_rs = peer_df["RS Rating"].dropna()
        med_rs = int(valid_rs.median()) if not valid_rs.empty else "N/A"
        above_50 = int((peer_df["Close"] > peer_df["SMA50"]).sum()) if "SMA50" in peer_df.columns else 0
        pct_above_50 = round((above_50 / max(len(peer_df), 1)) * 100.0, 1)
        leader_row = peer_df[peer_df["Peer Rank"] == 1]
        leader_txt = f"{leader_row.iloc[0]['name']} (RS {leader_row.iloc[0]['RS Rating']})" if not leader_row.empty else "N/A"
        st.caption(
            f"📊 **Group Health:** Leader: **{leader_txt}** &nbsp;|&nbsp; "
            f"Median RS: **{med_rs}** &nbsp;|&nbsp; "
            f"Peers > 50 SMA: **{above_50}/{len(peer_df)} ({pct_above_50}%)** &nbsp;|&nbsp; "
            f"⭐ Searched stock pinned at Row 1 with its true Peer Rank."
        )

        # Enrich with Watchlist dots, Circuit badges & Fundamental verdicts (matching Screener tab)
        df_p = peer_df.copy()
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
        df_p["_is_circuit"] = df_p.apply(lambda r: is_circuit_stock_badge(r, nse_bands_map), axis=1)
        df_p["_clean_upper"] = df_p["name"].astype(str).str.upper()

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

        df_p["name"] = df_p.apply(
            lambda r: (
                f"{'⭐ ' if r['_is_target'] else ''}{r['name']}"
                f"{' 🚨' if r['_is_circuit'] else ''}"
                f"{(' ' + wl_dot_map.get(r['_norm_name'], '')) if wl_dot_map.get(r['_norm_name'], '') else ''}"
            ).strip(),
            axis=1,
        )

        vol_display_label = f"{vol_period_days}D Close×AvgVol (₹ Cr)"
        peer_cols = [
            "Peer Rank", "TV_Symbol", "name", "RS Rating", "Fundamental",
            "Close", "Change %", "ADR %", "EPS Q YoY %", "Sales Q YoY %",
            "Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M",
            vol_display_label, "Rel Vol", "Market Cap (₹ Cr)", "IPO Date",
            "Sector", "Industry", "Basic Industry", "TV_Link", "Screener_Link",
        ]
        peer_cols = [c for c in peer_cols if c in df_p.columns]

        peer_event = st.dataframe(
            df_p[peer_cols],
            use_container_width=True,
            hide_index=True,
            height=420,
            on_select="rerun",
            selection_mode="multi-row",
            column_config=get_left_aligned_column_config(peer_cols),
            key=f"research_peer_table_{official_sym}_{peer_level}",
        )

        sel_peers = parse_table_selection_multi(peer_event, df_p, "TV_Symbol")

        pa1, pa2, pa3, pa4 = st.columns([1.4, 1.5, 1.3, 1.8])
        with pa1:
            if len(sel_peers) == 1:
                jump_sym = resolve_official_nse_symbol(sel_peers[0])
                if st.button(f"🔍 Research {jump_sym}", type="primary", use_container_width=True, key="peer_jump_btn"):
                    st.session_state.research_selected_sym = jump_sym
                    st.rerun()
            else:
                st.button("🔍 Select 1 Peer to Open", disabled=True, use_container_width=True, key="peer_jump_dis")
        with pa2:
            peer_wl_target = st.selectbox("Target Watchlist:", options=wl_names, key="peer_wl_target_sel", label_visibility="collapsed")
        with pa3:
            if st.button(f"➕ Add Selected ({len(sel_peers)})", type="primary", disabled=(len(sel_peers) == 0), use_container_width=True, key="peer_add_wl_btn"):
                added = 0
                for ps in sel_peers:
                    if ps not in st.session_state.watchlists[peer_wl_target]:
                        st.session_state.watchlists[peer_wl_target].append(ps)
                        added += 1
                save_watchlists(st.session_state.watchlists)
                st.success(f"Added {added} peer(s) to **{peer_wl_target}**!")
        with pa4:
            if sel_peers:
                st.code(", ".join(sel_peers), language="text")
            else:
                st.caption("💡 Select 1 row to switch stock, or multi-select peers to add/copy to TradingView.")
