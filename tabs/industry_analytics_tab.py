import inspect
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from modules.config import parse_table_selection_multi
from modules.data import (
    BENCHMARK_TICKER_MAP,
    get_full_nse_analytics_universe,
    fetch_group_synthetic_chart_data,
    get_nse_circuit_bands,
    resolve_official_nse_symbol,
    normalize_ticker_key,
)
from modules.state import save_watchlists, get_overrides_signature
from modules.styling import (
    get_left_aligned_column_config,
    get_circuit_badge_series,
)
from modules.chart_grid import render_chart_grid_body, prefetch_table_top_charts
from tabs.search_tab import _render_lightweight_chart


_fragment = getattr(st, "fragment", lambda fn: fn)


def _rerun_app():
    """Triggers a full-app rerun even when called from inside a @st.fragment."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def _is_tab_active(tab_container):
    """Returns True if the tab is open (or if running on older Streamlit without .open)."""
    return getattr(tab_container, "open", None) is not False


_MA_COL_MAP = {
    "200 SMA": ("Above_200SMA", "> 200S %", "% of stocks trading above 200 SMA"),
    "50 SMA": ("Above_50SMA", "> 50S %", "% of stocks trading above 50 SMA"),
    "20 SMA": ("Above_20SMA", "> 20S %", "% of stocks trading above 20 SMA"),
    "21 EMA": ("Above_21EMA", "> 21E %", "% of stocks trading above 21 EMA"),
}

_PERF_COL_MAP = {
    "1 Week": ("Perf % 1W", "1W %", "Median 1-Week Return %"),
    "1 Month": ("Perf % 1M", "1M %", "Median 1-Month Return %"),
    "3 Months": ("Perf % 3M", "3M %", "Median 3-Month Return %"),
    "6 Months": ("Perf % 6M", "6M %", "Median 6-Month Return %"),
}


def _render_preset_logic_box(preset_choice, metric_col, rs_pct_col):
    """Renders a clear logic breakdown card directly below the Rotation Leaderboard table."""
    if preset_choice.startswith("🔥"):
        title = "🔥 Emerging Thrust — Preset Logic"
        gates = "<code>≥ 50%</code> of stocks trading above <code>21 EMA</code>"
        sort_order = "<code>1M %</code> → <code>1W %</code> → <code>Median RS</code> (highest first)"
        usage = (
            "Surfaces groups where institutional buying is accelerating <b>right now</b>. "
            "Best used daily to hunt active breakouts, pocket pivots, and tight bull flags—especially in groups "
            "that also rank near the top of <b>Stage 2 Powerhouses</b>."
        )
    elif preset_choice.startswith("🏆"):
        title = "🏆 Stage 2 Powerhouses — Preset Logic"
        gates = "<code>≥ 50%</code> of stocks above <code>50 SMA</code> <b>AND</b> <code>Median RS ≥ 60</code>"
        sort_order = f"<code>Median RS</code> → <code>6M %</code> → <code>{rs_pct_col}</code> (highest first)"
        usage = (
            "Anchors you in confirmed, multi-month institutional leadership and filters out lagging groups. "
            "Top-ranked powerhouses showing a mild <code>-1%</code> to <code>-3%</code> 1W pullback often offer "
            "the cleanest low-risk VCP and 21 EMA / 50 SMA pullback setups."
        )
    elif preset_choice.startswith("🔄"):
        title = "🔄 Fresh Rotation Movers — Preset Logic"
        gates = "<code>≥ 40%</code> of stocks above <code>21 EMA</code> <b>AND</b> <code>1M % &gt; 0%</code>"
        sort_order = "<code>6M→1M Jump</code> (Rank_6M − Rank_1M) → <code>1M %</code> → <code>Median RS</code>"
        usage = (
            "Detects fresh institutional money rotating into a neglected theme 2–4 weeks before its 6M RS catches up. "
            "The positive 1M return and 21 EMA breadth gates strip out dead-cat bounces so you can stalk early Stage 1→2 leaders."
        )
    else:
        title = "📊 Active Lens Sort — Preset Logic"
        gates = "None beyond your global liquidity guardrails (Min Stock MCap, 30D Turnover, Min Stocks & Group MCap)"
        sort_order = f"<code>{metric_col}</code> → <code>Median RS</code> → <code>Stocks</code> (highest first)"
        usage = (
            "Shows the unfiltered universe ranked strictly by whichever Analysis Lens is selected above. "
            "Useful for inspecting full breadth across all qualifying groups without applying preset cutoffs."
        )

    st.markdown(
        f"""
        <div style="background:#141923; border:1px solid #2b3245; border-left:3px solid #2563eb;
                    border-radius:6px; padding:10px 14px; margin:6px 0 12px 0; font-size:12.5px;
                    line-height:1.55; color:#cbd5e1;">
            <div style="font-weight:700; color:#f1f5f9; margin-bottom:4px;">{title}</div>
            <div><b>Hard Filters:</b> {gates} &nbsp;|&nbsp; <b>Sort Priority:</b> {sort_order}</div>
            <div style="margin-top:4px; color:#94a3b8;"><b>How it helps:</b> {usage}</div>
            <div style="margin-top:4px; font-size:11.5px; color:#64748b;">
                Note: All return columns (1W/1M/3M/6M) and RS are group <b>medians</b> so one outlier stock cannot skew an industry's rank.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _compute_group_metrics(
    df_univ,
    group_col,
    near_52w_pct=15.0,
    rs_cutoff=80,
    ma_choice="200 SMA",
    perf_choice="1 Month",
    min_stocks=4,
    min_group_mcap=100.0,
):
    """Vectorized group breadth, RS clustering, 52W-high proximity, and 1W/1M/3M/6M returns."""
    if df_univ is None or df_univ.empty or group_col not in df_univ.columns:
        return pd.DataFrame()

    grp_str = df_univ[group_col].astype(str).str.strip()
    valid_mask = df_univ[group_col].notna() & (grp_str != "") & (grp_str != "Unclassified")
    if not valid_mask.any():
        return pd.DataFrame()

    df_valid = df_univ.loc[valid_mask].copy()
    rs_raw = pd.to_numeric(df_valid["RS Rating"], errors="coerce")
    mc_num = df_valid["Market Cap (₹ Cr)"].fillna(0.0)

    df_valid["_rs_raw"] = rs_raw
    df_valid["_rs_sort"] = rs_raw.fillna(-1.0)
    df_valid["_mc_sort"] = df_valid["Market Cap (₹ Cr)"].fillna(-1.0)
    df_valid["_mc_sum"] = mc_num
    df_valid["_pass_52w"] = (df_valid["Pct_Below_52WH"].notna() & (df_valid["Pct_Below_52WH"] <= near_52w_pct)).astype(int)
    df_valid["_pass_rs"] = (rs_raw >= rs_cutoff).fillna(False).astype(int)
    df_valid["_a21e"] = df_valid["Above_21EMA"].fillna(False).astype(int)
    df_valid["_a20s"] = df_valid["Above_20SMA"].fillna(False).astype(int)
    df_valid["_a50s"] = df_valid["Above_50SMA"].fillna(False).astype(int)
    df_valid["_a200s"] = df_valid["Above_200SMA"].fillna(False).astype(int)

    # Single pre-sort so .first() inside groupby immediately yields the #1 RS leader per group
    df_sorted = df_valid.sort_values(by=["_rs_sort", "_mc_sort"], ascending=[False, False])

    agg_dict = {
        "Stocks": ("name", "size"),
        "Group MCap (₹ Cr)": ("_mc_sum", "sum"),
        "_n_52w": ("_pass_52w", "sum"),
        "_n_rs": ("_pass_rs", "sum"),
        "_n_21e": ("_a21e", "sum"),
        "_n_20s": ("_a20s", "sum"),
        "_n_50s": ("_a50s", "sum"),
        "_n_200s": ("_a200s", "sum"),
        "Median RS": ("_rs_raw", "median"),
        "1W %": ("Perf % 1W", "median"),
        "1M %": ("Perf % 1M", "median"),
        "3M %": ("Perf % 3M", "median"),
        "6M %": ("Perf % 6M", "median"),
        "_top_name": ("name", "first"),
        "_top_rs": ("_rs_raw", "first"),
    }
    if group_col != "Sector" and "Sector" in df_sorted.columns:
        agg_dict["Sector"] = ("Sector", "first")

    res = df_sorted.groupby(group_col, sort=False).agg(**agg_dict).reset_index()

    res = res[(res["Stocks"] >= min_stocks) & (res["Group MCap (₹ Cr)"] >= min_group_mcap)].copy()
    if res.empty:
        return pd.DataFrame()

    if group_col != "Sector" and "Sector" not in res.columns:
        res["Sector"] = ""

    n_tot = res["Stocks"].astype(float)
    rs_pct_col = f"% of stocks with RS ≥ {int(rs_cutoff)}"
    res["Group MCap (₹ Cr)"] = res["Group MCap (₹ Cr)"].round(0)
    res["Near 52WH %"] = ((res["_n_52w"] / n_tot) * 100.0).round(1)
    res[rs_pct_col] = ((res["_n_rs"] / n_tot) * 100.0).round(1)
    res["> 21E %"] = ((res["_n_21e"] / n_tot) * 100.0).round(1)
    res["> 20S %"] = ((res["_n_20s"] / n_tot) * 100.0).round(1)
    res["> 50S %"] = ((res["_n_50s"] / n_tot) * 100.0).round(1)
    res["> 200S %"] = ((res["_n_200s"] / n_tot) * 100.0).round(1)

    for c in ("Median RS", "1W %", "1M %", "3M %", "6M %"):
        res[c] = res[c].round(1)

    res["Top Leader"] = [
        f"{nm} (RS {int(rs) if pd.notna(rs) else 'N/A'})"
        for nm, rs in zip(res["_top_name"].tolist(), res["_top_rs"].tolist())
    ]
    res = res.drop(columns=["_top_name", "_top_rs"])

    r6 = res["6M %"].rank(ascending=False, method="min")
    r1 = res["1M %"].rank(ascending=False, method="min")
    res["6M→1M Jump"] = (r6 - r1).round().astype("Int64")

    return res.reset_index(drop=True)


def _build_horizontal_bar_chart(
    df_top,
    label_col,
    metric_col,
    title_text,
    is_signed=False,
    highlight_label=None,
    height=None,
):
    """Builds a clickable ChartsMaze-style horizontal bar chart and returns (fig, ordered_plot_labels)."""
    df_plot = df_top.iloc[::-1].reset_index(drop=True).copy()
    vals = df_plot[metric_col].fillna(0.0).tolist()
    labels = df_plot[label_col].tolist()

    colors = []
    for lbl, v in zip(labels, vals):
        if highlight_label and lbl == highlight_label:
            colors.append("#2563EB")
        elif is_signed and v < 0:
            colors.append("#EF4444")
        else:
            colors.append("#10B981")

    txt_labels = [
        f"{v:+.1f}%" if is_signed else f"{v:.0f}%"
        for v in vals
    ]

    custom_hover = [
        f"<b>{lbl}</b><br>{metric_col}: {t}<br>Stocks: {int(n)} | Median RS: {rs}<br>Leader: {ldr}<br><i>Click bar to open in Group Deep Dive</i>"
        for lbl, t, n, rs, ldr in zip(
            labels,
            txt_labels,
            df_plot["Stocks"],
            df_plot["Median RS"].fillna(0).round().astype(int),
            df_plot["Top Leader"],
        )
    ]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            customdata=labels,
            marker=dict(color=colors, line=dict(width=0)),
            text=txt_labels,
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=12, family="Arial"),
            hovertext=custom_hover,
            hoverinfo="text",
        )
    )

    calc_h = height or max(360, min(920, len(df_plot) * 28 + 80))
    fig.update_layout(
        title=dict(text=title_text, x=0.01, font=dict(size=14, color="#E2E8F0")),
        height=calc_h,
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(color="#E2E8F0", size=12),
        margin=dict(l=10, r=24, t=42, b=16),
        xaxis=dict(
            showgrid=True,
            gridcolor="#1E222D",
            zeroline=True,
            zerolinecolor="#334155",
            ticksuffix="%",
        ),
        yaxis=dict(
            showgrid=False,
            automargin=True,
            tickfont=dict(size=12, color="#E2E8F0"),
        ),
        clickmode="event+select",
    )
    return fig, labels


def _extract_clicked_bar_label(event, ordered_plot_labels):
    """Reliably extracts the clicked bar label via y, customdata, label, or point_index."""
    if not event or not isinstance(event, dict):
        return None
    pts = event.get("selection", {}).get("points", [])
    if not pts:
        return None

    valid_set = set(ordered_plot_labels)
    for p in pts:
        for field in ("y", "customdata", "label"):
            val = p.get(field)
            if isinstance(val, list) and val:
                val = val[0]
            if val in valid_set:
                return val
        for idx_field in ("point_index", "pointNumber", "pointIndex"):
            idx_val = p.get(idx_field)
            if isinstance(idx_val, int) and 0 <= idx_val < len(ordered_plot_labels):
                return ordered_plot_labels[idx_val]
    return None


def _enrich_constituent_display(df_sub):
    """Vectorized formatting for Watchlist dots, Circuit badges, and AI Fundamental verdicts."""
    df_c = df_sub.copy()
    df_c["_rs_sort"] = pd.to_numeric(df_c["RS Rating"], errors="coerce").fillna(-1)
    df_c["_mc_sort"] = df_c["Market Cap (₹ Cr)"].fillna(-1)
    df_c = df_c.sort_values(by=["_rs_sort", "_mc_sort"], ascending=[False, False]).reset_index(drop=True)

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
    is_circuit = get_circuit_badge_series(df_c, nse_bands_map)
    df_c["_is_circuit"] = is_circuit

    def _fmt_verdict(v_str):
        if v_str == "PASS 🟢": return "🟢 PASS"
        if v_str == "WATCHLIST 🟡": return "🟡 WATCHLIST"
        if v_str == "FAIL 🔴": return "🔴 FAIL"
        return v_str

    fund_badge_map = {
        normalize_ticker_key(k): f"{_fmt_verdict(v.get('verdict', ''))} ({v.get('date', '')})"
        for k, v in st.session_state.fundamental_reports.items()
    }
    df_c["Fundamental"] = df_c["_norm_name"].map(fund_badge_map).fillna("⚪ Not Analyzed")
    df_c["% Off 52WH"] = df_c["Pct_Below_52WH"]

    df_c["name"] = [
        f"{nm}{' 🚨' if circ else ''}{(' ' + wl_dot_map[nn]) if nn in wl_dot_map else ''}".strip()
        for nm, nn, circ in zip(df_c["name"].tolist(), df_c["_norm_name"].tolist(), is_circuit.tolist())
    ]
    return df_c


@_fragment
def _render_synthetic_chart_fragment(df_grp, selected_group, turnover_col, key_prefix):
    """Isolated @st.fragment for the Equal-Weighted Synthetic Index chart & timeframe/benchmark switches."""
    hdr_l, hdr_tf, hdr_bench = st.columns([2.2, 0.9, 1.4])
    with hdr_l:
        st.markdown(f"### 📈 Group Deep Dive — **{selected_group}** ({len(df_grp)} Qualifying NSE Stocks)")
    with hdr_tf:
        synth_tf = st.radio(
            "Interval",
            options=["1 Day", "1 Week"],
            horizontal=True,
            key=f"{key_prefix}_synth_tf",
            label_visibility="collapsed",
        )
    with hdr_bench:
        bench_opts = list(BENCHMARK_TICKER_MAP.keys())
        default_b = st.session_state.chart_settings.get("rs_benchmark", bench_opts[0])
        synth_bench_lbl = st.selectbox(
            "RS Benchmark",
            options=bench_opts,
            index=bench_opts.index(default_b) if default_b in bench_opts else 0,
            key=f"{key_prefix}_synth_bench",
            label_visibility="collapsed",
        )

    med_rs = pd.to_numeric(df_grp["RS Rating"], errors="coerce").median()
    pct_50 = round(float(df_grp["Above_50SMA"].mean() * 100.0), 1)
    pct_200 = round(float(df_grp["Above_200SMA"].mean() * 100.0), 1)
    pct_15h = round(float((df_grp["Pct_Below_52WH"] <= 15.0).mean() * 100.0), 1)
    med_1w = df_grp["Perf % 1W"].median()
    med_1m = df_grp["Perf % 1M"].median()

    t1, t2, t3, t4, t5, t6 = st.columns(6)
    t1.metric("Median RS", f"{int(round(med_rs))}" if pd.notna(med_rs) else "N/A")
    t2.metric("Near 52W High (<15%)", f"{pct_15h:.0f}%")
    t3.metric("> 50 SMA", f"{pct_50:.0f}%")
    t4.metric("> 200 SMA", f"{pct_200:.0f}%")
    t5.metric("Median 1W %", f"{med_1w:+.1f}%" if pd.notna(med_1w) else "N/A")
    t6.metric("Median 1M %", f"{med_1m:+.1f}%" if pd.notna(med_1m) else "N/A")

    # Equal-Weighted Synthetic Index Chart (Top 15 liquid constituents by 30D Turnover & Market Cap)
    df_liq_top = df_grp.sort_values(
        by=[turnover_col, "Market Cap (₹ Cr)"],
        ascending=[False, False],
        na_position="last",
    ).head(15)
    top_syms_tuple = tuple(df_liq_top["name"].astype(str).str.upper().tolist())

    cfg_synth = dict(st.session_state.chart_settings)
    cfg_synth["interval"] = synth_tf
    cfg_synth["rs_benchmark"] = synth_bench_lbl
    bench_ticker = BENCHMARK_TICKER_MAP.get(synth_bench_lbl, "^CRSLDX")
    yf_interval = "1wk" if synth_tf == "1 Week" else "1d"

    with st.spinner(f"📡 Building Equal-Weighted Index chart for {selected_group} (Top {len(top_syms_tuple)} liquid stocks)..."):
        df_synth, df_bench, used_cnt = fetch_group_synthetic_chart_data(
            top_syms_tuple,
            period=cfg_synth.get("date_range", "1Y"),
            interval=yf_interval,
            benchmark_ticker=bench_ticker,
        )

    if not df_synth.empty:
        df_synth_plot = df_synth.copy()
        df_synth_plot["Volume"] = df_synth_plot["Volume"].fillna(0.0) * 1e7
        uid = f"{key_prefix}_{normalize_ticker_key(selected_group).lower()[:24]}"
        _render_lightweight_chart(
            symbol=f"{selected_group} (EW-{used_cnt})",
            df_full=df_synth_plot,
            df_bench=df_bench,
            earnings_dates=[],
            cfg=cfg_synth,
            rs_rating=round(med_rs) if pd.notna(med_rs) else None,
            interval_override=synth_tf,
            height=500,
            chart_uid=uid,
        )
        st.caption(
            f"📐 **Equal-Weighted Synthetic Index** built from the top **{used_cnt}** liquid NSE stocks in **{selected_group}** "
            f"(rebased to 100 · Volume pane = combined daily rupee turnover). Uses your saved **Chart Settings**."
        )
    else:
        st.warning("Could not fetch enough Yahoo Finance history to render the synthetic chart for this group.")


@_fragment
def _render_constituent_section_fragment(df_disp, selected_group, turnover_col, key_prefix):
    """
    Isolated @st.fragment for Group Deep Dive Pattern Recognition Engine, Constituent Table View /
    Chart View toggle, row selection, Watchlist bulk-add, and Chart View pagination without
    re-running parent charts, group metrics, or the Synthetic Index chart.
    """
    grp_slug = normalize_ticker_key(selected_group)
    total_constituents = len(df_disp)

    # Group-scoped Pattern Recognition Engine (off by default per group so group switches stay instant)
    with st.expander(
        f"📐 Quantitative Pattern Recognition Engine — Scan {selected_group} ({total_constituents} Stocks)",
        expanded=False,
    ):
        st.caption(
            "Scans only the constituents of this Group Deep Dive using the shared OHLCV cache "
            "and draws detected trendlines, base channels & daily trigger arrows directly on Chart View and Stock Research."
        )
        c_en, c_mode = st.columns([1, 2])
        with c_en:
            ia_en_patterns = st.checkbox(
                "Enable Pattern Scan",
                value=False,
                key=f"{key_prefix}_pat_en_{grp_slug}",
            )
        with c_mode:
            ia_combo_mode = st.selectbox(
                "Match Logic:",
                options=["Match ANY Selected Pattern / Trigger", "Require Action Trigger INSIDE a Base"],
                disabled=not ia_en_patterns,
                label_visibility="collapsed",
                key=f"{key_prefix}_pat_mode",
            )

        st.caption("🔹 **Base Structures (The Setup):**")
        col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns(5)
        with col_b1:
            ia_pat_flat = st.checkbox("📐 Flat Base (10+ Bars < 15%)", value=True, disabled=not ia_en_patterns, key=f"{key_prefix}_pf")
        with col_b2:
            ia_pat_flag = st.checkbox("🚩 Bull Flag / Pennant", value=True, disabled=not ia_en_patterns, key=f"{key_prefix}_pfl")
        with col_b3:
            ia_pat_asc_tri = st.checkbox("📐 Ascending Triangle", value=True, disabled=not ia_en_patterns, key=f"{key_prefix}_pat")
        with col_b4:
            ia_pat_desc_tri = st.checkbox("🔻 Descending Triangle", value=True, disabled=not ia_en_patterns, key=f"{key_prefix}_pdt")
        with col_b5:
            ia_pat_sym_tri = st.checkbox("🔷 Symmetrical Triangle", value=True, disabled=not ia_en_patterns, key=f"{key_prefix}_pst")

        st.caption("⚡ **Action Triggers (Daily Entry Timing — Upper 40% Close + Range < ATR14):**")
        col_t1, col_t2, col_t3, col_t4 = st.columns(4)
        with col_t1:
            ia_pat_inside = st.checkbox("🎯 Inside Bar (NR14 + Vol Dry)", value=False, disabled=not ia_en_patterns, key=f"{key_prefix}_pin")
        with col_t2:
            ia_pat_ema21 = st.checkbox("⚡ 21 EMA Shakeout", value=False, disabled=not ia_en_patterns, key=f"{key_prefix}_p21")
        with col_t3:
            ia_pat_ema10 = st.checkbox("🔥 10 EMA Shakeout", value=False, disabled=not ia_en_patterns, key=f"{key_prefix}_p10")
        with col_t4:
            ia_pat_gap_rev = st.checkbox("🔄 Gap Down Reversal", value=False, disabled=not ia_en_patterns, key=f"{key_prefix}_pgr")

    ia_pat_config = {
        "flat": ia_pat_flat,
        "flag": ia_pat_flag,
        "asc_tri": ia_pat_asc_tri,
        "desc_tri": ia_pat_desc_tri,
        "sym_tri": ia_pat_sym_tri,
        "inside": ia_pat_inside,
        "ema21": ia_pat_ema21,
        "ema10": ia_pat_ema10,
        "gap_rev": ia_pat_gap_rev,
    }

    df_active = df_disp
    pat_ran = False
    if ia_en_patterns and not df_disp.empty and any(ia_pat_config.values()):
        with st.spinner(f"📐 Scanning {total_constituents} constituents in {selected_group} via cached OHLCV..."):
            from modules.patterns import run_pattern_engine
            df_active = run_pattern_engine(df_disp, ia_pat_config, ia_combo_mode)
            pat_ran = True

    ch1, ch2 = st.columns([2.6, 1.2])
    with ch1:
        if pat_ran:
            st.markdown(
                f"#### 📋 Constituent Stocks in **{selected_group}** "
                f"— 📐 **{len(df_active)} of {total_constituents}** Pattern Matches (Sorted by RS Rating)"
            )
        else:
            st.markdown(f"#### 📋 Constituent Stocks in **{selected_group}** (Sorted by RS Rating)")
    with ch2:
        const_view = st.radio(
            "Constituent Display Mode",
            options=["📋 Table View", "📈 Chart View"],
            horizontal=True,
            key=f"{key_prefix}_const_view_mode",
            label_visibility="collapsed",
        )

    if df_active.empty:
        st.warning(
            f"No constituents in **{selected_group}** matched the selected geometric patterns or triggers. "
            "Uncheck **Enable Pattern Scan** or select broader patterns above to view all stocks."
        )
        return

    if const_view == "📈 Chart View":
        cg_suffix = f"{grp_slug[:18]}_pat" if pat_ran else grp_slug[:18]
        render_chart_grid_body(
            df_active,
            key_prefix=f"{key_prefix}_cg_{cg_suffix}",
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
        # Silently pre-warm top RS constituent stocks + RS benchmark while viewing Table View
        prefetch_table_top_charts(
            df_active,
            symbol_col="TV_Symbol",
            fallback_symbol_col="name",
            default_per_page=8,
        )

        table_cols = [
            "TV_Symbol", "name", "RS Rating", "Fundamental", "Close", "Change %",
            "ADR %", "% Off 52WH", "EPS Q YoY %", "Sales Q YoY %",
            "Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M",
            turnover_col, "Rel Vol", "Market Cap (₹ Cr)", "IPO Date",
            "Basic Industry", "TV_Link", "Screener_Link",
        ]
        if pat_ran and "Detected_Pattern" in df_active.columns:
            table_cols.insert(4, "Detected_Pattern")
        table_cols = [c for c in table_cols if c in df_active.columns]

        tbl_key = f"{key_prefix}_const_tbl_{grp_slug}{'_pat' if pat_ran else ''}"
        ev_const = st.dataframe(
            df_active[table_cols],
            use_container_width=True,
            hide_index=True,
            height=390,
            on_select="rerun",
            selection_mode="multi-row",
            column_config=get_left_aligned_column_config(table_cols),
            key=tbl_key,
        )

        sel_syms = parse_table_selection_multi(ev_const, df_active, "TV_Symbol")
        wl_names = list(st.session_state.watchlists.keys())

        a1, a2, a3, a4 = st.columns([1.4, 1.3, 1.3, 1.8])
        with a1:
            if len(sel_syms) == 1:
                jump_sym = resolve_official_nse_symbol(sel_syms[0])
                if st.button(f"🔍 Research {jump_sym}", type="primary", use_container_width=True, key=f"{key_prefix}_jump_btn"):
                    st.session_state._pending_research_sym = jump_sym
                    st.session_state._switch_to_research_tab = True
                    st.session_state._research_scroll_top = True
                    _rerun_app()
            else:
                st.button("🔍 Select 1 Stock to Research", disabled=True, use_container_width=True, key=f"{key_prefix}_jump_dis")
        with a2:
            wl_target = st.selectbox("Target Watchlist", options=wl_names, key=f"{key_prefix}_wl_sel", label_visibility="collapsed")
        with a3:
            if st.button(f"➕ Add Selected ({len(sel_syms)})", type="primary", disabled=(len(sel_syms) == 0), use_container_width=True, key=f"{key_prefix}_wl_add"):
                added = 0
                for s in sel_syms:
                    if s not in st.session_state.watchlists[wl_target]:
                        st.session_state.watchlists[wl_target].append(s)
                        added += 1
                save_watchlists(st.session_state.watchlists)
                st.success(f"Added {added} stock(s) to **{wl_target}**!")
        with a4:
            if sel_syms:
                st.code(", ".join(sel_syms), language="text")
            else:
                all_tv = df_active["TV_Symbol"].tolist()
                with st.expander(f"📋 Copy All {len(all_tv)} Tickers to TradingView", expanded=False):
                    st.code(", ".join(all_tv), language="text")


def _render_group_deep_dive(df_filtered, group_col, selected_group, key_prefix):
    """Renders the on-the-fly Equal-Weighted Synthetic Chart + Constituent Stocks (Table / Chart View)."""
    if not selected_group:
        return

    df_grp = df_filtered[df_filtered[group_col] == selected_group].copy()
    if df_grp.empty:
        st.info(f"No stocks matched your liquidity filters inside **{selected_group}**.")
        return

    st.markdown("---")
    turnover_col = "30D Close×AvgVol (₹ Cr)" if "30D Close×AvgVol (₹ Cr)" in df_grp.columns else "60D Close×AvgVol (₹ Cr)"

    # Sibling Fragment 1: Equal-Weighted Synthetic Chart
    _render_synthetic_chart_fragment(df_grp, selected_group, turnover_col, key_prefix)

    # Sibling Fragment 2: Constituent Pattern Engine + Table View / Chart View Switch
    df_disp = _enrich_constituent_display(df_grp)
    _render_constituent_section_fragment(df_disp, selected_group, turnover_col, key_prefix)


def render_industry_analytics_tab():
    st.subheader("🔥 Sector & Industry Analysis (Breadth, Relative Strength & Rotation)")

    overrides_sig = get_overrides_signature()
    with st.spinner("⚡ Loading full NSE universe for Sector & Industry Analysis..."):
        df_raw = get_full_nse_analytics_universe(overrides_sig=overrides_sig)

    if df_raw.empty:
        st.warning("Unable to load NSE universe from TradingView right now. Please refresh in a moment.")
        return

    # 1. Global Regime & Liquidity Guardrails (Defaults: MCap 1000 Cr, 30D Turnover 5.0 Cr)
    g1, g2, g3, g4, g5 = st.columns([1.15, 1.15, 1.1, 1.15, 1.0])
    with g1:
        min_stock_mcap = st.number_input(
            "Min Stock MCap (₹ Cr):",
            min_value=0,
            max_value=100000,
            value=1000,
            step=100,
            key="ia_min_stock_mcap_v2",
            help="Filters out illiquid micro-caps BEFORE computing group percentages. Set to 0 to include all NSE stocks.",
        )
    with g2:
        min_turnover = st.number_input(
            "Min 30D Turnover (₹ Cr):",
            min_value=0.0,
            max_value=500.0,
            value=5.0,
            step=0.5,
            key="ia_min_turnover_30d",
        )
    with g3:
        min_stocks_ind = st.number_input(
            "Min Stocks in Industry:",
            min_value=1,
            max_value=50,
            value=4,
            step=1,
            key="ia_min_stocks_ind",
        )
    with g4:
        min_group_mcap = st.number_input(
            "Min Group MCap (₹ Cr):",
            min_value=0,
            max_value=500000,
            value=100,
            step=500,
            key="ia_min_group_mcap",
        )
    with g5:
        top_n = st.number_input(
            "Show Top N:",
            min_value=5,
            max_value=100,
            value=25,
            step=5,
            key="ia_show_top_n",
        )

    df_filt = df_raw
    if min_stock_mcap > 0:
        df_filt = df_filt[df_filt["Market Cap (₹ Cr)"] >= min_stock_mcap]
    if min_turnover > 0:
        t30_col = "30D Close×AvgVol (₹ Cr)" if "30D Close×AvgVol (₹ Cr)" in df_filt.columns else "60D Close×AvgVol (₹ Cr)"
        df_filt = df_filt[df_filt[t30_col].fillna(0.0) >= min_turnover]

    if df_filt.empty:
        st.warning("No stocks meet your Min Stock MCap / 30D Turnover thresholds. Lower those thresholds above.")
        return

    st.caption(
        f"🏛️ **Active Institutional Universe:** **{len(df_filt):,}** liquid NSE equities "
        f"(out of {len(df_raw):,} total) across **{df_filt['Sector'].nunique()}** Sectors & "
        f"**{df_filt['Basic Industry'].nunique()}** Basic Industries."
    )

    _sub_labels = [
        "🏭 Industry Graphical View & Rotation Leaderboard",
        "📊 Sector Analysis & Sub-Industry Contribution",
    ]
    _tabs_params = inspect.signature(st.tabs).parameters
    if "on_change" in _tabs_params and "key" in _tabs_params:
        sub_ind, sub_sec = st.tabs(_sub_labels, on_change="rerun", key="ia_sub_tab")
    else:
        sub_ind, sub_sec = st.tabs(_sub_labels)

    # ==========================================================
    # SUB-TAB A: INDUSTRY GRAPHICAL VIEW & ROTATION LEADERBOARD
    # ==========================================================
    if _is_tab_active(sub_ind):
        with sub_ind:
            ic1, ic2, ic3 = st.columns([1.2, 2.0, 1.3])
            with ic1:
                ind_level = st.radio(
                    "Taxonomy Tier:",
                    options=["Basic Industry", "Industry"],
                    horizontal=True,
                    key="ia_ind_level",
                )
            with ic2:
                ind_lens = st.radio(
                    "Analysis Lens:",
                    options=["Near 52W High", "Relative Strength", "Moving Average", "Performance"],
                    horizontal=True,
                    key="ia_ind_lens",
                )
            with ic3:
                if ind_lens == "Near 52W High":
                    ind_52w_cut = st.number_input("% from 52W High <", min_value=1.0, max_value=60.0, value=15.0, step=2.5, key="ia_ind_52w_cut")
                    ind_rs_cut = 80
                    ind_ma_type = "200 SMA"
                    ind_perf_tf = "1 Month"
                elif ind_lens == "Relative Strength":
                    ind_rs_cut = st.number_input("RS Rating Cutoff ≥", min_value=50, max_value=99, value=80, step=5, key="ia_ind_rs_cut")
                    ind_52w_cut = 15.0
                    ind_ma_type = "200 SMA"
                    ind_perf_tf = "1 Month"
                elif ind_lens == "Moving Average":
                    ind_ma_type = st.selectbox("MA Type:", options=["200 SMA", "50 SMA", "20 SMA", "21 EMA"], index=1, key="ia_ind_ma_type")
                    ind_52w_cut = 15.0
                    ind_rs_cut = 80
                    ind_perf_tf = "1 Month"
                else:
                    ind_perf_tf = st.selectbox("Performance Window:", options=["1 Week", "1 Month", "3 Months", "6 Months"], index=1, key="ia_ind_perf_tf")
                    ind_52w_cut = 15.0
                    ind_rs_cut = 80
                    ind_ma_type = "200 SMA"

            ind_rs_col = f"% of stocks with RS ≥ {int(ind_rs_cut)}"
            grp_ind_df = _compute_group_metrics(
                df_filt,
                group_col=ind_level,
                near_52w_pct=ind_52w_cut,
                rs_cutoff=ind_rs_cut,
                ma_choice=ind_ma_type,
                perf_choice=ind_perf_tf,
                min_stocks=int(min_stocks_ind),
                min_group_mcap=float(min_group_mcap),
            )

            if grp_ind_df.empty:
                st.warning(f"No {ind_level} groups pass Min Stocks ≥ {int(min_stocks_ind)} and Group MCap ≥ ₹{int(min_group_mcap)} Cr.")
            else:
                is_signed = False
                if ind_lens == "Near 52W High":
                    metric_col = "Near 52WH %"
                    chart_title = f"Near 52W High — % of stocks within {ind_52w_cut:g}% of 52-week high"
                elif ind_lens == "Relative Strength":
                    metric_col = ind_rs_col
                    chart_title = f"Relative Strength — % of stocks with RS Rating ≥ {int(ind_rs_cut)}"
                elif ind_lens == "Moving Average":
                    _, metric_col, desc_txt = _MA_COL_MAP[ind_ma_type]
                    chart_title = f"{ind_ma_type} — {desc_txt}"
                else:
                    _, metric_col, desc_txt = _PERF_COL_MAP[ind_perf_tf]
                    chart_title = f"{ind_perf_tf} Performance — {desc_txt}"
                    is_signed = True

                view_mode = st.radio(
                    "View Mode:",
                    options=["📊 Graphical Bars (Top N)", "📋 Rotation Leaderboard Table"],
                    horizontal=True,
                    key="ia_ind_view_mode",
                )

                sorted_all_names = grp_ind_df.sort_values(
                    by=[metric_col, "Median RS", "Stocks"],
                    ascending=[False, False, False],
                )[ind_level].tolist()

                norm_lvl = normalize_ticker_key(ind_level)
                sel_ind_key = f"ia_selected_{norm_lvl}"
                picker_key = f"ia_ind_picker_{norm_lvl}"
                last_bar_key = f"ia_last_bar_click_{norm_lvl}"
                last_tbl_key = f"ia_last_tbl_click_{norm_lvl}"

                if st.session_state.get(sel_ind_key) not in sorted_all_names:
                    st.session_state[sel_ind_key] = sorted_all_names[0]
                if st.session_state.get(picker_key) not in sorted_all_names:
                    st.session_state[picker_key] = st.session_state[sel_ind_key]

                if view_mode.startswith("📊"):
                    df_bar = grp_ind_df.sort_values(
                        by=[metric_col, "Median RS", "Stocks"],
                        ascending=[False, False, False],
                    ).head(int(top_n))

                    fig_ind, ordered_bar_labels = _build_horizontal_bar_chart(
                        df_bar,
                        label_col=ind_level,
                        metric_col=metric_col,
                        title_text=chart_title,
                        is_signed=is_signed,
                        highlight_label=st.session_state.get(sel_ind_key),
                    )
                    bar_ev = st.plotly_chart(
                        fig_ind,
                        use_container_width=True,
                        on_select="rerun",
                        selection_mode="points",
                        key=f"ia_ind_bar_{norm_lvl}_{ind_lens}_{metric_col}",
                    )
                    clicked_grp = _extract_clicked_bar_label(bar_ev, ordered_bar_labels)
                    if clicked_grp:
                        if clicked_grp != st.session_state.get(last_bar_key):
                            st.session_state[last_bar_key] = clicked_grp
                            st.session_state[sel_ind_key] = clicked_grp
                            st.session_state[picker_key] = clicked_grp
                            st.rerun()
                    else:
                        st.session_state[last_bar_key] = None

                else:
                    preset_options = [
                        "📊 Active Lens Sort",
                        "🔥 Emerging Thrust (1W/1M + ≥50% > 21E)",
                        "🏆 Stage 2 Powerhouses (RS ≥ 60 & ≥50% > 50S)",
                        "🔄 Fresh Rotation Movers (6M→1M Jump + 1M > 0%)",
                    ]
                    if st.session_state.get("ia_ind_preset") not in preset_options:
                        st.session_state["ia_ind_preset"] = preset_options[0]

                    preset_choice = st.radio(
                        "Leadership Preset:",
                        options=preset_options,
                        horizontal=True,
                        key="ia_ind_preset",
                    )

                    df_tbl = grp_ind_df.copy()
                    if preset_choice.startswith("🔥"):
                        df_tbl = df_tbl[df_tbl["> 21E %"] >= 50.0]
                        df_tbl = df_tbl.sort_values(by=["1M %", "1W %", "Median RS"], ascending=[False, False, False])
                    elif preset_choice.startswith("🏆"):
                        df_tbl = df_tbl[
                            (df_tbl["> 50S %"] >= 50.0)
                            & (df_tbl["Median RS"].fillna(-1.0) >= 60.0)
                        ]
                        df_tbl = df_tbl.sort_values(by=["Median RS", "6M %", ind_rs_col], ascending=[False, False, False])
                    elif preset_choice.startswith("🔄"):
                        df_tbl = df_tbl[
                            (df_tbl["> 21E %"] >= 40.0)
                            & (df_tbl["1M %"].fillna(-999.0) > 0.0)
                        ]
                        df_tbl = df_tbl.sort_values(by=["6M→1M Jump", "1M %", "Median RS"], ascending=[False, False, False])
                    else:
                        df_tbl = df_tbl.sort_values(by=[metric_col, "Median RS", "Stocks"], ascending=[False, False, False])

                    df_tbl = df_tbl.head(int(top_n)).reset_index(drop=True)
                    if df_tbl.empty:
                        st.info("No groups passed this preset's breadth/momentum guardrails right now. Switch to **Active Lens Sort** to view all groups.")
                    else:
                        df_tbl.insert(0, "Rank", range(1, len(df_tbl) + 1))
                        disp_cols = [
                            "Rank", ind_level, "Sector", "Stocks", "Near 52WH %", ind_rs_col,
                            "Median RS", "1W %", "1M %", "3M %", "6M %", "6M→1M Jump",
                            "> 21E %", "> 50S %", "> 200S %", "Group MCap (₹ Cr)", "Top Leader",
                        ]
                        disp_cols = [c for c in disp_cols if c in df_tbl.columns]

                        tbl_ev = st.dataframe(
                            df_tbl[disp_cols],
                            use_container_width=True,
                            hide_index=True,
                            height=440,
                            on_select="rerun",
                            selection_mode="single-row",
                            column_config=get_left_aligned_column_config(disp_cols),
                            key=f"ia_ind_tbl_{norm_lvl}_{preset_choice}",
                        )
                        sel_rows = parse_table_selection_multi(tbl_ev, df_tbl, ind_level)
                        if sel_rows:
                            if sel_rows[0] != st.session_state.get(last_tbl_key):
                                st.session_state[last_tbl_key] = sel_rows[0]
                                st.session_state[sel_ind_key] = sel_rows[0]
                                st.session_state[picker_key] = sel_rows[0]
                                st.rerun()
                        else:
                            st.session_state[last_tbl_key] = None

                    # Dedicated Preset Logic explanation directly below the table
                    _render_preset_logic_box(preset_choice, metric_col, ind_rs_col)

                sel_col, _ = st.columns([2.2, 2.8])
                with sel_col:
                    chosen_group = st.selectbox(
                        f"Active {ind_level} for Group Deep Dive (or click any bar/row above):",
                        options=sorted_all_names,
                        key=picker_key,
                    )
                    st.session_state[sel_ind_key] = chosen_group

                _render_group_deep_dive(df_filt, ind_level, chosen_group, key_prefix=f"ia_ind_{norm_lvl}")

    # ==========================================================
    # SUB-TAB B: SECTOR ANALYSIS & SUB-INDUSTRY CONTRIBUTION
    # ==========================================================
    if _is_tab_active(sub_sec):
        with sub_sec:
            sc1, sc2 = st.columns([2.2, 1.3])
            with sc1:
                sec_lens = st.radio(
                    "Sector Lens:",
                    options=["Near 52W High", "Relative Strength", "Moving Average", "Performance"],
                    horizontal=True,
                    key="ia_sec_lens",
                )
            with sc2:
                if sec_lens == "Near 52W High":
                    sec_52w_cut = st.number_input("% from 52W High <", min_value=1.0, max_value=60.0, value=15.0, step=2.5, key="ia_sec_52w_cut")
                    sec_rs_cut = 80
                    sec_ma_type = "200 SMA"
                    sec_perf_tf = "1 Month"
                elif sec_lens == "Relative Strength":
                    sec_rs_cut = st.number_input("RS Rating Cutoff ≥", min_value=50, max_value=99, value=80, step=5, key="ia_sec_rs_cut")
                    sec_52w_cut = 15.0
                    sec_ma_type = "200 SMA"
                    sec_perf_tf = "1 Month"
                elif sec_lens == "Moving Average":
                    sec_ma_type = st.selectbox("MA Type:", options=["200 SMA", "50 SMA", "20 SMA", "21 EMA"], index=0, key="ia_sec_ma_type")
                    sec_52w_cut = 15.0
                    sec_rs_cut = 80
                    sec_perf_tf = "1 Month"
                else:
                    sec_perf_tf = st.selectbox("Performance Window:", options=["1 Week", "1 Month", "3 Months", "6 Months"], index=1, key="ia_sec_perf_tf")
                    sec_52w_cut = 15.0
                    sec_rs_cut = 80
                    sec_ma_type = "200 SMA"

            sec_rs_col = f"% of stocks with RS ≥ {int(sec_rs_cut)}"
            grp_sec_df = _compute_group_metrics(
                df_filt,
                group_col="Sector",
                near_52w_pct=sec_52w_cut,
                rs_cutoff=sec_rs_cut,
                ma_choice=sec_ma_type,
                perf_choice=sec_perf_tf,
                min_stocks=1,
                min_group_mcap=0.0,
            )

            if grp_sec_df.empty:
                st.warning("No sector data available under the current filters.")
            else:
                sec_is_signed = False
                if sec_lens == "Near 52W High":
                    sec_metric_col = "Near 52WH %"
                    sec_title = f"Sector Near 52W High — % of stocks within {sec_52w_cut:g}% of 52W high"
                elif sec_lens == "Relative Strength":
                    sec_metric_col = sec_rs_col
                    sec_title = f"Sector Relative Strength — % of stocks above RS {int(sec_rs_cut)}"
                elif sec_lens == "Moving Average":
                    _, sec_metric_col, desc_s = _MA_COL_MAP[sec_ma_type]
                    sec_title = f"Sector {sec_ma_type} — {desc_s}"
                else:
                    _, sec_metric_col, desc_s = _PERF_COL_MAP[sec_perf_tf]
                    sec_title = f"Sector {sec_perf_tf} — {desc_s}"
                    sec_is_signed = True

                grp_sec_df = grp_sec_df.sort_values(
                    by=[sec_metric_col, "Median RS", "Stocks"],
                    ascending=[False, False, False],
                ).reset_index(drop=True)

                sec_names = grp_sec_df["Sector"].tolist()
                if st.session_state.get("ia_selected_sector") not in sec_names:
                    st.session_state.ia_selected_sector = sec_names[0]
                if st.session_state.get("ia_sec_picker") not in sec_names:
                    st.session_state.ia_sec_picker = st.session_state.ia_selected_sector

                col_s_left, col_s_right = st.columns([1.25, 1.0])

                with col_s_left:
                    fig_sec, ordered_sec_labels = _build_horizontal_bar_chart(
                        grp_sec_df,
                        label_col="Sector",
                        metric_col=sec_metric_col,
                        title_text=sec_title,
                        is_signed=sec_is_signed,
                        highlight_label=st.session_state.ia_selected_sector,
                        height=max(460, len(grp_sec_df) * 26 + 70),
                    )
                    sec_ev = st.plotly_chart(
                        fig_sec,
                        use_container_width=True,
                        on_select="rerun",
                        selection_mode="points",
                        key=f"ia_sec_bar_{sec_lens}_{sec_metric_col}",
                    )
                    clicked_sec = _extract_clicked_bar_label(sec_ev, ordered_sec_labels)
                    if clicked_sec:
                        if clicked_sec != st.session_state.get("ia_last_sec_bar_click"):
                            st.session_state.ia_last_sec_bar_click = clicked_sec
                            st.session_state.ia_selected_sector = clicked_sec
                            st.session_state.ia_sec_picker = clicked_sec
                            st.rerun()
                    else:
                        st.session_state.ia_last_sec_bar_click = None

                with col_s_right:
                    chosen_sector = st.selectbox(
                        "Inspect Sector (or click any bar on the left):",
                        options=sec_names,
                        key="ia_sec_picker",
                    )
                    st.session_state.ia_selected_sector = chosen_sector

                    df_sec_stocks = df_filt[df_filt["Sector"] == chosen_sector].copy()
                    total_sec_n = max(len(df_sec_stocks), 1)

                    if sec_lens == "Near 52W High":
                        pass_mask = df_sec_stocks["Pct_Below_52WH"].notna() & (df_sec_stocks["Pct_Below_52WH"] <= sec_52w_cut)
                    elif sec_lens == "Relative Strength":
                        pass_mask = pd.to_numeric(df_sec_stocks["RS Rating"], errors="coerce") >= sec_rs_cut
                    elif sec_lens == "Moving Average":
                        ma_bool_col = _MA_COL_MAP[sec_ma_type][0]
                        pass_mask = df_sec_stocks[ma_bool_col].fillna(False)
                    else:
                        p_col = _PERF_COL_MAP[sec_perf_tf][0]
                        pass_mask = df_sec_stocks[p_col].fillna(-999) > 0

                    df_sec_stocks["_passing"] = pass_mask.astype(int)
                    df_sec_stocks["_rs_num"] = pd.to_numeric(df_sec_stocks["RS Rating"], errors="coerce")

                    st.markdown(f"#### 💪 Strong Basic Industries in **{chosen_sector}**")
                    st.caption("`Contribution %` = share of the sector's total stocks driven by passing stocks in each Basic Industry.")

                    df_bi_valid = df_sec_stocks[
                        df_sec_stocks["Basic Industry"].notna()
                        & (df_sec_stocks["Basic Industry"] != "")
                        & (df_sec_stocks["Basic Industry"] != "Unclassified")
                    ]

                    if sec_lens == "Near 52W High":
                        in_grp_col = "Near 52WH %"
                    elif sec_lens == "Relative Strength":
                        in_grp_col = sec_rs_col
                    else:
                        in_grp_col = "Passing %"

                    selected_bi_in_sec = None
                    if not df_bi_valid.empty:
                        bi_df = (
                            df_bi_valid.groupby("Basic Industry", sort=False)
                            .agg(
                                Passing=("_passing", "sum"),
                                Stocks=("name", "size"),
                                Median_RS=("_rs_num", "median"),
                            )
                            .reset_index()
                        )
                        bi_df["Contribution %"] = ((bi_df["Passing"] / total_sec_n) * 100.0).round(1)
                        bi_df[in_grp_col] = ((bi_df["Passing"] / bi_df["Stocks"].clip(lower=1)) * 100.0).round(1)
                        bi_df["Median RS"] = bi_df["Median_RS"].round(0)
                        bi_df = bi_df[["Basic Industry", "Contribution %", "Passing", "Stocks", in_grp_col, "Median RS"]]
                        bi_df = bi_df.sort_values(
                            by=["Contribution %", "Passing", "Median RS"],
                            ascending=[False, False, False],
                        ).reset_index(drop=True)

                        bi_ev = st.dataframe(
                            bi_df,
                            use_container_width=True,
                            hide_index=True,
                            height=250,
                            on_select="rerun",
                            selection_mode="single-row",
                            column_config=get_left_aligned_column_config(bi_df.columns),
                            key=f"ia_sec_bi_tbl_{normalize_ticker_key(chosen_sector)}_{sec_lens}",
                        )
                        sel_bi = parse_table_selection_multi(bi_ev, bi_df, "Basic Industry")
                        if sel_bi:
                            selected_bi_in_sec = sel_bi[0]

                    scope_lbl = selected_bi_in_sec or chosen_sector
                    df_lead = (
                        df_sec_stocks[df_sec_stocks["Basic Industry"] == selected_bi_in_sec]
                        if selected_bi_in_sec
                        else df_sec_stocks
                    )
                    df_lead_pass = df_lead[df_lead["_passing"] == 1].copy()
                    if df_lead_pass.empty:
                        df_lead_pass = df_lead.copy()

                    df_lead_disp = _enrich_constituent_display(df_lead_pass)
                    st.markdown(f"#### ⭐ Leading Stocks — **{scope_lbl}** ({len(df_lead_disp)} Passing)")
                    lead_cols = ["name", "RS Rating", "Close", "Change %", "% Off 52WH", "Perf % 1W", "Perf % 1M", "TV_Link"]
                    lead_cols = [c for c in lead_cols if c in df_lead_disp.columns]

                    lead_ev = st.dataframe(
                        df_lead_disp[lead_cols],
                        use_container_width=True,
                        hide_index=True,
                        height=240,
                        on_select="rerun",
                        selection_mode="single-row",
                        column_config=get_left_aligned_column_config(lead_cols),
                        key=f"ia_sec_lead_tbl_{normalize_ticker_key(scope_lbl)}_{sec_lens}",
                    )
                    sel_lead = parse_table_selection_multi(lead_ev, df_lead_disp, "TV_Symbol")
                    if len(sel_lead) == 1:
                        jump_s = resolve_official_nse_symbol(sel_lead[0])
                        if st.button(f"🔍 Open {jump_s} in Stock Research Tab", type="primary", use_container_width=True, key="ia_sec_jump_lead"):
                            st.session_state._pending_research_sym = jump_s
                            st.session_state._switch_to_research_tab = True
                            st.session_state._research_scroll_top = True
                            st.rerun()

                dive_col = "Basic Industry" if selected_bi_in_sec else "Sector"
                dive_target = selected_bi_in_sec or chosen_sector
                _render_group_deep_dive(df_filt, dive_col, dive_target, key_prefix=f"ia_sec_{normalize_ticker_key(dive_target)}")
