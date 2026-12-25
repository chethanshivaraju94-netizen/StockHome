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
from modules.state import save_watchlists
from modules.styling import (
    get_left_aligned_column_config,
    is_circuit_stock_badge,
)
from modules.chart_grid import render_chart_grid_view
from tabs.search_tab import _render_lightweight_chart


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
    """Aggregates breadth, RS clustering, 52W-high proximity, and 1W/1M/3M/6M returns per group."""
    if df_univ is None or df_univ.empty or group_col not in df_univ.columns:
        return pd.DataFrame()

    df_valid = df_univ[
        df_univ[group_col].notna()
        & (df_univ[group_col].astype(str).str.strip() != "")
        & (df_univ[group_col] != "Unclassified")
    ].copy()

    if df_valid.empty:
        return pd.DataFrame()

    df_valid["_pass_52w"] = df_valid["Pct_Below_52WH"].notna() & (df_valid["Pct_Below_52WH"] <= near_52w_pct)
    df_valid["_pass_rs"] = pd.to_numeric(df_valid["RS Rating"], errors="coerce") >= rs_cutoff

    records = []
    for grp_name, g in df_valid.groupby(group_col, sort=False):
        n_total = len(g)
        grp_mcap = float(g["Market Cap (₹ Cr)"].fillna(0.0).sum())
        if n_total < min_stocks or grp_mcap < min_group_mcap:
            continue

        rs_vals = pd.to_numeric(g["RS Rating"], errors="coerce")
        med_rs = float(rs_vals.median()) if rs_vals.notna().any() else np.nan

        n_52w = int(g["_pass_52w"].sum())
        n_rs = int(g["_pass_rs"].sum())
        n_21e = int(g["Above_21EMA"].sum())
        n_20s = int(g["Above_20SMA"].sum())
        n_50s = int(g["Above_50SMA"].sum())
        n_200s = int(g["Above_200SMA"].sum())

        g_sorted = g.assign(
            _rs_s=rs_vals.fillna(-1),
            _mc_s=g["Market Cap (₹ Cr)"].fillna(-1),
        ).sort_values(by=["_rs_s", "_mc_s"], ascending=[False, False])
        top_r = g_sorted.iloc[0]
        top_rs_txt = int(top_r["RS Rating"]) if pd.notna(top_r["RS Rating"]) else "N/A"
        top_leader = f"{top_r['name']} (RS {top_rs_txt})"

        parent_sector = g["Sector"].mode().iloc[0] if ("Sector" in g.columns and not g["Sector"].mode().empty) else ""

        records.append({
            group_col: grp_name,
            "Sector": parent_sector,
            "Stocks": n_total,
            "Group MCap (₹ Cr)": round(grp_mcap, 0),
            "Near 52WH %": round((n_52w / n_total) * 100.0, 1),
            "_n_52w": n_52w,
            "High RS %": round((n_rs / n_total) * 100.0, 1),
            "_n_rs": n_rs,
            "> 21E %": round((n_21e / n_total) * 100.0, 1),
            "_n_21e": n_21e,
            "> 20S %": round((n_20s / n_total) * 100.0, 1),
            "_n_20s": n_20s,
            "> 50S %": round((n_50s / n_total) * 100.0, 1),
            "_n_50s": n_50s,
            "> 200S %": round((n_200s / n_total) * 100.0, 1),
            "_n_200s": n_200s,
            "Median RS": round(med_rs, 1) if pd.notna(med_rs) else np.nan,
            "1W %": round(float(g["Perf % 1W"].median()), 1) if g["Perf % 1W"].notna().any() else np.nan,
            "1M %": round(float(g["Perf % 1M"].median()), 1) if g["Perf % 1M"].notna().any() else np.nan,
            "3M %": round(float(g["Perf % 3M"].median()), 1) if g["Perf % 3M"].notna().any() else np.nan,
            "6M %": round(float(g["Perf % 6M"].median()), 1) if g["Perf % 6M"].notna().any() else np.nan,
            "Top Leader": top_leader,
        })

    if not records:
        return pd.DataFrame()

    res = pd.DataFrame(records)
    r6 = res["6M %"].rank(ascending=False, method="min")
    r1 = res["1M %"].rank(ascending=False, method="min")
    res["6M→1M Jump"] = (r6 - r1).round().astype("Int64")

    return res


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
    """Formats a constituent DataFrame with Watchlist dots, Circuit badges, and AI Fundamental verdicts."""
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
    df_c["_is_circuit"] = df_c.apply(lambda r: is_circuit_stock_badge(r, nse_bands_map), axis=1)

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

    df_c["name"] = df_c.apply(
        lambda r: (
            f"{r['name']}"
            f"{' 🚨' if r['_is_circuit'] else ''}"
            f"{(' ' + wl_dot_map.get(r['_norm_name'], '')) if wl_dot_map.get(r['_norm_name'], '') else ''}"
        ).strip(),
        axis=1,
    )
    return df_c


def _render_group_deep_dive(df_filtered, group_col, selected_group, key_prefix):
    """Renders the on-the-fly Equal-Weighted Synthetic Chart + Constituent Stocks (Table / Chart View)."""
    if not selected_group:
        return

    df_grp = df_filtered[df_filtered[group_col] == selected_group].copy()
    if df_grp.empty:
        st.info(f"No stocks matched your liquidity filters inside **{selected_group}**.")
        return

    st.markdown("---")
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
    turnover_col = "30D Close×AvgVol (₹ Cr)" if "30D Close×AvgVol (₹ Cr)" in df_grp.columns else "60D Close×AvgVol (₹ Cr)"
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

    # Constituent Stocks Header + Table / Chart View Switch
    ch1, ch2 = st.columns([2.6, 1.2])
    with ch1:
        st.markdown(f"#### 📋 Constituent Stocks in **{selected_group}** (Sorted by RS Rating)")
    with ch2:
        const_view = st.radio(
            "Constituent Display Mode",
            options=["📋 Table View", "📈 Chart View"],
            horizontal=True,
            key=f"{key_prefix}_const_view_mode",
            label_visibility="collapsed",
        )

    df_disp = _enrich_constituent_display(df_grp)

    if const_view == "📈 Chart View":
        render_chart_grid_view(
            df_disp,
            key_prefix=f"{key_prefix}_cg_{normalize_ticker_key(selected_group)[:18]}",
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
        table_cols = [
            "TV_Symbol", "name", "RS Rating", "Fundamental", "Close", "Change %",
            "ADR %", "% Off 52WH", "EPS Q YoY %", "Sales Q YoY %",
            "Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M",
            turnover_col, "Rel Vol", "Market Cap (₹ Cr)", "IPO Date",
            "Basic Industry", "TV_Link", "Screener_Link",
        ]
        table_cols = [c for c in table_cols if c in df_disp.columns]

        ev_const = st.dataframe(
            df_disp[table_cols],
            use_container_width=True,
            hide_index=True,
            height=390,
            on_select="rerun",
            selection_mode="multi-row",
            column_config=get_left_aligned_column_config(table_cols),
            key=f"{key_prefix}_const_tbl_{normalize_ticker_key(selected_group)}",
        )

        sel_syms = parse_table_selection_multi(ev_const, df_disp, "TV_Symbol")
        wl_names = list(st.session_state.watchlists.keys())

        a1, a2, a3, a4 = st.columns([1.4, 1.3, 1.3, 1.8])
        with a1:
            if len(sel_syms) == 1:
                jump_sym = resolve_official_nse_symbol(sel_syms[0])
                if st.button(f"🔍 Research {jump_sym}", type="primary", use_container_width=True, key=f"{key_prefix}_jump_btn"):
                    st.session_state._pending_research_sym = jump_sym
                    st.session_state._switch_to_research_tab = True
                    st.rerun()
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
                all_tv = df_disp["TV_Symbol"].tolist()
                with st.expander(f"📋 Copy All {len(all_tv)} Tickers to TradingView", expanded=False):
                    st.code(", ".join(all_tv), language="text")


def render_industry_analytics_tab():
    st.subheader("🔥 Sector & Industry Analysis (Breadth, Relative Strength & Rotation)")

    overrides_sig = len(st.session_state.get("sector_overrides", {}))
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

    df_filt = df_raw.copy()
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

    sub_ind, sub_sec = st.tabs([
        "🏭 Industry Graphical View & Rotation Leaderboard",
        "📊 Sector Analysis & Sub-Industry Contribution",
    ])

    # ==========================================================
    # SUB-TAB A: INDUSTRY GRAPHICAL VIEW & ROTATION LEADERBOARD
    # ==========================================================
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
                metric_col = "High RS %"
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
                preset_choice = st.radio(
                    "Leadership Preset:",
                    options=[
                        "📊 Active Lens Sort",
                        "🔥 Emerging Thrust (1W/1M + ≥50% > 21E)",
                        "🏆 Stage 2 Powerhouses (Median RS & 6M)",
                        "🔄 Fresh Rotation Movers (6M→1M Jump)",
                    ],
                    horizontal=True,
                    key="ia_ind_preset",
                )

                df_tbl = grp_ind_df.copy()
                if preset_choice.startswith("🔥"):
                    df_tbl = df_tbl[df_tbl["> 21E %"] >= 50.0]
                    df_tbl = df_tbl.sort_values(by=["1M %", "1W %", "Median RS"], ascending=[False, False, False])
                elif preset_choice.startswith("🏆"):
                    df_tbl = df_tbl[df_tbl["> 50S %"] >= 50.0]
                    df_tbl = df_tbl.sort_values(by=["Median RS", "6M %", "High RS %"], ascending=[False, False, False])
                elif preset_choice.startswith("🔄"):
                    df_tbl = df_tbl[df_tbl["> 21E %"] >= 40.0]
                    df_tbl = df_tbl.sort_values(by=["6M→1M Jump", "1M %", "Median RS"], ascending=[False, False, False])
                else:
                    df_tbl = df_tbl.sort_values(by=[metric_col, "Median RS", "Stocks"], ascending=[False, False, False])

                df_tbl = df_tbl.head(int(top_n)).reset_index(drop=True)
                if df_tbl.empty:
                    st.info("No groups passed this preset's breadth floor right now. Switch to **Active Lens Sort** to view all groups.")
                else:
                    df_tbl.insert(0, "Rank", range(1, len(df_tbl) + 1))
                    disp_cols = [
                        "Rank", ind_level, "Sector", "Stocks", "Near 52WH %", "High RS %",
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
                sec_metric_col = "High RS %"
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

                df_sec_stocks["_passing"] = pass_mask

                st.markdown(f"#### 💪 Strong Basic Industries in **{chosen_sector}**")
                st.caption("`Contribution %` = share of the sector's total stocks driven by passing stocks in each Basic Industry.")

                bi_rows = []
                for bi_name, g_bi in df_sec_stocks.groupby("Basic Industry"):
                    if not bi_name or bi_name == "Unclassified":
                        continue
                    n_bi = len(g_bi)
                    n_pass = int(g_bi["_passing"].sum())
                    contrib = round((n_pass / total_sec_n) * 100.0, 1)
                    in_grp_pct = round((n_pass / max(n_bi, 1)) * 100.0, 1)
                    rs_med = pd.to_numeric(g_bi["RS Rating"], errors="coerce").median()
                    bi_rows.append({
                        "Basic Industry": bi_name,
                        "Contribution %": contrib,
                        "Passing": n_pass,
                        "Stocks": n_bi,
                        "Near 52WH %" if sec_lens == "Near 52W High" else "High RS %": in_grp_pct,
                        "Median RS": round(float(rs_med), 0) if pd.notna(rs_med) else np.nan,
                    })

                bi_df = pd.DataFrame(bi_rows)
                selected_bi_in_sec = None
                if not bi_df.empty:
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
                df_lead_pass = df_lead[df_lead["_passing"]].copy()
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
                        st.rerun()

            dive_col = "Basic Industry" if selected_bi_in_sec else "Sector"
            dive_target = selected_bi_in_sec or chosen_sector
            _render_group_deep_dive(df_filt, dive_col, dive_target, key_prefix=f"ia_sec_{normalize_ticker_key(dive_target)}")
