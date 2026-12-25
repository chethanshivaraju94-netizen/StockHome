import time
import math
import pandas as pd
import plotly.express as px
import streamlit as st
from modules.config import parse_table_selection_multi
from modules.data import (
    fetch_screener_data,
    get_nse_rs_rating_map,
    get_nse_circuit_bands,
    resolve_index_filter_symbols,
    resolve_official_nse_symbol,
    normalize_ticker_key,
    coalesce_columns,
    add_clean_ipo_date_col,
    apply_sector_industry_mapping,
    sync_missing_classifications,
    build_screener_url_series,
    EPS_Q_ALIASES,
    SALES_Q_ALIASES,
)
from modules.styling import get_left_aligned_column_config
from modules.chart_grid import render_chart_grid_view
from modules.ai_analyst import show_fundamental_modal, run_gemini_fundamental_analysis
from modules.state import save_watchlists


def render_screener_tab():
    # 1. Retrieve Sidebar Filters from Session State (NSE Locked)
    exchange_choice = ["NSE"]
    sector_choice = st.session_state.get("f_sectors", [])
    industry_choice = st.session_state.get("f_industries", [])
    basic_industry_choice = st.session_state.get("f_basic_industries", [])
    index_choice = st.session_state.get("f_indices", [])
    index_match_mode = st.session_state.get("f_index_match_mode", "Match ANY (OR)")
    en_mcap = st.session_state.get("f_en_mcap", True)
    min_mcap_cr = st.session_state.get("f_min_mcap", 1000)
    vol_period_days = st.session_state.get("f_vol_period", 60)
    en_vol = st.session_state.get("f_en_vol", True)
    min_vol_cr = st.session_state.get("f_min_vol", 5.0)
    en_ipo = st.session_state.get("f_en_ipo", False)
    ipo_filter_choice = st.session_state.get("f_ipo", "All Stocks (No IPO Filter)")
    en_eps_q = st.session_state.get("f_en_eps_q", False)
    min_eps_q = float(st.session_state.get("f_min_eps_q", 10.0))
    en_sales_q = st.session_state.get("f_en_sales_q", False)
    min_sales_q = float(st.session_state.get("f_min_sales_q", 10.0))
    allow_na_growth = st.session_state.get("f_allow_na_growth", True)
    en_rs_rating = st.session_state.get("f_en_rs_rating", True)
    min_rs_rating = st.session_state.get("f_min_rs_rating", 80)
    en_adr = st.session_state.get("f_en_adr", True)
    min_adr = st.session_state.get("f_min_adr", 2.25)
    en_52l = st.session_state.get("f_en_52l", True)
    min_above_52l = st.session_state.get("f_min_52l", 20)
    en_52h = st.session_state.get("f_en_52h", True)
    max_below_52h = st.session_state.get("f_max_52h", 30)
    en_circuit = st.session_state.get("f_en_circuit", True)
    circuit_choice = st.session_state.get("f_circuit_val", ["2%", "5%", "10%"])
    selected_perf_labels = st.session_state.get("f_perf_labels", ["1 Week", "1 Month", "3 Months", "6 Months"])
    max_results = st.session_state.get("f_max_res", 4000)

    # Construct Dynamic Filters
    ma_filters = []
    for i in range(1, 6):
        en = st.session_state.get(f"ma_{i}_en", False)
        m_type = st.session_state.get(f"ma_{i}_type", "SMA")
        m_len = st.session_state.get(f"ma_{i}_len", 50)
        ma_filters.append({
            "enabled": en, "type": m_type, "length": m_len,
            "col_name": f"{m_type}{m_len}", "label": f"{m_type} {m_len}",
        })

    perf_options = {
        "1 Week": ("Perf.W", "Perf % 1W"), "1 Month": ("Perf.1M", "Perf % 1M"),
        "3 Months": ("Perf.3M", "Perf % 3M"), "6 Months": ("Perf.6M", "Perf % 6M"),
        "YTD": ("Perf.YTD", "Perf % YTD"), "1 Year": ("Perf.Y", "Perf % 1Y"),
    }
    perf_filters = []
    for label, (tv_col, disp_label) in perf_options.items():
        en_p = st.session_state.get(f"en_perf_{tv_col}", False)
        min_val = st.session_state.get(f"val_perf_{tv_col}", 0.0)
        perf_filters.append({
            "enabled": en_p, "label": label, "col_name": tv_col,
            "display_label": disp_label, "min_val": min_val,
        })

    ma_cols_to_fetch = list(set([m["col_name"] for m in ma_filters]))
    tv_vol_col = f"average_volume_{vol_period_days}d_calc"

    effective_min_mcap = min_mcap_cr if en_mcap else 0

    with st.spinner("⚡ Scanning NSE Equities & Applying Active Filters..."):
        rs_map = get_nse_rs_rating_map()
        st.session_state.rs_rating_map = rs_map

        results_df = fetch_screener_data(
            exchange_choice, effective_min_mcap, vol_period_days, ma_cols_to_fetch, max_results
        )
        nse_bands_map = get_nse_circuit_bands()

        allowed_index_syms = None
        index_stats = []
        failed_indices = []
        if index_choice:
            allowed_index_syms, index_stats, failed_indices = resolve_index_filter_symbols(
                index_choice, index_match_mode
            )

        if not results_df.empty:
            results_df = results_df[results_df["exchange"] == "NSE"].copy()
            results_df["RS Rating"] = (
                results_df["name"].astype(str).str.upper().map(rs_map).astype("Int64")
            )

    if results_df.empty:
        st.warning("No stocks matched your criteria. Adjust your sidebar filters or switch to another Preset.")
    else:
        df = results_df.copy()
        if "type" in df.columns:
            df = df[df["type"] == "stock"]
        df = df.drop_duplicates(subset=["name"], keep="first")

        # Apply official 4-tier NSE classification (CSV + Rename Map + Firestore Overrides + .RR REITs)
        df = apply_sector_industry_mapping(df)

        # Universe totals across all 3 official tiers (before user classification filters)
        total_sector_counts = df["Sector"].value_counts()
        total_industry_counts = df["Industry"].value_counts()
        total_basic_counts = df["Basic Industry"].value_counts()

        unmapped_nse_universe = sorted(
            df.loc[df["Sector"] == "Unclassified", "name"]
            .astype(str)
            .str.upper()
            .unique()
            .tolist()
        )

        if sector_choice:
            df = df[df["Sector"].isin(sector_choice)]
        if industry_choice:
            df = df[df["Industry"].isin(industry_choice)]
        if basic_industry_choice:
            df = df[df["Basic Industry"].isin(basic_industry_choice)]

        # Apply live NSE Index constituent filter (Match ANY / Match ALL)
        if index_choice:
            if failed_indices:
                st.warning(
                    f"⚠️ Could not fetch constituents for: **{', '.join(failed_indices)}** "
                    "(TradingView & niftyindices.com unavailable right now)."
                )
            if index_stats:
                joiner = " ∩ " if index_match_mode.startswith("Match ALL") else " ∪ "
                summary_str = joiner.join(
                    f"**{name}** ({cnt} · {src})" for name, cnt, src in index_stats
                )
                st.caption(f"🏛️ **Active Index Filter ({index_match_mode}):** {summary_str}")

            norm_series = df["name"].apply(normalize_ticker_key)
            df = df[norm_series.isin(allowed_index_syms)]

        df["EPS Q YoY %"] = coalesce_columns(df, EPS_Q_ALIASES).round(2)
        df["Sales Q YoY %"] = coalesce_columns(df, SALES_Q_ALIASES).round(2)

        if en_eps_q:
            if allow_na_growth:
                df = df[(df["EPS Q YoY %"] >= min_eps_q) | (df["EPS Q YoY %"].isna())]
            else:
                df = df[df["EPS Q YoY %"] >= min_eps_q]

        if en_sales_q:
            if allow_na_growth:
                df = df[(df["Sales Q YoY %"] >= min_sales_q) | (df["Sales Q YoY %"].isna())]
            else:
                df = df[df["Sales Q YoY %"] >= min_sales_q]

        if en_rs_rating and "RS Rating" in df.columns:
            df = df[pd.to_numeric(df["RS Rating"], errors="coerce") >= min_rs_rating]

        df = add_clean_ipo_date_col(df)

        if en_ipo and ipo_filter_choice != "All Stocks (No IPO Filter)":
            now_dt = pd.Timestamp.now()
            if ipo_filter_choice == "Recent IPO: Past 1 Month":
                df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(months=1)]
            elif ipo_filter_choice == "Recent IPO: Past 3 Months":
                df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(months=3)]
            elif ipo_filter_choice == "Recent IPO: Past 6 Months":
                df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(months=6)]
            elif ipo_filter_choice == "Recent IPO: Past 1 Year":
                df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(years=1)]
            elif ipo_filter_choice == "Recent IPO: Past 2 Years":
                df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(years=2)]
            elif ipo_filter_choice == "Seasoned: Listed > 1 Year Ago":
                df = df[(df["IPO_Date_DT"] < now_dt - pd.DateOffset(years=1)) | (df["IPO Date"] == "N/A")]
            elif ipo_filter_choice == "Seasoned: Listed > 3 Years Ago":
                df = df[(df["IPO_Date_DT"] < now_dt - pd.DateOffset(years=3)) | (df["IPO Date"] == "N/A")]
            elif ipo_filter_choice == "Seasoned: Listed > 5 Years Ago":
                df = df[(df["IPO_Date_DT"] < now_dt - pd.DateOffset(years=5)) | (df["IPO Date"] == "N/A")]

        numeric_cols = [
            "market_cap_basic", "close", "change", "high", "low", "open",
            "volume", tv_vol_col, "ADR", "price_52_week_high", "price_52_week_low",
            "High.1M", "High.3M", "High.6M", "High.All",
        ] + ma_cols_to_fetch
        for c in numeric_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        df["ADR_pct"] = (df["ADR"] / df["close"]) * 100
        if en_adr:
            df = df[df["ADR_pct"] >= min_adr]

        for ma in ma_filters:
            c_name = ma["col_name"]
            if ma["enabled"] and c_name in df.columns:
                df["close"] = pd.to_numeric(df["close"], errors="coerce")
                df[c_name] = pd.to_numeric(df[c_name], errors="coerce")
                df = df[df["close"] > df[c_name]]

        if tv_vol_col in df.columns:
            df["val_traded_inr"] = df["close"] * df[tv_vol_col]
            if en_vol:
                df = df[df["val_traded_inr"] >= (min_vol_cr * 10_000_000)]

        if "price_52_week_low" in df.columns:
            pct_above_low = ((df["close"] - df["price_52_week_low"]) / df["price_52_week_low"]) * 100
            if en_52l:
                df = df[pct_above_low >= min_above_52l]

        if "price_52_week_high" in df.columns:
            pct_below_high = ((df["price_52_week_high"] - df["close"]) / df["price_52_week_high"]) * 100
            if en_52h:
                df = df[pct_below_high <= max_below_52h]

        for pf in perf_filters:
            if pf["enabled"] and pf["col_name"] in df.columns:
                df[pf["col_name"]] = pd.to_numeric(df[pf["col_name"]], errors="coerce")
                df = df[df[pf["col_name"]] >= pf["min_val"]]

        if en_circuit and circuit_choice:
            df["high"] = pd.to_numeric(df["high"], errors="coerce")
            df["low"] = pd.to_numeric(df["low"], errors="coerce")
            df["open"] = pd.to_numeric(df["open"], errors="coerce")
            df["change_abs"] = df["change"].abs()

            is_full_day_freeze = df["high"] == df["low"]
            selected_band_nums = [b.replace("%", "") for b in circuit_choice]

            def is_circuit_hit(row):
                sym = str(row["name"]).strip().upper()
                band_val = nse_bands_map.get(sym, "")
                c_abs = row["change_abs"]
                is_locked = row["high"] == row["low"] or (
                    (row["close"] == row["high"] or row["close"] == row["low"]) and row["high"] != row["open"]
                )
                if band_val in selected_band_nums:
                    return True
                if is_locked:
                    if "2" in selected_band_nums and 1.97 <= c_abs <= 2.00:
                        return True
                    if "5" in selected_band_nums and 4.97 <= c_abs <= 5.00:
                        return True
                    if "10" in selected_band_nums and 9.97 <= c_abs <= 10.00:
                        return True
                return False

            df["_is_circuit_excluded"] = df.apply(is_circuit_hit, axis=1)
            df = df[~df["_is_circuit_excluded"] & ~is_full_day_freeze]
            df = df.drop(columns=["_is_circuit_excluded"])

        # =========================================================
        # 🚀 CUSTOM TRADINGVIEW FILTERS LOGIC (From Sidebar State)
        # =========================================================
        en_price = st.session_state.get("f_en_price_chk", True)
        min_price = st.session_state.get("f_min_price_val", 30.0)
        en_chg = st.session_state.get("f_en_chg_chk", True)
        min_chg_pct = st.session_state.get("f_min_chg_val", 3.0)
        en_avg_vol = st.session_state.get("f_en_avg_vol_chk", True)
        vol_period_days_tv = st.session_state.get("f_vol_period_days_tv", 30)
        min_avg_vol_k = st.session_state.get("f_min_avg_vol_k_val", 200.0)
        en_rel_vol = st.session_state.get("f_en_rel_vol_chk", True)
        min_rel_vol = st.session_state.get("f_min_rel_vol_val", 3.0)

        en_new_high = st.session_state.get("f_en_new_high_chk", False)
        new_high_period = st.session_state.get("f_new_high_period_val", "1 month")

        if en_price:
            df = df[df["close"] >= min_price]
        if en_chg:
            df = df[df["change"] > min_chg_pct]
        if en_avg_vol:
            selected_tv_vol_col = f"average_volume_{vol_period_days_tv}d_calc"
            if selected_tv_vol_col in df.columns:
                df[selected_tv_vol_col] = pd.to_numeric(df[selected_tv_vol_col], errors="coerce")
                df = df[df[selected_tv_vol_col] >= min_avg_vol_k]
        if en_rel_vol and "relative_volume_10d_calc" in df.columns:
            df["relative_volume_10d_calc"] = pd.to_numeric(df["relative_volume_10d_calc"], errors="coerce")
            df = df[df["relative_volume_10d_calc"] > min_rel_vol]

        if en_new_high:
            period_map = {
                "1 month": "High.1M",
                "3 months": "High.3M",
                "6 months": "High.6M",
                "52 weeks": "price_52_week_high",
                "All Time": "High.All",
            }
            high_col = period_map.get(new_high_period)
            if high_col in df.columns and "high" in df.columns:
                df[high_col] = pd.to_numeric(df[high_col], errors="coerce").round(2)
                df["high"] = pd.to_numeric(df["high"], errors="coerce").round(2)
                df = df[df["high"] >= df[high_col]]

        # =========================================================
        # 🔄 SELF-HEALING CLASSIFICATION SYNC BANNER (NEW IPOs / SME)
        # =========================================================
        unmapped_in_pass = (
            sorted(
                df.loc[df["Sector"] == "Unclassified", "name"]
                .astype(str)
                .str.upper()
                .unique()
                .tolist()
            )
            if not df.empty
            else []
        )
        prioritized_missing = list(dict.fromkeys(unmapped_in_pass + unmapped_nse_universe))

        if prioritized_missing:
            with st.expander(
                f"🏛️ NSE Classification Health — {len(unmapped_in_pass)} Unclassified in Scan ({len(unmapped_nse_universe)} in NSE Universe)",
                expanded=(len(unmapped_in_pass) > 0),
            ):
                sc_info, sc_size, sc_chk, sc_btn = st.columns([2.0, 0.85, 0.95, 1.2])
                with sc_info:
                    preview = ", ".join(prioritized_missing[:10])
                    more = f" (+{len(prioritized_missing) - 10} more)" if len(prioritized_missing) > 10 else ""
                    st.caption(
                        f"New IPOs / SME NSE stocks detected: **{preview}{more}**. "
                        "Checkpoints to Firestore every 15 stocks so progress is always saved."
                    )
                with sc_size:
                    sync_batch_choice = st.selectbox(
                        "Batch Size",
                        options=["50", "100", "All", "25"],
                        index=2,
                        key="nse_sync_batch_size",
                        label_visibility="collapsed",
                    )
                with sc_chk:
                    force_retry_sync = st.checkbox(
                        "Force retry failed",
                        value=False,
                        key="force_retry_nse_sync_chk",
                        help="Recheck symbols that previously missed during the 7-day cooldown.",
                    )
                with sc_btn:
                    btn_label = (
                        f"🔄 Sync All ({len(prioritized_missing)})"
                        if sync_batch_choice == "All"
                        else f"🔄 Sync {min(len(prioritized_missing), int(sync_batch_choice))}"
                    )
                    if st.button(
                        btn_label,
                        key="sync_missing_nse_scan_btn",
                        type="primary",
                        use_container_width=True,
                    ):
                        batch_limit = None if sync_batch_choice == "All" else int(sync_batch_choice)
                        with st.status("🔄 Self-Healing Missing NSE Classifications via Screener.in...", expanded=True) as sync_status:
                            p_bar = st.progress(0.0)
                            stats = sync_missing_classifications(
                                prioritized_missing,
                                st.session_state.sector_overrides,
                                max_batch=batch_limit,
                                force=force_retry_sync,
                                status_log=sync_status,
                                progress_bar=p_bar,
                                checkpoint_every=15,
                            )
                            sync_status.update(
                                label=(
                                    f"✅ Sync Complete: {stats['resolved']} resolved, "
                                    f"{stats['missed']} missed, {stats['transient']} temporary errors, "
                                    f"{stats['skipped_cooldown']} on 7d cooldown"
                                ),
                                state="complete",
                            )
                        time.sleep(1.0)
                        st.rerun()

        # =========================================================
        # 📐 QUANTITATIVE PATTERN RECOGNITION ENGINE
        # =========================================================
        st.markdown("---")
        with st.expander("📐 Quantitative Pattern Recognition Engine (Dan Zanger / Minervini)", expanded=False):
            st.markdown("Filter candidates via multi-pivot linear regression, apex convergence, and action trigger timing.")

            c_en, c_mode = st.columns([1, 2])
            with c_en:
                en_patterns = st.checkbox("Enable Pattern Engine", value=st.session_state.get("f_en_patterns", False))
            with c_mode:
                combo_mode = st.selectbox(
                    "Match Logic:",
                    options=["Match ANY Selected Pattern / Trigger", "Require Action Trigger INSIDE a Base"],
                    disabled=not en_patterns,
                    label_visibility="collapsed",
                )

            st.caption("🔹 **Base Structures (The Setup):**")
            col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns(5)
            with col_b1:
                pat_flat = st.checkbox("📐 Flat Base (10+ Bars < 15%)", value=st.session_state.get("f_pat_flat", True), disabled=not en_patterns)
            with col_b2:
                pat_flag = st.checkbox("🚩 Bull Flag / Pennant", value=st.session_state.get("f_pat_flag", True), disabled=not en_patterns)
            with col_b3:
                pat_asc_tri = st.checkbox("📐 Ascending Triangle", value=st.session_state.get("f_pat_asc_tri", True), disabled=not en_patterns)
            with col_b4:
                pat_desc_tri = st.checkbox("🔻 Descending Triangle", value=st.session_state.get("f_pat_desc_tri", False), disabled=not en_patterns)
            with col_b5:
                pat_sym_tri = st.checkbox("🔷 Symmetrical Triangle", value=st.session_state.get("f_pat_sym_tri", True), disabled=not en_patterns)

            st.caption("⚡ **Action Triggers (Daily Entry Timing — Upper 40% Close + Range < ATR14):**")
            col_t1, col_t2, col_t3, col_t4 = st.columns(4)
            with col_t1:
                pat_inside = st.checkbox("🎯 Inside Bar (NR14 + Vol Dry)", value=st.session_state.get("f_pat_inside", True), disabled=not en_patterns)
            with col_t2:
                pat_ema21 = st.checkbox("⚡ 21 EMA Shakeout", value=st.session_state.get("f_pat_ema21", True), disabled=not en_patterns)
            with col_t3:
                pat_ema10 = st.checkbox("🔥 10 EMA Shakeout", value=st.session_state.get("f_pat_ema10", True), disabled=not en_patterns)
            with col_t4:
                pat_gap_rev = st.checkbox("🔄 Gap Down Reversal", value=st.session_state.get("f_pat_gap_rev", True), disabled=not en_patterns)

        pat_config = {
            "flat": pat_flat,
            "flag": pat_flag,
            "asc_tri": pat_asc_tri,
            "desc_tri": pat_desc_tri,
            "sym_tri": pat_sym_tri,
            "inside": pat_inside,
            "ema21": pat_ema21,
            "ema10": pat_ema10,
            "gap_rev": pat_gap_rev,
        }

        if en_patterns and not df.empty and any(pat_config.values()):
            with st.spinner("📐 Reading cached OHLCV data & Running Geometric Engine..."):
                from modules.patterns import run_pattern_engine
                df = run_pattern_engine(df, pat_config, combo_mode)

            if df.empty:
                st.warning("No stocks passed the selected geometric pattern filters. Try turning off pattern screening or selecting different patterns.")

        if not df.empty:
            total_passed = len(df)
            rc = st.session_state.reset_counter

            # =========================================================
            # 📊 3-LEVEL HIERARCHICAL SUMMARY (SECTOR -> INDUSTRY -> BASIC INDUSTRY)
            # =========================================================

            sec_counts = df["Sector"].value_counts().reset_index()
            sec_counts.columns = ["Sector", "Stocks Passed"]
            sec_counts["% Share"] = ((sec_counts["Stocks Passed"] / total_passed) * 100).round(1)
            sec_counts["% of Sector Total"] = sec_counts.apply(
                lambda r: round((r["Stocks Passed"] / max(total_sector_counts.get(r["Sector"], 1), 1)) * 100, 1),
                axis=1,
            )

            active_sectors = []
            sec_table_state = st.session_state.get(f"sec_table_{rc}")
            if sec_table_state and isinstance(sec_table_state, dict):
                rows = [r for r in sec_table_state.get("selection", {}).get("rows", []) if r < len(sec_counts)]
                if rows:
                    active_sectors = sec_counts.iloc[rows]["Sector"].tolist()

            if not active_sectors:
                sec_chart_state = st.session_state.get(f"sec_chart_{rc}")
                if sec_chart_state and isinstance(sec_chart_state, dict):
                    pts = sec_chart_state.get("selection", {}).get("points", [])
                    if pts:
                        extracted = [p.get("label", "") for p in pts if "label" in p]
                        active_sectors = [s for s in extracted if s in sec_counts["Sector"].values]

            df_ind_source = df[df["Sector"].isin(active_sectors)] if active_sectors else df
            ind_total_passed = len(df_ind_source)

            ind_counts = df_ind_source["Industry"].value_counts().reset_index()
            ind_counts.columns = ["Industry", "Stocks Passed"]
            ind_counts["% Share"] = ((ind_counts["Stocks Passed"] / max(ind_total_passed, 1)) * 100).round(1)
            ind_counts["% of Industry Total"] = ind_counts.apply(
                lambda r: round((r["Stocks Passed"] / max(total_industry_counts.get(r["Industry"], 1), 1)) * 100, 1),
                axis=1,
            )

            sec_hash = "_".join(sorted(active_sectors)) if active_sectors else "all"

            active_industries = []
            ind_table_state = st.session_state.get(f"ind_table_{rc}_{sec_hash}")
            if ind_table_state and isinstance(ind_table_state, dict):
                rows = [r for r in ind_table_state.get("selection", {}).get("rows", []) if r < len(ind_counts)]
                if rows:
                    active_industries = ind_counts.iloc[rows]["Industry"].tolist()

            if not active_industries:
                ind_chart_state = st.session_state.get(f"ind_chart_{rc}_{sec_hash}")
                if ind_chart_state and isinstance(ind_chart_state, dict):
                    pts = ind_chart_state.get("selection", {}).get("points", [])
                    if pts:
                        extracted = [p.get("label", "") for p in pts if "label" in p]
                        active_industries = [s for s in extracted if s in ind_counts["Industry"].values]

            df_basic_source = df_ind_source[df_ind_source["Industry"].isin(active_industries)] if active_industries else df_ind_source
            basic_total_passed = len(df_basic_source)

            basic_counts = df_basic_source["Basic Industry"].value_counts().reset_index()
            basic_counts.columns = ["Basic Industry", "Stocks Passed"]
            basic_counts["% Share"] = ((basic_counts["Stocks Passed"] / max(basic_total_passed, 1)) * 100).round(1)
            basic_counts["% of Basic Industry Total"] = basic_counts.apply(
                lambda r: round((r["Stocks Passed"] / max(total_basic_counts.get(r["Basic Industry"], 1), 1)) * 100, 1),
                axis=1,
            )

            ind_hash = "_".join(sorted(active_industries)) if active_industries else "all"
            basic_key_suffix = f"{rc}_{sec_hash}_{ind_hash}"

            active_basic_industries = []
            basic_table_state = st.session_state.get(f"basic_table_{basic_key_suffix}")
            if basic_table_state and isinstance(basic_table_state, dict):
                rows = [r for r in basic_table_state.get("selection", {}).get("rows", []) if r < len(basic_counts)]
                if rows:
                    active_basic_industries = basic_counts.iloc[rows]["Basic Industry"].tolist()

            if not active_basic_industries:
                basic_chart_state = st.session_state.get(f"basic_chart_{basic_key_suffix}")
                if basic_chart_state and isinstance(basic_chart_state, dict):
                    pts = basic_chart_state.get("selection", {}).get("points", [])
                    if pts:
                        extracted = [p.get("label", "") for p in pts if "label" in p]
                        active_basic_industries = [s for s in extracted if s in basic_counts["Basic Industry"].values]

            st.subheader("📊 Scan Summary & Market Rotation (Official NSE 3-Tier)")
            tab_sector_sum, tab_industry_sum, tab_basic_sum = st.tabs([
                f"🛠️ Sector ({len(sec_counts)})",
                f"🏢 Industry ({len(ind_counts)})",
                f"🔬 Basic Industry ({len(basic_counts)})",
            ])

            with tab_sector_sum:
                c_chart1, c_table1 = st.columns([1.1, 1.3])
                with c_chart1:
                    fig_sec = px.pie(sec_counts, names="Sector", values="Stocks Passed", hole=0.55)
                    fig_sec.update_traces(textinfo="percent", textposition="inside")
                    fig_sec.update_layout(
                        annotations=[dict(text=f"<b>Total Stocks:<br>{total_passed}</b>", x=0.5, y=0.5, font_size=16, showarrow=False)],
                        showlegend=False, margin=dict(t=20, b=10, l=20, r=20), height=360,
                    )
                    st.plotly_chart(fig_sec, use_container_width=True, on_select="rerun", selection_mode="points", key=f"sec_chart_{rc}")
                with c_table1:
                    st.dataframe(
                        sec_counts, use_container_width=True, hide_index=True, height=360, on_select="rerun",
                        selection_mode="multi-row", column_config=get_left_aligned_column_config(sec_counts.columns), key=f"sec_table_{rc}",
                    )

            with tab_industry_sum:
                if active_sectors:
                    st.info(f"🏢 **Hierarchical View:** Showing Industries inside **{', '.join(active_sectors)}** ({ind_total_passed} Stocks)")

                c_chart2, c_table2 = st.columns([1.1, 1.3])
                with c_chart2:
                    fig_ind = px.pie(ind_counts, names="Industry", values="Stocks Passed", hole=0.55)
                    fig_ind.update_traces(textinfo="percent", textposition="inside")
                    fig_ind.update_layout(
                        annotations=[dict(text=f"<b>Total Stocks:<br>{ind_total_passed}</b>", x=0.5, y=0.5, font_size=16, showarrow=False)],
                        showlegend=False, margin=dict(t=20, b=10, l=20, r=20), height=360,
                    )
                    st.plotly_chart(fig_ind, use_container_width=True, on_select="rerun", selection_mode="points", key=f"ind_chart_{rc}_{sec_hash}")
                with c_table2:
                    st.dataframe(
                        ind_counts, use_container_width=True, hide_index=True, height=360, on_select="rerun",
                        selection_mode="multi-row", column_config=get_left_aligned_column_config(ind_counts.columns), key=f"ind_table_{rc}_{sec_hash}",
                    )

            with tab_basic_sum:
                if active_sectors or active_industries:
                    scope_parts = []
                    if active_sectors:
                        scope_parts.append(f"Sector: **{', '.join(active_sectors)}**")
                    if active_industries:
                        scope_parts.append(f"Industry: **{', '.join(active_industries)}**")
                    st.info(f"🔬 **Hierarchical View:** Showing Basic Industries inside {' | '.join(scope_parts)} ({basic_total_passed} Stocks)")

                c_chart3, c_table3 = st.columns([1.1, 1.3])
                with c_chart3:
                    fig_basic = px.pie(basic_counts, names="Basic Industry", values="Stocks Passed", hole=0.55)
                    fig_basic.update_traces(textinfo="percent", textposition="inside")
                    fig_basic.update_layout(
                        annotations=[dict(text=f"<b>Total Stocks:<br>{basic_total_passed}</b>", x=0.5, y=0.5, font_size=16, showarrow=False)],
                        showlegend=False, margin=dict(t=20, b=10, l=20, r=20), height=360,
                    )
                    st.plotly_chart(fig_basic, use_container_width=True, on_select="rerun", selection_mode="points", key=f"basic_chart_{basic_key_suffix}")
                with c_table3:
                    st.dataframe(
                        basic_counts, use_container_width=True, hide_index=True, height=360, on_select="rerun",
                        selection_mode="multi-row", column_config=get_left_aligned_column_config(basic_counts.columns), key=f"basic_table_{basic_key_suffix}",
                    )

            st.session_state.active_scan_summary = {
                "total_passed": total_passed,
                "sectors": sec_counts.head(10).to_dict(orient="records"),
                "industries": ind_counts.head(10).to_dict(orient="records"),
                "basic_industries": basic_counts.head(10).to_dict(orient="records"),
            }

            st.markdown("---")
            df_display = df.copy()
            if active_sectors:
                df_display = df_display[df_display["Sector"].isin(active_sectors)]
            if active_industries:
                df_display = df_display[df_display["Industry"].isin(active_industries)]
            if active_basic_industries:
                df_display = df_display[df_display["Basic Industry"].isin(active_basic_industries)]

            if active_sectors or active_industries or active_basic_industries:
                filter_labels = []
                if active_sectors:
                    filter_labels.append(f"**Sector:** {', '.join(active_sectors)}")
                if active_industries:
                    filter_labels.append(f"**Industry:** {', '.join(active_industries)}")
                if active_basic_industries:
                    filter_labels.append(f"**Basic Industry:** {', '.join(active_basic_industries)}")
                col_info, col_reset = st.columns([3, 1])
                with col_info:
                    st.info(f"🔍 **Active Drilldown:** {' | '.join(filter_labels)} ({len(df_display)} Stocks)")
                with col_reset:
                    if st.button("🔄 Reset Scan Results (Show All)", type="primary", use_container_width=True):
                        st.session_state.reset_counter += 1
                        st.rerun()

            df_display["Market Cap (₹ Cr)"] = (df_display["market_cap_basic"] / 10_000_000).round(2)
            vol_display_label = f"{vol_period_days}D Close×AvgVol (₹ Cr)"
            df_display[vol_display_label] = (df_display["val_traded_inr"] / 10_000_000).round(2)
            df_display["Close"] = df_display["close"].round(2)
            df_display["Change %"] = df_display["change"].round(2)
            df_display["ADR %"] = df_display["ADR_pct"].round(2)

            if "relative_volume_10d_calc" in df_display.columns:
                df_display["Rel Vol"] = pd.to_numeric(df_display["relative_volume_10d_calc"], errors="coerce").round(2)
            else:
                df_display["Rel Vol"] = "N/A"

            df_display["TV_Symbol"] = df_display["exchange"] + ":" + df_display["name"]
            df_display["TV_Link"] = "https://www.tradingview.com/chart/?symbol=" + df_display["TV_Symbol"]
            df_display["Screener_Link"] = build_screener_url_series(df_display["name"])

            wl_dot_map = {}
            for wl_name, sym_list in st.session_state.watchlists.items():
                wl_lower = wl_name.lower()
                if "breakout" in wl_lower:
                    dot = "🔵"
                elif "weekly" in wl_lower:
                    dot = "🟡"
                elif "focus" in wl_lower:
                    dot = "🟢"
                elif "bulk" in wl_lower:
                    dot = "🟠"
                elif "sold" in wl_lower:
                    dot = "🔴"
                else:
                    dot = "🟣"

                for s in sym_list:
                    bare_s = s.split(":")[-1].strip().upper()
                    if dot not in wl_dot_map.get(bare_s, ""):
                        wl_dot_map[bare_s] = wl_dot_map.get(bare_s, "") + dot

            df_display["_clean_name"] = df_display["name"].astype(str).str.upper()
            df_display["WL_Dots"] = df_display["_clean_name"].map(wl_dot_map).fillna("")

            df_display["_in_band"] = df_display["_clean_name"].map(nse_bands_map)
            cond1 = df_display["_in_band"].isin(["2", "5", "10"])
            cond2 = ((df_display["high"] == df_display["low"]) & (df_display["high"] > 0) & (df_display["change"].abs() > 1.5))
            df_display["_is_circuit_badge"] = cond1 | cond2
            df_display["name"] = df_display["name"].where(~df_display["_is_circuit_badge"], df_display["name"] + " 🚨")

            def format_v(v_str):
                if v_str == "PASS 🟢": return "🟢 PASS"
                if v_str == "WATCHLIST 🟡": return "🟡 WATCHLIST"
                if v_str == "FAIL 🔴": return "🔴 FAIL"
                return v_str

            fund_badge_map = {k: f"{format_v(v.get('verdict', ''))} ({v.get('date', '')})" for k, v in st.session_state.fundamental_reports.items()}
            df_display["Fundamental"] = df_display["_clean_name"].map(fund_badge_map).fillna("⚪ Not Analyzed")

            canonical_perf_order = ["Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M", "Perf % YTD", "Perf % 1Y"]
            for label, (tv_col, disp_label) in perf_options.items():
                if tv_col in df_display.columns:
                    df_display[disp_label] = pd.to_numeric(df_display[tv_col], errors="coerce").round(2)

            active_perf_labels = [p for p in canonical_perf_order if p in [perf_options[lbl][1] for lbl in selected_perf_labels] and p in df_display.columns]
            active_ma_labels = []
            for ma in ma_filters:
                if ma["enabled"] and ma["col_name"] in df_display.columns:
                    df_display[ma["label"]] = df_display[ma["col_name"]].round(2)
                    active_ma_labels.append(ma["label"])

            table_columns = (
                ["S.No.", "TV_Symbol", "name", "RS Rating", "Fundamental", "Close", "Change %", "ADR %", "EPS Q YoY %", "Sales Q YoY %"]
                + active_perf_labels + active_ma_labels
                + [vol_display_label, "Rel Vol", "Market Cap (₹ Cr)", "IPO Date", "Sector", "Industry", "Basic Industry", "TV_Link", "Screener_Link"]
            )

            if en_patterns and "Detected_Pattern" in df_display.columns:
                table_columns.insert(5, "Detected_Pattern")

            sc = st.session_state.scan_sel_counter
            wl_names = list(st.session_state.watchlists.keys())

            # --- UNIFIED CONTROL BAR DIRECTLY ABOVE RESULTS ---
            col_inc, col_exc = st.columns(2)
            with col_inc:
                cross_filter_wls = st.multiselect(
                    "🔍 Include ONLY stocks present in:",
                    options=wl_names,
                    key=f"scan_filter_inc_{rc}_{sc}",
                )
            with col_exc:
                exclude_wls = st.multiselect(
                    "🚫 Exclude stocks present in:",
                    options=["[ALL WATCHLISTS]"] + wl_names,
                    key=f"scan_filter_exc_{rc}_{sc}",
                )

            sort_options = ["Original Scan Order", "RS Rating", "Change %", "ADR %", "Rel Vol", "Close", "Market Cap (₹ Cr)", "EPS Q YoY %", "Sales Q YoY %"]
            for p_lbl in active_perf_labels:
                if p_lbl not in sort_options:
                    sort_options.insert(1, p_lbl)

            st.write("")
            col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns([1.6, 0.9, 1.0, 1.0, 1.8])
            with col_s1:
                sort_by = st.selectbox("🔀 Sort Results By:", options=sort_options, index=0, key=f"scan_sort_{rc}_{sc}")
            with col_s2:
                st.write("")
                st.write("")
                sort_asc = st.checkbox("Ascending Order", value=False, key=f"scan_asc_{rc}_{sc}")
            with col_s3:
                st.write("")
                st.write("")
                en_top_pct = st.checkbox(
                    "🎯 Top % Only",
                    value=False,
                    key=f"scan_top_pct_en_{rc}_{sc}",
                    help="Filter down to only the top X% of stocks based on your chosen sort.",
                )
            with col_s4:
                top_pct_val = st.number_input(
                    "Top % Limit:",
                    min_value=0.1,
                    max_value=100.0,
                    value=2.0,
                    step=0.5,
                    disabled=not en_top_pct,
                    key=f"scan_top_pct_val_{rc}_{sc}",
                )
            with col_s5:
                cross_metric_exc = st.multiselect(
                    "🚫 Exclude Top % from:",
                    options=active_perf_labels,
                    disabled=not en_top_pct,
                    key=f"scan_cross_metric_exc_{rc}_{sc}",
                    help="Automatically calculates the Top X% of the selected metrics and removes those stocks from your current view to prevent overlap.",
                )

            # Apply Watchlist Cross-Filter (INCLUDE)
            if cross_filter_wls:
                valid_symbols = set()
                for f_wl in cross_filter_wls:
                    valid_symbols.update([s.split(":")[-1].strip().upper() for s in st.session_state.watchlists.get(f_wl, [])])
                df_display = df_display[df_display["_clean_name"].isin(valid_symbols)]

            # Apply Watchlist Cross-Filter (EXCLUDE)
            if exclude_wls:
                exclude_symbols = set()
                wls_to_check = wl_names if "[ALL WATCHLISTS]" in exclude_wls else exclude_wls
                for f_wl in wls_to_check:
                    if f_wl in st.session_state.watchlists:
                        exclude_symbols.update([s.split(":")[-1].strip().upper() for s in st.session_state.watchlists[f_wl]])
                df_display = df_display[~df_display["_clean_name"].isin(exclude_symbols)]

            total_before_slice = len(df_display)

            # Apply Cross-Metric Momentum Exclusions
            if en_top_pct and total_before_slice > 0 and cross_metric_exc:
                num_to_keep = max(1, int(math.ceil(total_before_slice * (top_pct_val / 100.0))))
                cross_exclude_symbols = set()

                for metric in cross_metric_exc:
                    if metric in df_display.columns:
                        temp_top = df_display.sort_values(by=metric, ascending=False, na_position="last").head(num_to_keep)
                        cross_exclude_symbols.update(temp_top["_clean_name"].tolist())

                df_display = df_display[~df_display["_clean_name"].isin(cross_exclude_symbols)]
                if len(cross_exclude_symbols) > 0:
                    st.info(f"🚀 **Momentum Overlap Excluder:** Automatically removed {len(cross_exclude_symbols)} stocks that already appeared in the Top {top_pct_val}% of your selected exclusion metrics.")

            # Apply Primary Sorting
            if sort_by != "Original Scan Order" and sort_by in df_display.columns:
                temp_col = "_temp_sort_col"
                df_display[temp_col] = pd.to_numeric(df_display[sort_by], errors="coerce")
                df_display = df_display.sort_values(by=temp_col, ascending=sort_asc, na_position="last").drop(columns=[temp_col])

            # Apply Top % Slicing
            if en_top_pct and total_before_slice > 0:
                num_to_keep = max(1, int(math.ceil(total_before_slice * (top_pct_val / 100.0))))
                df_display = df_display.head(num_to_keep)
                results_heading = f"📋 Scan Results ({len(df_display)} Fresh Stocks Shown — Top {top_pct_val}% Quota)"
            else:
                results_heading = f"📋 Scan Results ({len(df_display)} Stocks Found)"

            df_display["S.No._num"] = range(1, len(df_display) + 1)
            df_display["S.No."] = df_display.apply(lambda r: f"{r['S.No._num']} {r['WL_Dots']}".strip() if r["WL_Dots"] else str(r["S.No._num"]), axis=1)

            # Results Header + Table / Chart View Switch
            rh1, rh2 = st.columns([2.8, 1.2])
            with rh1:
                st.subheader(results_heading)
            with rh2:
                st.write("")
                scan_view_mode = st.radio(
                    "Display Mode",
                    options=["📋 Table View", "📈 Chart View"],
                    horizontal=True,
                    key=f"scan_view_mode_{rc}_{sc}",
                    label_visibility="collapsed",
                )

            st.caption("💡 **RS Rating:** Full-NSE 1–99 Percentile (de-overlapped IBD 40/20/20/20 quarterly weighting across all active NSE stocks, independent of sidebar filters).")

            selected_rows = []
            if scan_view_mode == "📈 Chart View":
                render_chart_grid_view(
                    df_display,
                    key_prefix=f"scan_{rc}_{sc}",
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
                table_ev_scan = st.dataframe(
                    df_display[table_columns], use_container_width=True, hide_index=True, on_select="rerun",
                    selection_mode="multi-row", column_config=get_left_aligned_column_config(table_columns), key=f"scan_table_{rc}_{sc}",
                )

                selected_rows = parse_table_selection_multi(table_ev_scan, df_display, "TV_Symbol")

                st.markdown("---")
                f_col0, f_col1, f_col2, f_col3 = st.columns([1.3, 1.8, 1.2, 1.5])
                with f_col0:
                    if len(selected_rows) == 1:
                        jump_sym = resolve_official_nse_symbol(selected_rows[0])
                        if st.button(f"🔍 Research {jump_sym}", type="primary", use_container_width=True, key=f"scan_jump_res_{rc}_{sc}"):
                            st.session_state._pending_research_sym = jump_sym
                            st.session_state._switch_to_research_tab = True
                            st.session_state._research_scroll_top = True
                            st.rerun()
                    else:
                        st.button("🔍 Research (Select 1)", disabled=True, use_container_width=True, key=f"scan_jump_res_dis_{rc}_{sc}")
                with f_col1:
                    if len(selected_rows) == 1:
                        active_sym = selected_rows[0]
                        clean_sym_name = active_sym.split(":")[-1].strip().upper()
                        if st.button(f"📖 Saved Report ({clean_sym_name})", type="primary", use_container_width=True, key=f"fund_btn_view_scan_{rc}_{sc}"):
                            show_fundamental_modal(active_sym)
                    else:
                        st.button("📖 Saved Report (Select 1)", type="secondary", disabled=True, use_container_width=True, key=f"fund_btn_view_scan_dis_{rc}_{sc}")
                with f_col2:
                    force_reanalyze_scan = st.checkbox("Force Re-Analyze", value=False, key=f"force_scan_{rc}_{sc}", help="If checked, AI will re-fetch data even if a report already exists.")
                with f_col3:
                    run_batch_scan = st.button(f"⚡ Analyze Selected ({len(selected_rows)})", type="primary", use_container_width=True, disabled=len(selected_rows) == 0, key=f"fund_btn_run_scan_{rc}_{sc}")

                if run_batch_scan and len(selected_rows) > 0:
                    with st.status("🧠 Minervini Fundamental AI Analyst — Active Queue", expanded=True) as status_box:
                        p_bar = st.progress(0.0)
                        for idx, sym in enumerate(selected_rows):
                            clean_sym = sym.split(":")[-1].strip().upper()
                            if clean_sym in st.session_state.fundamental_reports and not force_reanalyze_scan:
                                status_box.write(f"⏩ **[{idx + 1}/{len(selected_rows)}] {clean_sym}:** Report already exists in Database.")
                            else:
                                status_box.write(f"⚙️ **[{idx + 1}/{len(selected_rows)}] {clean_sym}:** Extracting live data & Running AI...")
                                run_gemini_fundamental_analysis(clean_sym, st.session_state.fundamental_reports, status_log=status_box)
                            p_bar.progress((idx + 1) / len(selected_rows))
                        status_box.update(label="✅ Batch AI Analysis Complete! Updating Table...", state="complete", expanded=True)
                        time.sleep(1.5)
                        st.rerun()

                st.markdown("---")
                cw1, cw2, cw3, cw4 = st.columns([1.8, 1.5, 2.0, 0.9])
                with cw1:
                    target_wl = st.selectbox("Select Target Watchlist to Add Setups:", options=wl_names, index=(wl_names.index(st.session_state.active_watchlist_name) if st.session_state.active_watchlist_name in wl_names else 0), key="wl_table_target_select")
                with cw2:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button(f"➕ Add Selected ({len(selected_rows)}) to Watchlist", type="primary", use_container_width=True, disabled=len(selected_rows) == 0):
                        current_list = st.session_state.watchlists[target_wl]
                        added_cnt = 0
                        for sym in selected_rows:
                            if sym not in current_list:
                                current_list.append(sym)
                                added_cnt += 1
                        save_watchlists(st.session_state.watchlists)
                        st.success(f"✅ Successfully added {added_cnt} new stocks to **{target_wl}**!")
                with cw3:
                    st.caption("➕ Create New Watchlist:")
                    with st.form("create_wl_scan_form", clear_on_submit=True):
                        fc1, fc2 = st.columns([1.7, 1.0])
                        with fc1: new_scan_wl = st.text_input("Create New Watchlist", placeholder="e.g., Telecom Breakout", label_visibility="collapsed")
                        with fc2:
                            if st.form_submit_button("➕ Create", use_container_width=True):
                                if new_scan_wl and new_scan_wl not in st.session_state.watchlists:
                                    st.session_state.watchlists[new_scan_wl] = []
                                    st.session_state.active_watchlist_name = new_scan_wl
                                    save_watchlists(st.session_state.watchlists)
                                    st.success(f"Created '{new_scan_wl}'!")
                                    st.rerun()
                with cw4:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.caption("💡 Check rows above to enable actions.")

            st.markdown("---")
            if len(selected_rows) > 0:
                st.subheader(f"📋 Copy Selected Setups to TradingView ({len(selected_rows)} Stocks)")
                st.code(", ".join(selected_rows), language="text")

            filtered_symbols = df_display["TV_Symbol"].tolist()
            st.subheader(f"📋 Copy Filtered Scan Results to TradingView ({len(filtered_symbols)} Stocks)")

            if filtered_symbols:
                batch_size = 30
                batches = [filtered_symbols[i : i + batch_size] for i in range(0, len(filtered_symbols), batch_size)]

                if len(batches) > 1:
                    st.markdown("#### ⚡ 30-Symbol TradingView Hot-Swap Batches")
                    st.caption("💡 **Free Tier Bypass Workflow:** In TradingView, press **`Ctrl+A`** → **`Backspace`** → **`Ctrl+V`** in your TV watchlist box to hot-swap 30 stocks at a time!")
                    batch_labels = []
                    for idx, b_list in enumerate(batches):
                        start_num = idx * batch_size + 1
                        end_num = idx * batch_size + len(b_list)
                        batch_labels.append(f"Batch {idx + 1} ({start_num}–{end_num})")
                    selected_batch_label = st.selectbox("Select 30-Symbol Batch to Copy:", options=batch_labels, key=f"scan_batch_dropdown_{rc}_{sc}")
                    selected_idx = batch_labels.index(selected_batch_label)
                    st.code(", ".join(batches[selected_idx]), language="text")

                with st.expander("📋 View / Copy All Tickers (Full Unbatched String)", expanded=False):
                    tv_watchlist_string = ", ".join(filtered_symbols)
                    st.code(tv_watchlist_string, language="text")

        else:
            st.warning("⚠️ No stocks matched your exact filter combination. Try lowering the Minimum Change %, Relative Volume, or turning off some conditions to expand the results.")
