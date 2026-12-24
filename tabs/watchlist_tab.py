import json
import time
import pandas as pd
import streamlit as st
from modules.config import parse_pasted_tickers, parse_table_selection_multi
from modules.data import (
    fetch_watchlist_enrichMENT,
    get_nse_circuit_bands,
    sync_missing_classifications,
)
from modules.styling import get_left_aligned_column_config, is_circuit_stock_badge
from modules.state import save_watchlists
from modules.ai_analyst import (
    show_fundamental_modal,
    run_gemini_fundamental_analysis,
    run_gemini_news_catalyst_scan,
    show_catalyst_modal,
)


# --- Helper Callbacks for Reordering ---
def cb_move_top(wl_name, sym):
    lst = st.session_state.watchlists.get(wl_name, [])
    if sym in lst:
        lst.remove(sym)
        lst.insert(0, sym)
        save_watchlists(st.session_state.watchlists)


def cb_move_up(wl_name, sym):
    lst = st.session_state.watchlists.get(wl_name, [])
    if sym in lst:
        idx = lst.index(sym)
        if idx > 0:
            lst.pop(idx)
            lst.insert(idx - 1, sym)
            save_watchlists(st.session_state.watchlists)


def cb_move_down(wl_name, sym):
    lst = st.session_state.watchlists.get(wl_name, [])
    if sym in lst:
        idx = lst.index(sym)
        if idx < len(lst) - 1:
            lst.pop(idx)
            lst.insert(idx + 1, sym)
            save_watchlists(st.session_state.watchlists)


def cb_move_bottom(wl_name, sym):
    lst = st.session_state.watchlists.get(wl_name, [])
    if sym in lst:
        lst.remove(sym)
        lst.append(sym)
        save_watchlists(st.session_state.watchlists)


def cb_jump_rank(wl_name, sym, target_rank):
    lst = st.session_state.watchlists.get(wl_name, [])
    if sym in lst:
        lst.remove(sym)
        new_idx = max(0, min(len(lst), target_rank - 1))
        lst.insert(new_idx, sym)
        save_watchlists(st.session_state.watchlists)


def render_watchlist_tab():
    st.subheader("⭐ Multi-Watchlist Studio (Bypasses TV Free Tier 30-Symbol Cap)")

    col_sel, col_new, col_del = st.columns([2.4, 1.8, 0.8])
    with col_sel:
        wl_names = list(st.session_state.watchlists.keys())
        active_wl = st.selectbox(
            "Select Active Watchlist:",
            options=wl_names,
            index=(wl_names.index(st.session_state.active_watchlist_name) if st.session_state.active_watchlist_name in wl_names else 0),
            key="wl_active_selector",
        )
        st.session_state.active_watchlist_name = active_wl

        with st.form("inline_rename_form", clear_on_submit=True):
            r_col1, r_col2 = st.columns([2.6, 1.0])
            with r_col1:
                new_inline_name = st.text_input("✏️ Rename Selected Watchlist:", value=active_wl, label_visibility="collapsed", placeholder="Rename watchlist...")
            with r_col2:
                if st.form_submit_button("✏️ Rename", use_container_width=True):
                    if new_inline_name and new_inline_name != active_wl and new_inline_name not in st.session_state.watchlists:
                        old_name = active_wl
                        st.session_state.watchlists[new_inline_name] = st.session_state.watchlists.pop(old_name)
                        st.session_state.active_watchlist_name = new_inline_name
                        save_watchlists(st.session_state.watchlists)
                        st.success(f"Renamed to '{new_inline_name}'!")
                        st.rerun()

    with col_new:
        with st.form("create_wl_form", clear_on_submit=True):
            new_wl_name = st.text_input("Create New Watchlist:", placeholder="e.g., Sector: Capital Goods Build")
            if st.form_submit_button("➕ Create Watchlist", use_container_width=True):
                if new_wl_name and new_wl_name not in st.session_state.watchlists:
                    st.session_state.watchlists[new_wl_name] = []
                    st.session_state.active_watchlist_name = new_wl_name
                    save_watchlists(st.session_state.watchlists)
                    st.success(f"Created Watchlist: {new_wl_name}")
                    st.rerun()
    with col_del:
        st.markdown("<br>", unsafe_allow_html=True)
        if len(wl_names) > 1:
            if st.button("🗑️ Delete", type="secondary", use_container_width=True):
                del st.session_state.watchlists[active_wl]
                save_watchlists(st.session_state.watchlists)
                st.session_state.active_watchlist_name = list(st.session_state.watchlists.keys())[0]
                st.rerun()

    current_symbols = st.session_state.watchlists[active_wl]

    with st.expander("📥 Import / Paste Tickers & Backup Local Text (.TXT) Library", expanded=False):
        ci1, ci2 = st.columns([2, 1])
        with ci1:
            pasted_text = st.text_area("Paste Tickers from TradingView (Comma, Space, or Newline separated):", placeholder="NSE:RELIANCE, BSE:TCS, ETERNAL, TRENT\nNSE:HAL")
            if st.button("➕ Import Tickers into Current Watchlist", type="primary"):
                parsed_symbols = parse_pasted_tickers(pasted_text)
                current_list = st.session_state.watchlists[active_wl]
                added = 0
                for s in parsed_symbols:
                    if s not in current_list:
                        current_list.append(s)
                        added += 1
                save_watchlists(st.session_state.watchlists)
                st.success(f"✅ Imported {added} symbols into **{active_wl}**!")
                st.rerun()
        with ci2:
            st.markdown("#### 💾 Backup & Restore Disk Library (.TXT)")
            txt_export_str = json.dumps(st.session_state.watchlists, indent=2)
            st.download_button(label="📥 Download Watchlists (.TXT)", data=txt_export_str, file_name="my_india_watchlists.txt", mime="text/plain", use_container_width=True)
            uploaded_file = st.file_uploader("Restore Watchlists (.TXT):", type=["txt", "json"], label_visibility="collapsed")
            if uploaded_file is not None:
                try:
                    loaded_wls = json.load(uploaded_file)
                    if isinstance(loaded_wls, dict):
                        st.session_state.watchlists = loaded_wls
                        st.session_state.active_watchlist_name = list(loaded_wls.keys())[0]
                        save_watchlists(loaded_wls)
                        st.success("✅ Watchlists restored successfully!")
                        st.rerun()
                except Exception:
                    st.error("Invalid file format. Ensure it is a valid backup file.")

    # --- PRE-MARKET CATALYST SCANNER UI ---
    with st.expander("🚀 AI Pre-Market Catalyst Scanner", expanded=False):
        st.markdown(
            "Scan overnight news feeds for tickers in **"
            f"{active_wl}** to identify high-probability breakout catalysts for today's session."
        )
        if st.button("🔍 Scan Overnight Catalysts", type="primary", use_container_width=True, key="scan_news_btn"):
            if not current_symbols:
                st.warning("Watchlist is currently empty.")
            else:
                with st.status("Initializing Catalyst Engine...", expanded=True) as status_box:
                    catalyst_report, raw_news_feed = run_gemini_news_catalyst_scan(current_symbols, status_log=status_box)

                    if catalyst_report:
                        st.markdown("---")
                        st.markdown(catalyst_report)

                        if raw_news_feed:
                            with st.expander("🔎 View Raw News Feed (Audit / Verification)"):
                                st.markdown(raw_news_feed)

    if not current_symbols:
        st.info(f"The watchlist **{active_wl}** is currently empty. Add setups from the Screener tab or paste symbols above!")
    else:
        if len(current_symbols) > 1:
            st.markdown("---")
            st.markdown("#### ⚡ Priority Mover & Rank Jumper")
            rm_col1, rm_col2, rm_col3, rm_col4, rm_col5, rm_col6, rm_col7 = st.columns([2.0, 0.8, 0.8, 0.8, 0.8, 1.1, 0.8])
            with rm_col1: move_target_sym = st.selectbox("Select Ticker to Move:", options=current_symbols, key=f"rapid_mover_sym_{active_wl}", label_visibility="collapsed")
            with rm_col2: st.button("🔝 Top", on_click=cb_move_top, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col3: st.button("⬆️ Up", on_click=cb_move_up, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col4: st.button("⬇️ Down", on_click=cb_move_down, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col5: st.button("🔻 Bottom", on_click=cb_move_bottom, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col6: target_rank = st.number_input("Rank #", min_value=1, max_value=len(current_symbols), value=1, step=1, key=f"rapid_mover_rank_{active_wl}", label_visibility="collapsed")
            with rm_col7: st.button("🎯 Jump", type="primary", on_click=cb_jump_rank, args=(active_wl, move_target_sym, target_rank), use_container_width=True)

        with st.spinner(f"📡 Enriching {len(current_symbols)} Tickers with Live Price & ADR%..."):
            enriched_df = fetch_watchlist_enrichMENT(current_symbols)

        ordered_df = pd.DataFrame({"TV_Symbol": current_symbols, "name": [s.split(":")[-1].strip().upper() for s in current_symbols]})

        if not enriched_df.empty:
            merged_df = ordered_df.merge(enriched_df, on="name", how="left", suffixes=("", "_tv"))
            if "TV_Symbol_tv" in merged_df.columns:
                merged_df["TV_Symbol"] = merged_df["TV_Symbol_tv"].fillna(merged_df["TV_Symbol"])
        else:
            merged_df = ordered_df.copy()
            for col_name in [
                "Close", "Change %", "ADR_pct", "EPS Q YoY %", "Sales Q YoY %",
                "Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M",
                "Market Cap (₹ Cr)", "IPO Date", "Sector", "Industry", "Basic Industry",
            ]:
                merged_df[col_name] = "N/A"

        merged_df["Close"] = merged_df.get("Close", pd.Series()).fillna("N/A")
        merged_df["Change %"] = merged_df.get("Change %", pd.Series()).fillna("N/A")
        merged_df["ADR %"] = merged_df.get("ADR_pct", pd.Series()).fillna("N/A")
        merged_df["EPS Q YoY %"] = merged_df.get("EPS Q YoY %", pd.Series()).fillna("N/A")
        merged_df["Sales Q YoY %"] = merged_df.get("Sales Q YoY %", pd.Series()).fillna("N/A")
        merged_df["Perf % 1W"] = merged_df.get("Perf % 1W", pd.Series()).fillna("N/A")
        merged_df["Perf % 1M"] = merged_df.get("Perf % 1M", pd.Series()).fillna("N/A")
        merged_df["Perf % 3M"] = merged_df.get("Perf % 3M", pd.Series()).fillna("N/A")
        merged_df["Perf % 6M"] = merged_df.get("Perf % 6M", pd.Series()).fillna("N/A")
        merged_df["Market Cap (₹ Cr)"] = merged_df.get("Market Cap (₹ Cr)", pd.Series()).fillna("N/A")
        merged_df["IPO Date"] = merged_df.get("IPO Date", pd.Series()).fillna("N/A")
        merged_df["Sector"] = merged_df.get("Sector", pd.Series()).fillna("Unclassified")
        merged_df["Industry"] = merged_df.get("Industry", pd.Series()).fillna("Unclassified")
        merged_df["Basic Industry"] = merged_df.get("Basic Industry", pd.Series()).fillna("Unclassified")

        merged_df["S.No._num"] = range(1, len(merged_df) + 1)
        merged_df["TV_Link"] = "https://www.tradingview.com/chart/?symbol=" + merged_df["TV_Symbol"]
        merged_df["Screener_Link"] = "https://www.screener.in/company/" + merged_df["name"] + "/consolidated/"

        # --- DEDUPLICATED WL DOT LOGIC ---
        wl_dot_map_wl = {}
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
                if dot not in wl_dot_map_wl.get(bare_s, ""):
                    wl_dot_map_wl[bare_s] = wl_dot_map_wl.get(bare_s, "") + dot

        merged_df["_clean_name"] = merged_df["name"].astype(str).str.upper()
        merged_df["WL_Dots"] = merged_df["_clean_name"].map(wl_dot_map_wl).fillna("")
        merged_df["S.No."] = merged_df.apply(lambda r: f"{r['S.No._num']} {r['WL_Dots']}".strip() if r["WL_Dots"] else str(r["S.No._num"]), axis=1)

        nse_bands_map = get_nse_circuit_bands()
        merged_df["_is_circuit_badge"] = merged_df.apply(lambda r: is_circuit_stock_badge(r, nse_bands_map), axis=1)
        merged_df["name"] = merged_df["name"].where(~merged_df["_is_circuit_badge"], merged_df["name"] + " 🚨")

        rs_map = st.session_state.get("rs_rating_map", {})
        merged_df["RS Rating"] = merged_df["_clean_name"].map(rs_map).fillna("N/A")

        # Fundamental Mapping
        merged_df["Fundamental"] = merged_df["_clean_name"].map(
            {k: f"{v.get('verdict')} ({v.get('date', '')})" for k, v in st.session_state.fundamental_reports.items()}
        ).fillna("⚪ Not Analyzed")

        # Catalyst Mapping
        cat_vault = st.session_state.get("catalyst_reports", {})
        merged_df["Catalyst"] = merged_df["_clean_name"].map(
            {k: f"💎 Available ({v.get('date', '')})" for k, v in cat_vault.items()}
        ).fillna("⚪ No Catalyst")

        wl_cols = [
            "S.No.", "TV_Symbol", "name", "RS Rating", "Fundamental", "Catalyst",
            "Close", "Change %", "ADR %", "EPS Q YoY %", "Sales Q YoY %",
            "Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M",
            "Market Cap (₹ Cr)", "IPO Date", "Sector", "Industry", "Basic Industry",
            "TV_Link", "Screener_Link",
        ]

        wsc = st.session_state.wl_sel_counter

        # Self-healing sync button if any watchlist ticker is Unclassified
        wl_unmapped = sorted(
            merged_df.loc[merged_df["Sector"] == "Unclassified", "_clean_name"].unique().tolist()
        )
        if wl_unmapped:
            wc1, wc2 = st.columns([2.6, 1.4])
            with wc1:
                st.caption(f"🏛️ **{len(wl_unmapped)} Unclassified** watchlist ticker(s): {', '.join(wl_unmapped[:8])}")
            with wc2:
                if st.button(f"🔄 Sync Watchlist Sectors ({len(wl_unmapped)})", key=f"wl_sync_sec_{wsc}", use_container_width=True):
                    with st.status("🔄 Syncing Watchlist NSE Classifications...", expanded=True) as wl_sync_box:
                        sync_missing_classifications(wl_unmapped, st.session_state.sector_overrides, max_batch=15, force=False, status_log=wl_sync_box)
                        wl_sync_box.update(label="✅ Watchlist classifications updated!", state="complete")
                    time.sleep(0.8)
                    st.rerun()

        # --- 1. RENDER FILTER DROPDOWN DIRECTLY ABOVE TABLE ---
        cross_filter_options = [w for w in wl_names if w != active_wl]

        col_inc, col_exc = st.columns(2)
        with col_inc:
            cross_filter_wls = st.multiselect(
                "🔍 Include ONLY stocks present in:",
                options=cross_filter_options,
                key=f"wl_filter_inc_{wsc}",
            )
        with col_exc:
            exclude_wls = st.multiselect(
                "🚫 Exclude stocks present in:",
                options=["[ALL WATCHLISTS]"] + cross_filter_options,
                key=f"wl_filter_exc_{wsc}",
            )

        if cross_filter_wls:
            valid_symbols = set()
            for f_wl in cross_filter_wls:
                valid_symbols.update([s.split(":")[-1].strip().upper() for s in st.session_state.watchlists.get(f_wl, [])])
            merged_df = merged_df[merged_df["_clean_name"].isin(valid_symbols)]

        if exclude_wls:
            exclude_symbols = set()
            wls_to_check = cross_filter_options if "[ALL WATCHLISTS]" in exclude_wls else exclude_wls
            for f_wl in wls_to_check:
                if f_wl in st.session_state.watchlists:
                    exclude_symbols.update([s.split(":")[-1].strip().upper() for s in st.session_state.watchlists[f_wl]])
            merged_df = merged_df[~merged_df["_clean_name"].isin(exclude_symbols)]

        # 3-Tier Cascading Sector -> Industry -> Basic Industry Filters
        col_sec, col_ind, col_basic = st.columns(3)
        with col_sec:
            available_sectors = sorted([s for s in merged_df["Sector"].unique() if pd.notna(s)])
            wl_sector_choice = st.multiselect("🛠️ Filter by Sector:", options=available_sectors, key=f"wl_sec_filt_{wsc}")
        with col_ind:
            filtered_for_ind = merged_df[merged_df["Sector"].isin(wl_sector_choice)] if wl_sector_choice else merged_df
            available_industries = sorted([i for i in filtered_for_ind["Industry"].unique() if pd.notna(i)])
            wl_industry_choice = st.multiselect("🏢 Filter by Industry:", options=available_industries, key=f"wl_ind_filt_{wsc}")
        with col_basic:
            filtered_for_basic = filtered_for_ind[filtered_for_ind["Industry"].isin(wl_industry_choice)] if wl_industry_choice else filtered_for_ind
            available_basic = sorted([b for b in filtered_for_basic["Basic Industry"].unique() if pd.notna(b)])
            wl_basic_choice = st.multiselect("🔬 Filter by Basic Industry:", options=available_basic, key=f"wl_basic_filt_{wsc}")

        # --- PATTERN RECOGNITION ENGINE FOR WATCHLIST ---
        st.markdown("---")
        with st.expander("📐 Quantitative Pattern Recognition Engine (Dan Zanger / Minervini)", expanded=False):
            st.markdown("Filter candidates via multi-pivot linear regression, apex convergence, and action trigger timing.")

            c_en, c_mode = st.columns([1, 2])
            with c_en:
                wl_en_patterns = st.checkbox("Enable Pattern Engine", value=False, key=f"wl_pat_en_{wsc}")
            with c_mode:
                wl_combo_mode = st.selectbox(
                    "Match Logic:",
                    options=["Match ANY Selected Pattern / Trigger", "Require Action Trigger INSIDE a Base"],
                    disabled=not wl_en_patterns,
                    label_visibility="collapsed",
                    key=f"wl_pat_mode_{wsc}",
                )

            st.caption("🔹 **Base Structures (The Setup):**")
            col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns(5)
            with col_b1:
                wl_pat_flat = st.checkbox("📐 Flat Base (10+ Bars < 15%)", value=True, disabled=not wl_en_patterns, key=f"wl_pf_{wsc}")
            with col_b2:
                wl_pat_flag = st.checkbox("🚩 Bull Flag / Pennant", value=True, disabled=not wl_en_patterns, key=f"wl_pfl_{wsc}")
            with col_b3:
                wl_pat_asc_tri = st.checkbox("📐 Ascending Triangle", value=True, disabled=not wl_en_patterns, key=f"wl_pat_{wsc}")
            with col_b4:
                wl_pat_desc_tri = st.checkbox("🔻 Descending Triangle", value=False, disabled=not wl_en_patterns, key=f"wl_pdt_{wsc}")
            with col_b5:
                wl_pat_sym_tri = st.checkbox("🔷 Symmetrical Triangle", value=True, disabled=not wl_en_patterns, key=f"wl_pst_{wsc}")

            st.caption("⚡ **Action Triggers (Daily Entry Timing — Upper 40% Close + Range < ATR14):**")
            col_t1, col_t2, col_t3, col_t4 = st.columns(4)
            with col_t1:
                wl_pat_inside = st.checkbox("🎯 Inside Bar (NR14 + Vol Dry)", value=True, disabled=not wl_en_patterns, key=f"wl_pin_{wsc}")
            with col_t2:
                wl_pat_ema21 = st.checkbox("⚡ 21 EMA Shakeout", value=True, disabled=not wl_en_patterns, key=f"wl_p21_{wsc}")
            with col_t3:
                wl_pat_ema10 = st.checkbox("🔥 10 EMA Shakeout", value=True, disabled=not wl_en_patterns, key=f"wl_p10_{wsc}")
            with col_t4:
                wl_pat_gap_rev = st.checkbox("🔄 Gap Down Reversal", value=True, disabled=not wl_en_patterns, key=f"wl_pgr_{wsc}")

        wl_pat_config = {
            "flat": wl_pat_flat,
            "flag": wl_pat_flag,
            "asc_tri": wl_pat_asc_tri,
            "desc_tri": wl_pat_desc_tri,
            "sym_tri": wl_pat_sym_tri,
            "inside": wl_pat_inside,
            "ema21": wl_pat_ema21,
            "ema10": wl_pat_ema10,
            "gap_rev": wl_pat_gap_rev,
        }

        # --- 2. APPLY FILTER & SORTING ---
        sort_by_wl = st.session_state.get(f"wl_sort_{wsc}", "Original Watchlist Order")
        sort_asc_wl = st.session_state.get(f"wl_asc_{wsc}", False)

        if wl_sector_choice:
            merged_df = merged_df[merged_df["Sector"].isin(wl_sector_choice)]
        if wl_industry_choice:
            merged_df = merged_df[merged_df["Industry"].isin(wl_industry_choice)]
        if wl_basic_choice:
            merged_df = merged_df[merged_df["Basic Industry"].isin(wl_basic_choice
