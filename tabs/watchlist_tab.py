import json
import time
import pandas as pd
import streamlit as st
from modules.config import parse_pasted_tickers, parse_table_selection_multi
from modules.data import (
    fetch_watchlist_enrichMENT,
    get_nse_circuit_bands,
    get_nse_rs_rating_map,
    apply_sector_industry_mapping,
    sync_missing_classifications,
    build_screener_url_series,
    resolve_official_nse_symbol,
    normalize_ticker_key,
)
from modules.styling import get_left_aligned_column_config, get_circuit_badge_series
from modules.chart_grid import render_chart_grid_body, prefetch_table_top_charts
from modules.state import save_watchlists
from modules.ai_analyst import (
    show_fundamental_modal,
    run_gemini_fundamental_analysis,
    run_gemini_news_catalyst_scan,
    show_catalyst_modal,
)


_fragment = getattr(st, "fragment", lambda fn: fn)


def _rerun_app():
    """Triggers a full-app rerun even when called from inside a @st.fragment."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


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


def _wl_chart_meta_badge(row):
    """Builds a compact verdict/catalyst badge for Watchlist Chart View cards."""
    parts = []
    f_txt = str(row.get("Fundamental", ""))
    if "PASS" in f_txt:
        parts.append("🟢 PASS")
    elif "WATCHLIST" in f_txt:
        parts.append("🟡 WATCH")
    elif "FAIL" in f_txt:
        parts.append("🔴 FAIL")

    c_txt = str(row.get("Catalyst", ""))
    if "Available" in c_txt:
        parts.append("💎")
    return " ".join(parts)


@_fragment
def _render_watchlist_results_fragment(merged_df, wl_cols, active_wl, wl_names, wsc):
    """
    Isolated @st.fragment for Watchlist Table View <-> Chart View switching, row selection,
    AI Fundamental/Catalyst actions, and Chart View pagination without re-running parent filters.
    """
    # Watchlist Header + Table / Chart View Switch
    wh1, wh2 = st.columns([2.8, 1.2])
    with wh1:
        st.markdown(f"### ⭐ Watchlist: **{active_wl}** ({len(merged_df)} Stocks)")
    with wh2:
        st.write("")
        wl_view_mode = st.radio(
            "Watchlist Display Mode",
            options=["📋 Table View", "📈 Chart View"],
            horizontal=True,
            key=f"wl_view_mode_{normalize_ticker_key(active_wl)}_{wsc}",
            label_visibility="collapsed",
        )

    sel_symbols = []
    if wl_view_mode == "📈 Chart View":
        render_chart_grid_body(
            merged_df,
            key_prefix=f"wl_{normalize_ticker_key(active_wl)}_{wsc}",
            symbol_col="TV_Symbol",
            fallback_symbol_col="_clean_name",
            rs_col="RS Rating",
            chg_col="Change %",
            close_col="Close",
            subtitle_col="Basic Industry",
            meta_badge_fn=_wl_chart_meta_badge,
            default_per_page=8,
            default_cols=2,
            show_watchlist_add=True,
        )
    else:
        # Silently pre-warm Page 1 watchlist stocks + active RS benchmark while viewing Table View
        prefetch_table_top_charts(
            merged_df,
            symbol_col="TV_Symbol",
            fallback_symbol_col="_clean_name",
            default_per_page=8,
        )

        st.caption("💡 **Watchlist Color Legend:** 🔵 Post Breakout Monitor | 🟢 Focus List | 🟡 Weekly Focus | 🟠 Scan Bulk | 🔴 Sold Stocks | 🟣 Custom | 🚨 **Circuit Band / Freeze**")

        wl_table_event = st.dataframe(
            merged_df[wl_cols],
            use_container_width=True,
            hide_index=True,
            height=460,
            on_select="rerun",
            selection_mode="multi-row",
            column_config=get_left_aligned_column_config(wl_cols),
            key=f"wl_manage_table_{wsc}",
        )

        sel_symbols = parse_table_selection_multi(wl_table_event, merged_df, "TV_Symbol")

        st.markdown("---")
        wf_col0, wf_col1, wf_col_cat, wf_col2, wf_col3 = st.columns([1.3, 1.5, 1.5, 1.0, 1.3])
        with wf_col0:
            if len(sel_symbols) == 1:
                jump_sym_wl = resolve_official_nse_symbol(sel_symbols[0])
                if st.button(f"🔍 Research {jump_sym_wl}", type="primary", use_container_width=True, key=f"wl_jump_res_{wsc}"):
                    st.session_state._pending_research_sym = jump_sym_wl
                    st.session_state._switch_to_research_tab = True
                    st.session_state._research_scroll_top = True
                    _rerun_app()
            else:
                st.button("🔍 Research (Select 1)", type="secondary", disabled=True, use_container_width=True, key=f"wl_jump_res_dis_{wsc}")

        with wf_col1:
            if len(sel_symbols) == 1:
                active_sym_wl = sel_symbols[0]
                clean_wl_sym_name = active_sym_wl.split(":")[-1].strip().upper()
                if st.button(f"📖 Fundamental ({clean_wl_sym_name})", type="primary", use_container_width=True, key=f"fund_btn_view_wl_{wsc}"):
                    show_fundamental_modal(active_sym_wl)
            else:
                st.button("📖 Fundamental (Select 1)", type="secondary", disabled=True, use_container_width=True, key=f"fund_btn_view_wl_dis_{wsc}")

        with wf_col_cat:
            if len(sel_symbols) == 1:
                active_sym_wl = sel_symbols[0]
                clean_wl_sym_name = active_sym_wl.split(":")[-1].strip().upper()
                if st.button(f"💎 Catalyst ({clean_wl_sym_name})", type="primary", use_container_width=True, key=f"cat_btn_view_wl_{wsc}"):
                    show_catalyst_modal(active_sym_wl)
            else:
                st.button("💎 Catalyst (Select 1)", type="secondary", disabled=True, use_container_width=True, key=f"cat_btn_view_wl_dis_{wsc}")

        with wf_col2:
            force_reanalyze_wl = st.checkbox(
                "Force Re-Analyze",
                value=False,
                key=f"force_wl_{wsc}",
                help="If checked, AI will re-fetch Screener PDFs even if a report already exists.",
            )
        with wf_col3:
            run_batch_wl = st.button(
                f"⚡ Analyze Batch ({len(sel_symbols)})",
                type="primary",
                use_container_width=True,
                disabled=len(sel_symbols) == 0,
                key=f"fund_btn_run_wl_{wsc}",
            )

        if run_batch_wl and len(sel_symbols) > 0:
            with st.status("🧠 Minervini Fundamental AI Analyst — Active Queue", expanded=True) as status_box_wl:
                p_bar = st.progress(0.0)
                for idx, sym in enumerate(sel_symbols):
                    clean_sym = sym.split(":")[-1].strip().upper()
                    if clean_sym in st.session_state.fundamental_reports and not force_reanalyze_wl:
                        status_box_wl.write(f"⏩ **[{idx + 1}/{len(sel_symbols)}] {clean_sym}:** Report already exists in Database.")
                    else:
                        status_box_wl.write(f"⚙️ **[{idx + 1}/{len(sel_symbols)}] {clean_sym}:** Downloading Screener.in PDFs & Running AI...")
                        run_gemini_fundamental_analysis(clean_sym, st.session_state.fundamental_reports, status_log=status_box_wl)
                    p_bar.progress((idx + 1) / len(sel_symbols))
                status_box_wl.update(label="✅ Batch AI Analysis Complete! Updating Table...", state="complete", expanded=True)
                time.sleep(1.5)
                _rerun_app()

        c_rem, c_clr, c_promo_sel, c_promo_btn = st.columns([1.5, 1.2, 2.0, 1.5])
        with c_rem:
            if st.button(f"🗑️ Remove Selected ({len(sel_symbols)})", type="secondary", use_container_width=True, disabled=len(sel_symbols) == 0):
                for sym in sel_symbols:
                    if sym in st.session_state.watchlists[active_wl]:
                        st.session_state.watchlists[active_wl].remove(sym)
                save_watchlists(st.session_state.watchlists)
                _rerun_app()
        with c_clr:
            if st.button("🧹 Clear Selection", type="secondary", use_container_width=True, disabled=len(sel_symbols) == 0, key="clear_wl_sel_btn"):
                st.session_state.wl_sel_counter += 1
                _rerun_app()
        with c_promo_sel:
            promo_target = st.selectbox(
                "Promote Selected To Target Watchlist:",
                options=([name for name in wl_names if name != active_wl] if len(wl_names) > 1 else wl_names),
                key="promo_target_select",
                label_visibility="collapsed",
            )
        with c_promo_btn:
            if st.button(f"➡️ Promote Selected ({len(sel_symbols)})", type="primary", use_container_width=True, disabled=len(sel_symbols) == 0):
                target_list = st.session_state.watchlists[promo_target]
                cnt = 0
                for sym in sel_symbols:
                    if sym not in target_list:
                        target_list.append(sym)
                        cnt += 1
                save_watchlists(st.session_state.watchlists)
                st.success(f"✅ Promoted {cnt} stocks to **{promo_target}**!")
                _rerun_app()

    if len(sel_symbols) > 0:
        st.markdown("---")
        st.subheader(f"📋 Copy Selected Setups to TradingView ({len(sel_symbols)} Stocks)")
        st.code(", ".join(sel_symbols), language="text")


def render_watchlist_tab():
    st.subheader("⭐ Watchlists Studio (Multi-Watchlist & TV Free-Tier Bridge)")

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
                new_inline_name = st.text_input(
                    "✏️ Rename Selected Watchlist:",
                    value=active_wl,
                    label_visibility="collapsed",
                    placeholder="Rename watchlist...",
                )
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
            pasted_text = st.text_area(
                "Paste Tickers from TradingView (Comma, Space, or Newline separated):",
                placeholder="NSE:RELIANCE, BSE:TCS, ETERNAL, TRENT\nNSE:HAL",
            )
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
            st.download_button(
                label="📥 Download Watchlists (.TXT)",
                data=txt_export_str,
                file_name="my_india_watchlists.txt",
                mime="text/plain",
                use_container_width=True,
            )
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
            with rm_col1:
                move_target_sym = st.selectbox(
                    "Select Ticker to Move:",
                    options=current_symbols,
                    key=f"rapid_mover_sym_{active_wl}",
                    label_visibility="collapsed",
                )
            with rm_col2:
                st.button("🔝 Top", on_click=cb_move_top, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col3:
                st.button("⬆️ Up", on_click=cb_move_up, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col4:
                st.button("⬇️ Down", on_click=cb_move_down, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col5:
                st.button("🔻 Bottom", on_click=cb_move_bottom, args=(active_wl, move_target_sym), use_container_width=True)
            with rm_col6:
                target_rank = st.number_input(
                    "Rank #",
                    min_value=1,
                    max_value=len(current_symbols),
                    value=1,
                    step=1,
                    key=f"rapid_mover_rank_{active_wl}",
                    label_visibility="collapsed",
                )
            with rm_col7:
                st.button("🎯 Jump", type="primary", on_click=cb_jump_rank, args=(active_wl, move_target_sym, target_rank), use_container_width=True)

        with st.spinner(f"📡 Enriching {len(current_symbols)} Tickers with Live Price & ADR%..."):
            enriched_df = fetch_watchlist_enrichMENT(current_symbols)

        bare_names = [s.split(":")[-1].strip().upper() for s in current_symbols]
        ordered_df = pd.DataFrame({
            "TV_Symbol": current_symbols,
            "name": bare_names,
            "_norm_name": [normalize_ticker_key(s) for s in bare_names],
        })

        if not enriched_df.empty:
            enr = enriched_df.copy()
            if "_norm_name" not in enr.columns:
                enr["_norm_name"] = [normalize_ticker_key(x) for x in enr["name"].tolist()]
            enr = enr.drop_duplicates(subset=["_norm_name"], keep="first")
            merged_df = ordered_df.merge(enr, on="_norm_name", how="left", suffixes=("", "_tv"))
        else:
            merged_df = ordered_df.copy()

        # Ensure official 4-tier NSE mapping covers every watchlist symbol (O(1) dict lookup)
        merged_df = apply_sector_industry_mapping(merged_df)

        # Ensure exchange column exists for pattern engine compatibility
        fallback_exchanges = [
            str(s).split(":")[0] if ":" in str(s) else "NSE"
            for s in merged_df["TV_Symbol"].tolist()
        ]
        if "exchange" not in merged_df.columns:
            merged_df["exchange"] = fallback_exchanges
        else:
            merged_df["exchange"] = merged_df["exchange"].fillna(pd.Series(fallback_exchanges, index=merged_df.index))

        na_fill_cols = [
            "Close", "Change %", "EPS Q YoY %", "Sales Q YoY %",
            "Perf % 1W", "Perf % 1M", "Perf % 3M", "Perf % 6M",
            "Market Cap (₹ Cr)", "IPO Date",
        ]
        for col_name in na_fill_cols:
            if col_name in merged_df.columns:
                merged_df[col_name] = merged_df[col_name].fillna("N/A")
            else:
                merged_df[col_name] = "N/A"

        if "ADR_pct" in merged_df.columns:
            merged_df["ADR %"] = merged_df["ADR_pct"].fillna("N/A")
        elif "ADR %" in merged_df.columns:
            merged_df["ADR %"] = merged_df["ADR %"].fillna("N/A")
        else:
            merged_df["ADR %"] = "N/A"

        for cls_col in ("Sector", "Industry", "Basic Industry"):
            if cls_col in merged_df.columns:
                merged_df[cls_col] = merged_df[cls_col].fillna("Unclassified")
            else:
                merged_df[cls_col] = "Unclassified"

        sno_nums = list(range(1, len(merged_df) + 1))
        merged_df["S.No._num"] = sno_nums

        tv_link_syms = (
            merged_df["TV_Symbol_tv"].fillna(merged_df["TV_Symbol"])
            if "TV_Symbol_tv" in merged_df.columns
            else merged_df["TV_Symbol"]
        )
        merged_df["TV_Link"] = "https://www.tradingview.com/chart/?symbol=" + tv_link_syms.astype(str)
        merged_df["Screener_Link"] = build_screener_url_series(merged_df["name"])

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
                bare_s = normalize_ticker_key(s)
                if dot not in wl_dot_map_wl.get(bare_s, ""):
                    wl_dot_map_wl[bare_s] = wl_dot_map_wl.get(bare_s, "") + dot

        merged_df["_clean_name"] = merged_df["name"].astype(str).str.upper()
        wl_dots_list = [wl_dot_map_wl.get(nn, "") for nn in merged_df["_norm_name"].tolist()]
        merged_df["WL_Dots"] = wl_dots_list
        merged_df["S.No."] = [
            f"{n} {d}".strip() if d else str(n)
            for n, d in zip(sno_nums, wl_dots_list)
        ]

        nse_bands_map = get_nse_circuit_bands()
        is_circuit = get_circuit_badge_series(merged_df, nse_bands_map)
        merged_df["_is_circuit_badge"] = is_circuit
        merged_df["name"] = merged_df["name"].where(~is_circuit, merged_df["name"] + " 🚨")

        rs_map = st.session_state.get("rs_rating_map") or get_nse_rs_rating_map()
        st.session_state.rs_rating_map = rs_map
        merged_df["RS Rating"] = (
            merged_df["_clean_name"].map(rs_map)
            .fillna(merged_df["_norm_name"].map(rs_map))
            .astype("Int64")
        )

        # Fundamental Mapping (exact + normalized fallback)
        fund_map_wl = {}
        for k, v in st.session_state.fundamental_reports.items():
            lbl = f"{v.get('verdict')} ({v.get('date', '')})"
            fund_map_wl[str(k).strip().upper()] = lbl
            fund_map_wl.setdefault(normalize_ticker_key(k), lbl)
        merged_df["Fundamental"] = (
            merged_df["_clean_name"].map(fund_map_wl)
            .fillna(merged_df["_norm_name"].map(fund_map_wl))
            .fillna("⚪ Not Analyzed")
        )

        # Catalyst Mapping (exact + normalized fallback)
        cat_vault = st.session_state.get("catalyst_reports", {})
        cat_map_wl = {}
        for k, v in cat_vault.items():
            lbl = f"💎 Available ({v.get('date', '')})"
            cat_map_wl[str(k).strip().upper()] = lbl
            cat_map_wl.setdefault(normalize_ticker_key(k), lbl)
        merged_df["Catalyst"] = (
            merged_df["_clean_name"].map(cat_map_wl)
            .fillna(merged_df["_norm_name"].map(cat_map_wl))
            .fillna("⚪ No Catalyst")
        )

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
                        sync_missing_classifications(
                            wl_unmapped,
                            st.session_state.sector_overrides,
                            max_batch=15,
                            force=False,
                            status_log=wl_sync_box,
                        )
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
                valid_symbols.update([normalize_ticker_key(s) for s in st.session_state.watchlists.get(f_wl, [])])
            merged_df = merged_df[merged_df["_norm_name"].isin(valid_symbols)]

        if exclude_wls:
            exclude_symbols = set()
            wls_to_check = cross_filter_options if "[ALL WATCHLISTS]" in exclude_wls else exclude_wls
            for f_wl in wls_to_check:
                if f_wl in st.session_state.watchlists:
                    exclude_symbols.update([normalize_ticker_key(s) for s in st.session_state.watchlists[f_wl]])
            merged_df = merged_df[~merged_df["_norm_name"].isin(exclude_symbols)]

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
                wl_pat_desc_tri = st.checkbox("🔻 Descending Triangle", value=True, disabled=not wl_en_patterns, key=f"wl_pdt_{wsc}")
            with col_b5:
                wl_pat_sym_tri = st.checkbox("🔷 Symmetrical Triangle", value=True, disabled=not wl_en_patterns, key=f"wl_pst_{wsc}")

            st.caption("⚡ **Action Triggers (Daily Entry Timing — Upper 40% Close + Range < ATR14):**")
            col_t1, col_t2, col_t3, col_t4 = st.columns(4)
            with col_t1:
                wl_pat_inside = st.checkbox("🎯 Inside Bar (NR14 + Vol Dry)", value=False, disabled=not wl_en_patterns, key=f"wl_pin_{wsc}")
            with col_t2:
                wl_pat_ema21 = st.checkbox("⚡ 21 EMA Shakeout", value=False, disabled=not wl_en_patterns, key=f"wl_p21_{wsc}")
            with col_t3:
                wl_pat_ema10 = st.checkbox("🔥 10 EMA Shakeout", value=False, disabled=not wl_en_patterns, key=f"wl_p10_{wsc}")
            with col_t4:
                wl_pat_gap_rev = st.checkbox("🔄 Gap Down Reversal", value=False, disabled=not wl_en_patterns, key=f"wl_pgr_{wsc}")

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
            merged_df = merged_df[merged_df["Basic Industry"].isin(wl_basic_choice)]

        # Pattern Recognition Filter Logic
        if wl_en_patterns and not merged_df.empty and any(wl_pat_config.values()):
            with st.spinner("📐 Reading cached OHLCV data & Running Geometric Engine..."):
                from modules.patterns import run_pattern_engine
                merged_df = run_pattern_engine(merged_df, wl_pat_config, wl_combo_mode)

            if merged_df.empty:
                st.warning("No stocks passed the selected geometric pattern filters. Try turning off pattern screening or selecting different patterns.")

        if wl_en_patterns and "Detected_Pattern" in merged_df.columns:
            wl_cols.insert(6, "Detected_Pattern")

        if sort_by_wl != "Original Watchlist Order" and sort_by_wl in merged_df.columns:
            text_sort_cols = {"Sector", "Industry", "Basic Industry", "IPO Date", "Fundamental", "Catalyst"}
            temp_col = "_temp_sort_col"
            if sort_by_wl in text_sort_cols:
                merged_df[temp_col] = merged_df[sort_by_wl].astype(str)
            else:
                merged_df[temp_col] = pd.to_numeric(merged_df[sort_by_wl], errors="coerce")
            merged_df = merged_df.sort_values(by=temp_col, ascending=sort_asc_wl, na_position="last").drop(columns=[temp_col])

        # Isolated @st.fragment for instant Table View <-> Chart View switching
        _render_watchlist_results_fragment(merged_df, wl_cols, active_wl, wl_names, wsc)

        st.markdown("---")
        sorted_tv_symbols = merged_df["TV_Symbol"].tolist()

        # --- 3. RENDER SORTING ENGINE DIRECTLY UNDER HOT-SWAP HEADER ---
        st.markdown("#### ⚡ 30-Symbol TradingView Hot-Swap Batches")
        st.caption("💡 **Free Tier Bypass Workflow:** In TradingView, press **`Ctrl+A`** → **`Backspace`** → **`Ctrl+V`** in your TV watchlist box to hot-swap 30 stocks at a time!")

        sort_cols_wl = [
            "Original Watchlist Order", "RS Rating", "Sector", "Industry", "Basic Industry",
            "Change %", "ADR %", "Close", "Market Cap (₹ Cr)",
            "EPS Q YoY %", "Sales Q YoY %", "Perf % 1W", "Perf % 1M",
            "Perf % 3M", "Perf % 6M", "IPO Date", "Fundamental", "Catalyst",
        ]

        wl_s1, wl_s2 = st.columns([1.5, 3.5])
        with wl_s1:
            st.selectbox("🔀 Sort Watchlist By (Updates Table, Chart View & Hot-Swap):", options=sort_cols_wl, key=f"wl_sort_{wsc}")
        with wl_s2:
            st.write("")
            st.write("")
            st.checkbox("Ascending", key=f"wl_asc_{wsc}")

        if sorted_tv_symbols:
            batch_size = 30
            batches = [sorted_tv_symbols[i : i + batch_size] for i in range(0, len(sorted_tv_symbols), batch_size)]

            if len(batches) > 1:
                batch_labels = []
                for idx, b_list in enumerate(batches):
                    start_num = idx * batch_size + 1
                    end_num = idx * batch_size + len(b_list)
                    batch_labels.append(f"Batch {idx + 1} ({start_num}–{end_num})")
                selected_wl_batch_label = st.selectbox(
                    "Select 30-Symbol Batch to Copy:",
                    options=batch_labels,
                    key=f"wl_batch_select_{active_wl}_{wsc}",
                )
                selected_wl_idx = batch_labels.index(selected_wl_batch_label)
                st.code(", ".join(batches[selected_wl_idx]), language="text")
            else:
                st.code(", ".join(sorted_tv_symbols), language="text")

            with st.expander("📋 View / Copy All Tickers (Full Unbatched String)", expanded=False):
                st.code(", ".join(sorted_tv_symbols), language="text")
        else:
            st.info("No stocks match the current filter criteria.")
