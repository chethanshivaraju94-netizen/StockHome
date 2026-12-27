import copy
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
    fetch_screener_data,
    get_nse_circuit_bands,
    resolve_official_nse_symbol,
    resolve_index_filter_symbols,
    normalize_ticker_key,
    coalesce_columns,
    add_clean_ipo_date_col,
    EPS_Q_ALIASES,
    SALES_Q_ALIASES,
)
from modules.state import (
    DEFAULT_CHART_SETTINGS,
    save_chart_settings,
    save_watchlists,
    get_overrides_signature,
)
from modules.styling import (
    get_left_aligned_column_config,
    get_circuit_badge_series,
    get_circuit_exclude_mask,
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

_IPO_OPTIONS = [
    "All Stocks (No IPO Filter)",
    "Recent IPO: Past 1 Month",
    "Recent IPO: Past 3 Months",
    "Recent IPO: Past 6 Months",
    "Recent IPO: Past 1 Year",
    "Recent IPO: Past 2 Years",
    "Seasoned: Listed > 1 Year Ago",
    "Seasoned: Listed > 3 Years Ago",
    "Seasoned: Listed > 5 Years Ago",
]

_PERF_FILTER_SPECS = [
    ("1 Week", "Perf.W", "Perf % 1W"),
    ("1 Month", "Perf.1M", "Perf % 1M"),
    ("3 Months", "Perf.3M", "Perf % 3M"),
    ("6 Months", "Perf.6M", "Perf % 6M"),
    ("YTD", "Perf.YTD", "Perf % YTD"),
    ("1 Year", "Perf.Y", "Perf % 1Y"),
]

_DEFAULT_IA_MA_CONFIGS = [
    {"en": False, "type": "EMA", "len": 21},
    {"en": False, "type": "SMA", "len": 50},
    {"en": False, "type": "SMA", "len": 200},
    {"en": False, "type": "EMA", "len": 10},
    {"en": False, "type": "SMA", "len": 150},
]

DEFAULT_IA_DEEP_DIVE_FILTERS = {
    "indices": [],
    "index_match_mode": "Match ANY (OR)",
    "en_mcap": False,
    "min_mcap_cr": 1000,
    "en_vol": False,
    "vol_period_days": 60,
    "min_vol_cr": 5.0,
    "en_ipo": False,
    "ipo_filter": "All Stocks (No IPO Filter)",
    "en_eps_q": False,
    "min_eps_q": 15.0,
    "en_sales_q": False,
    "min_sales_q": 10.0,
    "allow_na_growth": True,
    "en_rs_rating": False,
    "min_rs_rating": 80,
    "en_adr": False,
    "min_adr": 2.5,
    "en_52l": False,
    "min_above_52l": 20,
    "en_52h": False,
    "max_below_52h": 25,
    "en_circuit": False,
    "circuit_val": ["2%", "5%", "10%"],
    "ma_configs": _DEFAULT_IA_MA_CONFIGS,
    "perf_configs": {
        tv_c: {"en": False, "val": 0.0} for _, tv_c, _ in _PERF_FILTER_SPECS
    },
    "f_en_price_chk": False,
    "f_min_price_val": 30.0,
    "f_en_chg_chk": False,
    "f_min_chg_val": 3.0,
    "f_en_avg_vol_chk": False,
    "f_vol_period_days_tv": 30,
    "f_min_avg_vol_k_val": 200.0,
    "f_en_rel_vol_chk": False,
    "f_min_rel_vol_val": 3.0,
    "f_en_new_high_chk": False,
    "f_new_high_period_val": "1 month",
    "inc_wls": [],
    "exc_wls": [],
}


def _get_available_nse_indices():
    """Safely discovers the configured NSE index list without hardcoding private constant names."""
    import modules.data as _md
    import modules.config as _mc

    for mod in (_md, _mc):
        for attr in ("NSE_INDICES_MAP", "NSE_INDEX_MAP", "NSE_INDICES", "INDEX_MAP", "NSE_INDEX_LIST"):
            obj = getattr(mod, attr, None)
            if isinstance(obj, dict) and obj:
                return list(obj.keys())
            if isinstance(obj, (list, tuple)) and obj:
                return list(obj)
    return []


def _get_saved_ia_filters():
    """Returns persisted Group Deep Dive filters from chart_settings (survives F5 & cross-device sync)."""
    base = copy.deepcopy(DEFAULT_IA_DEEP_DIVE_FILTERS)
    cs = st.session_state.get("chart_settings")
    saved = cs.get("ia_deep_dive_filters") if isinstance(cs, dict) else None
    if isinstance(saved, dict):
        for k, v in saved.items():
            if k == "ma_configs" and isinstance(v, list) and len(v) == 5:
                base["ma_configs"] = copy.deepcopy(v)
            elif k == "perf_configs" and isinstance(v, dict):
                merged_p = copy.deepcopy(base["perf_configs"])
                for pk, pv in v.items():
                    if pk in merged_p and isinstance(pv, dict):
                        merged_p[pk] = {"en": bool(pv.get("en", False)), "val": float(pv.get("val", 0.0))}
                base["perf_configs"] = merged_p
            elif k in base:
                base[k] = copy.deepcopy(v)
    return base


def _persist_ia_filters(new_cfg):
    """Saves Group Deep Dive filters into chart_settings (Firestore + local) so refresh remembers them."""
    if "chart_settings" not in st.session_state or not isinstance(st.session_state.chart_settings, dict):
        st.session_state.chart_settings = dict(DEFAULT_CHART_SETTINGS)
    st.session_state.chart_settings["ia_deep_dive_filters"] = copy.deepcopy(new_cfg)
    save_chart_settings(st.session_state.chart_settings)


def _preset_to_ia_filter_cfg(preset_dict):
    """Maps a saved Screener preset into Group Deep Dive filters (excluding Sector/Industry)."""
    cfg = copy.deepcopy(DEFAULT_IA_DEEP_DIVE_FILTERS)
    if not isinstance(preset_dict, dict):
        return cfg

    cfg["indices"] = list(preset_dict.get("indices") or [])
    cfg["index_match_mode"] = preset_dict.get("index_match_mode", "Match ANY (OR)")
    cfg["en_mcap"] = bool(preset_dict.get("en_mcap", preset_dict.get("min_mcap_cr", 0) > 0))
    cfg["min_mcap_cr"] = int(preset_dict.get("min_mcap_cr", 1000))
    cfg["en_vol"] = bool(preset_dict.get("en_vol", preset_dict.get("min_vol_cr", 0) > 0))
    cfg["vol_period_days"] = int(preset_dict.get("vol_period_days", 60))
    cfg["min_vol_cr"] = float(preset_dict.get("min_vol_cr", 5.0))
    cfg["en_ipo"] = bool(preset_dict.get("en_ipo", False))
    ipo_v = preset_dict.get("ipo_filter", "All Stocks (No IPO Filter)")
    cfg["ipo_filter"] = ipo_v if ipo_v in _IPO_OPTIONS else "All Stocks (No IPO Filter)"
    cfg["en_eps_q"] = bool(preset_dict.get("en_eps_q", False))
    cfg["min_eps_q"] = float(preset_dict.get("min_eps_q", 15.0))
    cfg["en_sales_q"] = bool(preset_dict.get("en_sales_q", False))
    cfg["min_sales_q"] = float(preset_dict.get("min_sales_q", 10.0))
    cfg["allow_na_growth"] = bool(preset_dict.get("allow_na_growth", True))
    cfg["en_rs_rating"] = bool(preset_dict.get("en_rs_rating", False))
    cfg["min_rs_rating"] = int(preset_dict.get("min_rs_rating", 80))
    cfg["en_adr"] = bool(preset_dict.get("en_adr", False))
    cfg["min_adr"] = float(preset_dict.get("min_adr", 2.5))
    cfg["en_52l"] = bool(preset_dict.get("en_above_52l", preset_dict.get("en_52l", False)))
    cfg["min_above_52l"] = int(preset_dict.get("min_above_52l", 20))
    cfg["en_52h"] = bool(preset_dict.get("en_below_52h", preset_dict.get("en_52h", False)))
    cfg["max_below_52h"] = int(preset_dict.get("max_below_52h", 25))
    cfg["en_circuit"] = bool(preset_dict.get("en_circuit", False))
    cfg["circuit_val"] = list(preset_dict.get("circuit_val") or ["2%", "5%", "10%"])

    p_mas = preset_dict.get("ma_configs")
    if isinstance(p_mas, list) and len(p_mas) >= 5:
        cfg["ma_configs"] = [
            {
                "en": bool(p_mas[i].get("en", False)),
                "type": p_mas[i].get("type", "SMA"),
                "len": int(p_mas[i].get("len", 50)),
            }
            for i in range(5)
        ]

    p_perfs = preset_dict.get("perf_configs")
    if isinstance(p_perfs, dict):
        for _, tv_c, _ in _PERF_FILTER_SPECS:
            if tv_c in p_perfs and isinstance(p_perfs[tv_c], dict):
                cfg["perf_configs"][tv_c] = {
                    "en": bool(p_perfs[tv_c].get("en", False)),
                    "val": float(p_perfs[tv_c].get("val", 0.0)),
                }

    cfg["f_en_price_chk"] = bool(preset_dict.get("f_en_price_chk", False))
    cfg["f_min_price_val"] = float(preset_dict.get("f_min_price_val", 30.0))
    cfg["f_en_chg_chk"] = bool(preset_dict.get("f_en_chg_chk", False))
    cfg["f_min_chg_val"] = float(preset_dict.get("f_min_chg_val", 3.0))
    cfg["f_en_avg_vol_chk"] = bool(preset_dict.get("f_en_avg_vol_chk", False))
    cfg["f_vol_period_days_tv"] = int(preset_dict.get("f_vol_period_days_tv", 30))
    cfg["f_min_avg_vol_k_val"] = float(preset_dict.get("f_min_avg_vol_k_val", 200.0))
    cfg["f_en_rel_vol_chk"] = bool(preset_dict.get("f_en_rel_vol_chk", False))
    cfg["f_min_rel_vol_val"] = float(preset_dict.get("f_min_rel_vol_val", 3.0))
    cfg["f_en_new_high_chk"] = bool(preset_dict.get("f_en_new_high_chk", False))
    cfg["f_new_high_period_val"] = preset_dict.get("f_new_high_period_val", "1 month")
    return cfg


def _seed_ia_dialog_keys(cfg):
    """Seeds all dialog widget keys from a filter config dict (legal before dialog render or in on_click)."""
    st.session_state["ia_df_indices"] = list(cfg.get("indices") or [])
    st.session_state["ia_df_idx_mode"] = cfg.get("index_match_mode", "Match ANY (OR)")
    st.session_state["ia_df_en_mcap"] = bool(cfg.get("en_mcap", False))
    st.session_state["ia_df_min_mcap"] = int(cfg.get("min_mcap_cr", 1000))
    st.session_state["ia_df_en_vol"] = bool(cfg.get("en_vol", False))
    vp = int(cfg.get("vol_period_days", 60))
    st.session_state["ia_df_vol_days"] = vp if vp in (10, 30, 60, 90) else 60
    st.session_state["ia_df_min_vol"] = float(cfg.get("min_vol_cr", 5.0))
    st.session_state["ia_df_en_ipo"] = bool(cfg.get("en_ipo", False))
    ipo_v = cfg.get("ipo_filter", "All Stocks (No IPO Filter)")
    st.session_state["ia_df_ipo"] = ipo_v if ipo_v in _IPO_OPTIONS else "All Stocks (No IPO Filter)"

    st.session_state["ia_df_en_eps_q"] = bool(cfg.get("en_eps_q", False))
    st.session_state["ia_df_min_eps_q"] = float(cfg.get("min_eps_q", 15.0))
    st.session_state["ia_df_en_sales_q"] = bool(cfg.get("en_sales_q", False))
    st.session_state["ia_df_min_sales_q"] = float(cfg.get("min_sales_q", 10.0))
    st.session_state["ia_df_allow_na"] = bool(cfg.get("allow_na_growth", True))
    st.session_state["ia_df_en_rs"] = bool(cfg.get("en_rs_rating", False))
    st.session_state["ia_df_min_rs"] = int(cfg.get("min_rs_rating", 80))

    st.session_state["ia_df_en_adr"] = bool(cfg.get("en_adr", False))
    st.session_state["ia_df_min_adr"] = float(cfg.get("min_adr", 2.5))
    st.session_state["ia_df_en_52l"] = bool(cfg.get("en_52l", False))
    st.session_state["ia_df_min_52l"] = int(cfg.get("min_above_52l", 20))
    st.session_state["ia_df_en_52h"] = bool(cfg.get("en_52h", False))
    st.session_state["ia_df_max_52h"] = int(cfg.get("max_below_52h", 25))
    st.session_state["ia_df_en_circ"] = bool(cfg.get("en_circuit", False))
    st.session_state["ia_df_circ_val"] = list(cfg.get("circuit_val") or ["2%", "5%", "10%"])

    mas = cfg.get("ma_configs") or _DEFAULT_IA_MA_CONFIGS
    for i in range(5):
        m = mas[i] if i < len(mas) else _DEFAULT_IA_MA_CONFIGS[i]
        st.session_state[f"ia_df_ma{i}_en"] = bool(m.get("en", False))
        st.session_state[f"ia_df_ma{i}_type"] = m.get("type", "SMA") if m.get("type") in ("EMA", "SMA") else "SMA"
        st.session_state[f"ia_df_ma{i}_len"] = int(m.get("len", 50))

    perfs = cfg.get("perf_configs") or {}
    for _, tv_c, _ in _PERF_FILTER_SPECS:
        pc = perfs.get(tv_c, {})
        st.session_state[f"ia_df_perf_en_{tv_c}"] = bool(pc.get("en", False))
        st.session_state[f"ia_df_perf_val_{tv_c}"] = float(pc.get("val", 0.0))

    st.session_state["ia_df_en_price"] = bool(cfg.get("f_en_price_chk", False))
    st.session_state["ia_df_min_price"] = float(cfg.get("f_min_price_val", 30.0))
    st.session_state["ia_df_en_chg"] = bool(cfg.get("f_en_chg_chk", False))
    st.session_state["ia_df_min_chg"] = float(cfg.get("f_min_chg_val", 3.0))
    st.session_state["ia_df_en_avgv"] = bool(cfg.get("f_en_avg_vol_chk", False))
    tv_vd = int(cfg.get("f_vol_period_days_tv", 30))
    st.session_state["ia_df_avgv_days"] = tv_vd if tv_vd in (10, 30, 60, 90) else 30
    st.session_state["ia_df_min_avgv"] = float(cfg.get("f_min_avg_vol_k_val", 200.0))
    st.session_state["ia_df_en_relv"] = bool(cfg.get("f_en_rel_vol_chk", False))
    st.session_state["ia_df_min_relv"] = float(cfg.get("f_min_rel_vol_val", 3.0))
    st.session_state["ia_df_en_nh"] = bool(cfg.get("f_en_new_high_chk", False))
    nh_p = cfg.get("f_new_high_period_val", "1 month")
    nh_opts = ["1 month", "3 months", "6 months", "52 weeks", "All Time"]
    st.session_state["ia_df_nh_per"] = nh_p if nh_p in nh_opts else "1 month"

    wl_names = list(st.session_state.get("watchlists", {}).keys())
    st.session_state["ia_df_inc_wls"] = [w for w in (cfg.get("inc_wls") or []) if w in wl_names]
    valid_exc = ["[ALL WATCHLISTS]"] + wl_names
    st.session_state["ia_df_exc_wls"] = [w for w in (cfg.get("exc_wls") or []) if w in valid_exc]


def _cb_load_preset_into_ia_dialog():
    """Callback: loads a saved Screener preset into dialog widgets while keeping the modal open."""
    chosen = st.session_state.get("ia_df_preset_pick")
    presets = st.session_state.get("filter_presets") or {}
    if chosen and chosen in presets:
        _seed_ia_dialog_keys(_preset_to_ia_filter_cfg(presets[chosen]))


def _summarize_active_ia_filters(cfg):
    """Returns (active_count, list_of_short_summary_tags) for the Group Deep Dive filter bar."""
    tags = []
    if cfg.get("indices"):
        mode_s = "ALL" if str(cfg.get("index_match_mode", "")).startswith("Match ALL") else "ANY"
        tags.append(f"Index({len(cfg['indices'])}·{mode_s})")
    if cfg.get("en_mcap"):
        tags.append(f"MCap ≥ ₹{int(cfg['min_mcap_cr'])}Cr")
    if cfg.get("en_vol"):
        tags.append(f"{int(cfg['vol_period_days'])}D Turn ≥ ₹{cfg['min_vol_cr']:g}Cr")
    if cfg.get("en_ipo") and cfg.get("ipo_filter") != "All Stocks (No IPO Filter)":
        tags.append(str(cfg["ipo_filter"]))
    if cfg.get("en_eps_q"):
        tags.append(f"EPS Q ≥ {cfg['min_eps_q']:g}%")
    if cfg.get("en_sales_q"):
        tags.append(f"Sales Q ≥ {cfg['min_sales_q']:g}%")
    if cfg.get("en_rs_rating"):
        tags.append(f"RS ≥ {int(cfg['min_rs_rating'])}")
    if cfg.get("en_adr"):
        tags.append(f"ADR ≥ {cfg['min_adr']:g}%")
    if cfg.get("en_52l"):
        tags.append(f"52WL +{int(cfg['min_above_52l'])}%")
    if cfg.get("en_52h"):
        tags.append(f"52WH ≤ {int(cfg['max_below_52h'])}%")
    if cfg.get("en_circuit") and cfg.get("circuit_val"):
        tags.append(f"No Circuit({','.join(cfg['circuit_val'])})")

    for m in (cfg.get("ma_configs") or []):
        if m.get("en"):
            tags.append(f"> {m['type']}{int(m['len'])}")

    perfs = cfg.get("perf_configs") or {}
    for lbl, tv_c, _ in _PERF_FILTER_SPECS:
        pc = perfs.get(tv_c, {})
        if pc.get("en"):
            tags.append(f"{lbl} ≥ {pc.get('val', 0.0):g}%")

    if cfg.get("f_en_price_chk"):
        tags.append(f"Price ≥ ₹{cfg['f_min_price_val']:g}")
    if cfg.get("f_en_chg_chk"):
        tags.append(f"Chg > {cfg['f_min_chg_val']:g}%")
    if cfg.get("f_en_avg_vol_chk"):
        tags.append(f"AvgVol{int(cfg['f_vol_period_days_tv'])}D ≥ {cfg['f_min_avg_vol_k_val']:g}")
    if cfg.get("f_en_rel_vol_chk"):
        tags.append(f"RelVol > {cfg['f_min_rel_vol_val']:g}x")
    if cfg.get("f_en_new_high_chk"):
        tags.append(f"New High({cfg['f_new_high_period_val']})")
    if cfg.get("inc_wls"):
        tags.append(f"In WL({len(cfg['inc_wls'])})")
    if cfg.get("exc_wls"):
        tags.append(f"Excl WL({len(cfg['exc_wls'])})")

    return len(tags), tags


def _apply_ia_deep_dive_filters(df_grp, cfg):
    """Applies persisted Screener-grade filters (excluding Sector/Industry) to a Group Deep Dive DataFrame."""
    active_cnt, _ = _summarize_active_ia_filters(cfg)
    if df_grp is None or df_grp.empty or active_cnt == 0:
        return df_grp

    df = df_grp.copy()
    if "_norm_name" not in df.columns:
        df["_norm_name"] = df["name"].apply(normalize_ticker_key)

    # Hydrate any missing raw TradingView columns from the cached NSE snapshot (~10 ms in RAM)
    req_ma_cols = [f"{m['type']}{int(m['len'])}" for m in (cfg.get("ma_configs") or []) if m.get("en")]
    vol_days = int(cfg.get("vol_period_days", 60))
    tv_vol_days = int(cfg.get("f_vol_period_days_tv", 30))

    needed_raw = set(req_ma_cols)
    if cfg.get("en_vol"):
        needed_raw.add(f"average_volume_{vol_days}d_calc")
    if cfg.get("f_en_avg_vol_chk"):
        needed_raw.add(f"average_volume_{tv_vol_days}d_calc")
    if cfg.get("en_52l"):
        needed_raw.add("price_52_week_low")
    if cfg.get("en_52h"):
        needed_raw.add("price_52_week_high")
    if cfg.get("f_en_new_high_chk"):
        period_map = {
            "1 month": "High.1M",
            "3 months": "High.3M",
            "6 months": "High.6M",
            "52 weeks": "price_52_week_high",
            "All Time": "High.All",
        }
        needed_raw.update({"high", period_map.get(cfg.get("f_new_high_period_val", "1 month"), "High.1M")})
    if cfg.get("en_circuit"):
        needed_raw.update({"high", "low", "open", "close", "change"})
    for _, tv_c, disp_c in _PERF_FILTER_SPECS:
        if (cfg.get("perf_configs") or {}).get(tv_c, {}).get("en") and disp_c not in df.columns:
            needed_raw.add(tv_c)

    missing_cols = [c for c in needed_raw if c not in df.columns]
    if missing_cols:
        try:
            snap = fetch_screener_data(["NSE"], 0, vol_days, req_ma_cols, 4000)
            if snap is not None and not snap.empty:
                if "_norm_name" not in snap.columns:
                    snap["_norm_name"] = snap["name"].apply(normalize_ticker_key)
                snap_dedup = snap.drop_duplicates(subset=["_norm_name"], keep="first")
                join_cols = [c for c in missing_cols if c in snap_dedup.columns]
                if join_cols:
                    df = df.merge(snap_dedup[["_norm_name"] + join_cols], on="_norm_name", how="left")
        except Exception:
            pass

        tv_v_col = f"average_volume_{tv_vol_days}d_calc"
        if cfg.get("f_en_avg_vol_chk") and tv_v_col not in df.columns and tv_vol_days != vol_days:
            try:
                snap2 = fetch_screener_data(["NSE"], 0, tv_vol_days, [], 4000)
                if snap2 is not None and not snap2.empty and tv_v_col in snap2.columns:
                    if "_norm_name" not in snap2.columns:
                        snap2["_norm_name"] = snap2["name"].apply(normalize_ticker_key)
                    snap2_d = snap2.drop_duplicates(subset=["_norm_name"], keep="first")
                    df = df.merge(snap2_d[["_norm_name", tv_v_col]], on="_norm_name", how="left")
            except Exception:
                pass

    close_ser = pd.to_numeric(
        df["close"] if "close" in df.columns else df.get("Close"),
        errors="coerce",
    )
    chg_ser = pd.to_numeric(
        df["change"] if "change" in df.columns else df.get("Change %"),
        errors="coerce",
    )

    # 1. NSE Index Filter
    if cfg.get("indices"):
        allowed_syms, _, _ = resolve_index_filter_symbols(
            cfg["indices"], cfg.get("index_match_mode", "Match ANY (OR)")
        )
        if allowed_syms is not None:
            df = df[df["_norm_name"].isin(allowed_syms)]
            close_ser = close_ser.loc[df.index]
            chg_ser = chg_ser.loc[df.index]

    # 2. Liquidity & Market Cap
    if cfg.get("en_mcap") and "Market Cap (₹ Cr)" in df.columns:
        df = df[pd.to_numeric(df["Market Cap (₹ Cr)"], errors="coerce") >= float(cfg["min_mcap_cr"])]

    if cfg.get("en_vol") and not df.empty:
        turn_disp = f"{vol_days}D Close×AvgVol (₹ Cr)"
        tv_vol_col = f"average_volume_{vol_days}d_calc"
        if turn_disp in df.columns:
            turn_cr = pd.to_numeric(df[turn_disp], errors="coerce")
        elif tv_vol_col in df.columns:
            c_sub = pd.to_numeric(df["close"] if "close" in df.columns else df["Close"], errors="coerce")
            turn_cr = (c_sub * pd.to_numeric(df[tv_vol_col], errors="coerce")) / 10_000_000.0
        else:
            turn_cr = None
        if turn_cr is not None:
            df = df[turn_cr >= float(cfg["min_vol_cr"])]

    # 3. IPO Vintage
    if cfg.get("en_ipo") and cfg.get("ipo_filter") != "All Stocks (No IPO Filter)" and not df.empty:
        if "IPO_Date_DT" not in df.columns:
            if "IPO Date" in df.columns:
                df["IPO_Date_DT"] = pd.to_datetime(df["IPO Date"], errors="coerce")
            else:
                df = add_clean_ipo_date_col(df)
        now_dt = pd.Timestamp.now()
        ipo_c = cfg["ipo_filter"]
        if ipo_c == "Recent IPO: Past 1 Month":
            df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(months=1)]
        elif ipo_c == "Recent IPO: Past 3 Months":
            df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(months=3)]
        elif ipo_c == "Recent IPO: Past 6 Months":
            df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(months=6)]
        elif ipo_c == "Recent IPO: Past 1 Year":
            df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(years=1)]
        elif ipo_c == "Recent IPO: Past 2 Years":
            df = df[df["IPO_Date_DT"] >= now_dt - pd.DateOffset(years=2)]
        elif ipo_c == "Seasoned: Listed > 1 Year Ago":
            df = df[(df["IPO_Date_DT"] < now_dt - pd.DateOffset(years=1)) | df["IPO_Date_DT"].isna()]
        elif ipo_c == "Seasoned: Listed > 3 Years Ago":
            df = df[(df["IPO_Date_DT"] < now_dt - pd.DateOffset(years=3)) | df["IPO_Date_DT"].isna()]
        elif ipo_c == "Seasoned: Listed > 5 Years Ago":
            df = df[(df["IPO_Date_DT"] < now_dt - pd.DateOffset(years=5)) | df["IPO_Date_DT"].isna()]

    # 4. CAN SLIM Fundamentals & RS Rating
    allow_na = bool(cfg.get("allow_na_growth", True))
    if cfg.get("en_eps_q") and not df.empty:
        if "EPS Q YoY %" not in df.columns:
            df["EPS Q YoY %"] = coalesce_columns(df, EPS_Q_ALIASES).round(2)
        eps_s = pd.to_numeric(df["EPS Q YoY %"], errors="coerce")
        df = df[(eps_s >= float(cfg["min_eps_q"])) | (eps_s.isna() if allow_na else False)]

    if cfg.get("en_sales_q") and not df.empty:
        if "Sales Q YoY %" not in df.columns:
            df["Sales Q YoY %"] = coalesce_columns(df, SALES_Q_ALIASES).round(2)
        sal_s = pd.to_numeric(df["Sales Q YoY %"], errors="coerce")
        df = df[(sal_s >= float(cfg["min_sales_q"])) | (sal_s.isna() if allow_na else False)]

    if cfg.get("en_rs_rating") and "RS Rating" in df.columns and not df.empty:
        df = df[pd.to_numeric(df["RS Rating"], errors="coerce") >= int(cfg["min_rs_rating"])]

    # 5. ADR %, 52W Range & Circuit Exclusion
    if cfg.get("en_adr") and not df.empty:
        adr_s = pd.to_numeric(
            df["ADR_pct"] if "ADR_pct" in df.columns else df.get("ADR %"),
            errors="coerce",
        )
        df = df[adr_s >= float(cfg["min_adr"])]

    if cfg.get("en_52l") and "price_52_week_low" in df.columns and not df.empty:
        c_sub = pd.to_numeric(df["close"] if "close" in df.columns else df["Close"], errors="coerce")
        l52 = pd.to_numeric(df["price_52_week_low"], errors="coerce")
        pct_above_l = ((c_sub - l52) / l52.replace(0, np.nan)) * 100.0
        df = df[pct_above_l >= float(cfg["min_above_52l"])]

    if cfg.get("en_52h") and not df.empty:
        if "price_52_week_high" in df.columns:
            c_sub = pd.to_numeric(df["close"] if "close" in df.columns else df["Close"], errors="coerce")
            h52 = pd.to_numeric(df["price_52_week_high"], errors="coerce")
            pct_below_h = ((h52 - c_sub) / h52.replace(0, np.nan)) * 100.0
            df = df[pct_below_h <= float(cfg["max_below_52h"])]
        elif "Pct_Below_52WH" in df.columns:
            df = df[pd.to_numeric(df["Pct_Below_52WH"], errors="coerce") <= float(cfg["max_below_52h"])]

    if cfg.get("en_circuit") and cfg.get("circuit_val") and not df.empty:
        nse_bands_map = get_nse_circuit_bands()
        circ_mask = get_circuit_exclude_mask(df, nse_bands_map, cfg["circuit_val"])
        df = df[~circ_mask]

    # 6. Moving Averages (Price > MA)
    bool_ma_fallback = {
        "EMA21": "Above_21EMA",
        "SMA20": "Above_20SMA",
        "SMA50": "Above_50SMA",
        "SMA200": "Above_200SMA",
    }
    for m in (cfg.get("ma_configs") or []):
        if m.get("en") and not df.empty:
            col_name = f"{m['type']}{int(m['len'])}"
            if col_name in df.columns:
                c_sub = pd.to_numeric(df["close"] if "close" in df.columns else df["Close"], errors="coerce")
                df = df[c_sub > pd.to_numeric(df[col_name], errors="coerce")]
            elif col_name in bool_ma_fallback and bool_ma_fallback[col_name] in df.columns:
                df = df[df[bool_ma_fallback[col_name]].fillna(False)]

    # 7. Performance Filters
    perfs = cfg.get("perf_configs") or {}
    for _, tv_c, disp_c in _PERF_FILTER_SPECS:
        pc = perfs.get(tv_c, {})
        if pc.get("en") and not df.empty:
            p_col = tv_c if tv_c in df.columns else (disp_c if disp_c in df.columns else None)
            if p_col:
                df = df[pd.to_numeric(df[p_col], errors="coerce") >= float(pc.get("val", 0.0))]

    # 8. Custom TradingView Momentum & Volume Filters
    if cfg.get("f_en_price_chk") and not df.empty:
        c_sub = pd.to_numeric(df["close"] if "close" in df.columns else df["Close"], errors="coerce")
        df = df[c_sub >= float(cfg["f_min_price_val"])]

    if cfg.get("f_en_chg_chk") and not df.empty:
        ch_sub = pd.to_numeric(df["change"] if "change" in df.columns else df["Change %"], errors="coerce")
        df = df[ch_sub > float(cfg["f_min_chg_val"])]

    if cfg.get("f_en_avg_vol_chk") and not df.empty:
        av_col = f"average_volume_{tv_vol_days}d_calc"
        if av_col in df.columns:
            df = df[pd.to_numeric(df[av_col], errors="coerce") >= float(cfg["f_min_avg_vol_k_val"])]

    if cfg.get("f_en_rel_vol_chk") and not df.empty:
        rv_col = "relative_volume_10d_calc" if "relative_volume_10d_calc" in df.columns else ("Rel Vol" if "Rel Vol" in df.columns else None)
        if rv_col:
            df = df[pd.to_numeric(df[rv_col], errors="coerce") > float(cfg["f_min_rel_vol_val"])]

    if cfg.get("f_en_new_high_chk") and not df.empty:
        period_map = {
            "1 month": "High.1M",
            "3 months": "High.3M",
            "6 months": "High.6M",
            "52 weeks": "price_52_week_high",
            "All Time": "High.All",
        }
        hi_col = period_map.get(cfg.get("f_new_high_period_val", "1 month"))
        if hi_col and hi_col in df.columns and "high" in df.columns:
            df = df[
                pd.to_numeric(df["high"], errors="coerce").round(2)
                >= pd.to_numeric(df[hi_col], errors="coerce").round(2)
            ]

    # 9. Watchlist Cross-Filters
    if cfg.get("inc_wls") and not df.empty:
        valid_syms = set()
        for w_name in cfg["inc_wls"]:
            valid_syms.update(normalize_ticker_key(s) for s in st.session_state.watchlists.get(w_name, []))
        df = df[df["_norm_name"].isin(valid_syms)]

    if cfg.get("exc_wls") and not df.empty:
        exc_syms = set()
        wl_all = list(st.session_state.watchlists.keys())
        wls_to_check = wl_all if "[ALL WATCHLISTS]" in cfg["exc_wls"] else cfg["exc_wls"]
        for w_name in wls_to_check:
            exc_syms.update(normalize_ticker_key(s) for s in st.session_state.watchlists.get(w_name, []))
        df = df[~df["_norm_name"].isin(exc_syms)]

    return df


@st.dialog("🎛️ Group Deep Dive Filters (Persisted Across Refresh)", width="large")
def _show_ia_filters_dialog():
    """Modal dialog exposing all Screener filters (except Sector/Industry) for Group Deep Dive stocks."""
    st.caption("Filters here apply to the **Group Deep Dive** constituents (Table & Chart View) and save automatically to your account.")

    # Quick-Load from Saved Screener Presets
    presets = st.session_state.get("filter_presets") or {}
    if presets:
        p1, p2 = st.columns([2.6, 1.2])
        with p1:
            st.selectbox(
                "Load from Saved Screener Preset:",
                options=list(presets.keys()),
                key="ia_df_preset_pick",
                label_visibility="collapsed",
            )
        with p2:
            st.button(
                "📥 Load Preset",
                use_container_width=True,
                key="ia_df_load_preset_btn",
                on_click=_cb_load_preset_into_ia_dialog,
            )

    tab_core, tab_tech, tab_tv = st.tabs([
        "💰 Liquidity, Fundamentals & Index",
        "📈 MAs, Performance & 52W",
        "⚡ TV Momentum & Watchlists",
    ])

    with tab_core:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            en_mcap = st.checkbox("Min Market Cap (₹ Cr)", key="ia_df_en_mcap")
            min_mcap = st.number_input("MCap ≥", min_value=0, max_value=500000, step=100, disabled=not en_mcap, key="ia_df_min_mcap", label_visibility="collapsed")
        with r1c2:
            en_rs = st.checkbox("Min RS Rating (1–99)", key="ia_df_en_rs")
            min_rs = st.number_input("RS ≥", min_value=1, max_value=99, step=5, disabled=not en_rs, key="ia_df_min_rs", label_visibility="collapsed")

        r2c1, r2c2, r2c3 = st.columns([1.1, 1.0, 1.2])
        with r2c1:
            en_vol = st.checkbox("Min Daily Turnover (₹ Cr)", key="ia_df_en_vol")
        with r2c2:
            vol_days = st.selectbox("Window", options=[10, 30, 60, 90], format_func=lambda d: f"{d} Days", disabled=not en_vol, key="ia_df_vol_days", label_visibility="collapsed")
        with r2c3:
            min_vol = st.number_input("Turnover ≥ ₹ Cr", min_value=0.0, max_value=1000.0, step=0.5, disabled=not en_vol, key="ia_df_min_vol", label_visibility="collapsed")

        r3c1, r3c2, r3c3 = st.columns([1.1, 1.1, 1.0])
        with r3c1:
            en_eps_q = st.checkbox("Min EPS Q YoY %", key="ia_df_en_eps_q")
            min_eps_q = st.number_input("EPS Q ≥ %", min_value=-200.0, max_value=1000.0, step=5.0, disabled=not en_eps_q, key="ia_df_min_eps_q", label_visibility="collapsed")
        with r3c2:
            en_sales_q = st.checkbox("Min Sales Q YoY %", key="ia_df_en_sales_q")
            min_sales_q = st.number_input("Sales Q ≥ %", min_value=-200.0, max_value=1000.0, step=5.0, disabled=not en_sales_q, key="ia_df_min_sales_q", label_visibility="collapsed")
        with r3c3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            allow_na = st.checkbox("Allow N/A Growth", disabled=not (en_eps_q or en_sales_q), key="ia_df_allow_na")

        r4c1, r4c2 = st.columns([1.0, 2.2])
        with r4c1:
            en_ipo = st.checkbox("IPO Vintage Filter", key="ia_df_en_ipo")
        with r4c2:
            ipo_filter = st.selectbox("IPO Window", options=_IPO_OPTIONS, disabled=not en_ipo, key="ia_df_ipo", label_visibility="collapsed")

        avail_indices = _get_available_nse_indices()
        if avail_indices:
            i1, i2 = st.columns([2.2, 1.1])
            with i1:
                sel_indices = st.multiselect("🏛️ NSE Index Constituents:", options=avail_indices, key="ia_df_indices")
            with i2:
                idx_mode = st.selectbox("Index Match Mode:", options=["Match ANY (OR)", "Match ALL (AND)"], disabled=not sel_indices, key="ia_df_idx_mode")
        else:
            sel_indices = list(st.session_state.get("ia_df_indices") or [])
            idx_mode = st.session_state.get("ia_df_idx_mode", "Match ANY (OR)")

    with tab_tech:
        v1, v2, v3 = st.columns(3)
        with v1:
            en_adr = st.checkbox("Min 20D ADR %", key="ia_df_en_adr")
            min_adr = st.number_input("ADR ≥ %", min_value=0.0, max_value=25.0, step=0.25, disabled=not en_adr, key="ia_df_min_adr", label_visibility="collapsed")
        with v2:
            en_52l = st.checkbox("Min % Above 52W Low", key="ia_df_en_52l")
            min_52l = st.number_input("Above 52WL ≥ %", min_value=0, max_value=500, step=5, disabled=not en_52l, key="ia_df_min_52l", label_visibility="collapsed")
        with v3:
            en_52h = st.checkbox("Max % Below 52W High", key="ia_df_en_52h")
            max_52h = st.number_input("Below 52WH ≤ %", min_value=0, max_value=95, step=5, disabled=not en_52h, key="ia_df_max_52h", label_visibility="collapsed")

        cc1, cc2 = st.columns([1.1, 2.0])
        with cc1:
            en_circ = st.checkbox("Exclude Circuit Bands", key="ia_df_en_circ")
        with cc2:
            circ_val = st.multiselect("Bands", options=["2%", "5%", "10%"], disabled=not en_circ, key="ia_df_circ_val", label_visibility="collapsed")

        st.markdown("**Moving Averages (Close > MA):**")
        ma_configs_out = []
        for i in range(5):
            mc1, mc2, mc3 = st.columns([0.9, 1.0, 1.0])
            with mc1:
                m_en = st.checkbox(f"MA {i + 1}", key=f"ia_df_ma{i}_en")
            with mc2:
                m_type = st.selectbox("Type", options=["EMA", "SMA"], disabled=not m_en, key=f"ia_df_ma{i}_type", label_visibility="collapsed")
            with mc3:
                m_len = st.number_input("Len", min_value=5, max_value=400, step=1, disabled=not m_en, key=f"ia_df_ma{i}_len", label_visibility="collapsed")
            ma_configs_out.append({"en": bool(m_en), "type": m_type, "len": int(m_len)})

        st.markdown("**Minimum Performance %:**")
        perf_configs_out = {}
        for row_i in range(0, len(_PERF_FILTER_SPECS), 3):
            p_cols = st.columns(3)
            for ci, (lbl, tv_c, _) in enumerate(_PERF_FILTER_SPECS[row_i : row_i + 3]):
                with p_cols[ci]:
                    p_en = st.checkbox(f"{lbl} ≥ %", key=f"ia_df_perf_en_{tv_c}")
                    p_val = st.number_input(f"{lbl} val", min_value=-100.0, max_value=1000.0, step=2.0, disabled=not p_en, key=f"ia_df_perf_val_{tv_c}", label_visibility="collapsed")
                    perf_configs_out[tv_c] = {"en": bool(p_en), "val": float(p_val)}

    with tab_tv:
        t1, t2 = st.columns(2)
        with t1:
            en_price = st.checkbox("Min Stock Price (₹)", key="ia_df_en_price")
            min_price = st.number_input("Price ≥ ₹", min_value=0.0, max_value=100000.0, step=10.0, disabled=not en_price, key="ia_df_min_price", label_visibility="collapsed")
        with t2:
            en_chg = st.checkbox("Min Daily Change % (>)", key="ia_df_en_chg")
            min_chg = st.number_input("Chg > %", min_value=-20.0, max_value=30.0, step=0.5, disabled=not en_chg, key="ia_df_min_chg", label_visibility="collapsed")

        t3a, t3b, t3c = st.columns([1.2, 0.9, 1.1])
        with t3a:
            en_avgv = st.checkbox("Min Avg Volume (TV)", key="ia_df_en_avgv")
        with t3b:
            avgv_days = st.selectbox("Vol Days", options=[10, 30, 60, 90], format_func=lambda d: f"{d}D", disabled=not en_avgv, key="ia_df_avgv_days", label_visibility="collapsed")
        with t3c:
            min_avgv = st.number_input("Min Avg Vol", min_value=0.0, max_value=1e9, step=50.0, disabled=not en_avgv, key="ia_df_min_avgv", label_visibility="collapsed")

        t4, t5a, t5b = st.columns([1.2, 0.95, 1.05])
        with t4:
            en_relv = st.checkbox("Min Relative Volume (>)", key="ia_df_en_relv")
            min_relv = st.number_input("Rel Vol >", min_value=0.0, max_value=50.0, step=0.25, disabled=not en_relv, key="ia_df_min_relv", label_visibility="collapsed")
        with t5a:
            en_nh = st.checkbox("New High Filter", key="ia_df_en_nh")
        with t5b:
            nh_per = st.selectbox("NH Period", options=["1 month", "3 months", "6 months", "52 weeks", "All Time"], disabled=not en_nh, key="ia_df_nh_per", label_visibility="collapsed")

        st.markdown("**Watchlist Cross-Filters:**")
        wl_names = list(st.session_state.get("watchlists", {}).keys())
        w1, w2 = st.columns(2)
        with w1:
            inc_wls = st.multiselect("🔍 Include ONLY stocks in:", options=wl_names, key="ia_df_inc_wls")
        with w2:
            exc_wls = st.multiselect("🚫 Exclude stocks in:", options=["[ALL WATCHLISTS]"] + wl_names, key="ia_df_exc_wls")

    st.markdown("---")
    b_clr, b_apply = st.columns(2)
    with b_clr:
        if st.button("🧹 Clear All & Save", use_container_width=True, key="ia_df_clear_save_btn"):
            _persist_ia_filters(copy.deepcopy(DEFAULT_IA_DEEP_DIVE_FILTERS))
            _rerun_app()
    with b_apply:
        if st.button("✅ Apply & Save Filters", type="primary", use_container_width=True, key="ia_df_apply_save_btn"):
            new_cfg = {
                "indices": list(sel_indices),
                "index_match_mode": idx_mode,
                "en_mcap": bool(en_mcap),
                "min_mcap_cr": int(min_mcap),
                "en_vol": bool(en_vol),
                "vol_period_days": int(vol_days),
                "min_vol_cr": float(min_vol),
                "en_ipo": bool(en_ipo),
                "ipo_filter": ipo_filter,
                "en_eps_q": bool(en_eps_q),
                "min_eps_q": float(min_eps_q),
                "en_sales_q": bool(en_sales_q),
                "min_sales_q": float(min_sales_q),
                "allow_na_growth": bool(allow_na),
                "en_rs_rating": bool(en_rs),
                "min_rs_rating": int(min_rs),
                "en_adr": bool(en_adr),
                "min_adr": float(min_adr),
                "en_52l": bool(en_52l),
                "min_above_52l": int(min_52l),
                "en_52h": bool(en_52h),
                "max_below_52h": int(max_52h),
                "en_circuit": bool(en_circ),
                "circuit_val": list(circ_val),
                "ma_configs": ma_configs_out,
                "perf_configs": perf_configs_out,
                "f_en_price_chk": bool(en_price),
                "f_min_price_val": float(min_price),
                "f_en_chg_chk": bool(en_chg),
                "f_min_chg_val": float(min_chg),
                "f_en_avg_vol_chk": bool(en_avgv),
                "f_vol_period_days_tv": int(avgv_days),
                "f_min_avg_vol_k_val": float(min_avgv),
                "f_en_rel_vol_chk": bool(en_relv),
                "f_min_rel_vol_val": float(min_relv),
                "f_en_new_high_chk": bool(en_nh),
                "f_new_high_period_val": nh_per,
                "inc_wls": list(inc_wls),
                "exc_wls": list(exc_wls),
            }
            _persist_ia_filters(new_cfg)
            _rerun_app()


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
    if df_sub is None or df_sub.empty:
        return pd.DataFrame()

    df_c = df_sub.copy()
    if "_norm_name" not in df_c.columns:
        df_c["_norm_name"] = df_c["name"].apply(normalize_ticker_key)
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
    if "Pct_Below_52WH" in df_c.columns:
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
def _render_constituent_section_fragment(df_grp_raw, selected_group, turnover_col, key_prefix):
    """
    Isolated @st.fragment for Group Deep Dive Screener Filters (persisted), Pattern Recognition Engine,
    Constituent Table View / Chart View toggle, row selection, Watchlist bulk-add, and Chart View
    pagination without re-running parent charts, group metrics, or the Synthetic Index chart.
    """
    grp_slug = normalize_ticker_key(selected_group)
    total_group_stocks = len(df_grp_raw)

    # 1. Apply persisted Group Deep Dive Screener filters FIRST (before display badges & pattern scan)
    ia_filt_cfg = _get_saved_ia_filters()
    active_filt_cnt, active_filt_tags = _summarize_active_ia_filters(ia_filt_cfg)
    df_filtered_raw = _apply_ia_deep_dive_filters(df_grp_raw, ia_filt_cfg) if active_filt_cnt > 0 else df_grp_raw
    df_disp = _enrich_constituent_display(df_filtered_raw)
    filtered_count = len(df_disp)

    # 2. Group-scoped Pattern Recognition Engine (off by default per group so group switches stay instant)
    with st.expander(
        f"📐 Quantitative Pattern Recognition Engine — Scan {selected_group} ({filtered_count} Stocks)",
        expanded=False,
    ):
        st.caption(
            "Scans the active constituents of this Group Deep Dive using the shared OHLCV cache "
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
        with st.spinner(f"📐 Scanning {filtered_count} constituents in {selected_group} via cached OHLCV..."):
            from modules.patterns import run_pattern_engine
            df_active = run_pattern_engine(df_disp, ia_pat_config, ia_combo_mode)
            pat_ran = True

    # 3. Header + Compact Filter Icon Button + Table/Chart View Switch
    ch1, ch_filt, ch2 = st.columns([2.35, 0.72, 1.15])
    with ch1:
        if pat_ran:
            st.markdown(
                f"#### 📋 Constituent Stocks in **{selected_group}** "
                f"— 📐 **{len(df_active)} of {filtered_count}** Pattern Matches"
            )
        elif active_filt_cnt > 0:
            st.markdown(
                f"#### 📋 Constituent Stocks in **{selected_group}** "
                f"— **{filtered_count} of {total_group_stocks}** Filtered"
            )
        else:
            st.markdown(f"#### 📋 Constituent Stocks in **{selected_group}** (Sorted by RS Rating)")

    with ch_filt:
        btn_supports_icon = "icon" in inspect.signature(st.button).parameters
        btn_lbl = f"({active_filt_cnt})" if active_filt_cnt > 0 else "Filter"
        btn_type = "primary" if active_filt_cnt > 0 else "secondary"
        btn_kwargs = {
            "type": btn_type,
            "use_container_width": True,
            "key": f"{key_prefix}_open_filt_btn_{grp_slug}",
            "help": "Screener Filters for Group Deep Dive stocks (saved automatically across refreshes)",
        }
        if btn_supports_icon:
            btn_kwargs["icon"] = ":material/filter_alt:"
            clicked_filt = st.button(btn_lbl, **btn_kwargs)
        else:
            clicked_filt = st.button(f"🎛️ {btn_lbl}", **btn_kwargs)

        if clicked_filt:
            _seed_ia_dialog_keys(ia_filt_cfg)
            _show_ia_filters_dialog()

    with ch2:
        const_view = st.radio(
            "Constituent Display Mode",
            options=["📋 Table View", "📈 Chart View"],
            horizontal=True,
            key=f"{key_prefix}_const_view_mode",
            label_visibility="collapsed",
        )

    # Compact active-filter summary bar with 1-click Clear
    if active_filt_cnt > 0:
        af_l, af_r = st.columns([4.2, 0.75])
        with af_l:
            st.caption(f"🎛️ **Saved Deep Dive Filters ({active_filt_cnt}):** " + " · ".join(active_filt_tags))
        with af_r:
            if st.button("✕ Clear", use_container_width=True, key=f"{key_prefix}_clr_filt_btn_{grp_slug}"):
                _persist_ia_filters(copy.deepcopy(DEFAULT_IA_DEEP_DIVE_FILTERS))
                _rerun_app()

    if df_active.empty:
        if pat_ran:
            st.warning(
                f"No constituents in **{selected_group}** matched the selected geometric patterns or triggers. "
                "Uncheck **Enable Pattern Scan** or loosen your Deep Dive filters above."
            )
        else:
            st.warning(
                f"No constituents in **{selected_group}** passed your saved Deep Dive filters. "
                "Click the **Filter** button or **✕ Clear** above to view all stocks in this group."
            )
        return

    if const_view == "📈 Chart View":
        cg_suffix = f"{grp_slug[:16]}_f{active_filt_cnt}{'_pat' if pat_ran else ''}"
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

        tbl_key = f"{key_prefix}_const_tbl_{grp_slug}_f{active_filt_cnt}{'_pat' if pat_ran else ''}"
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
    """Renders the on-the-fly Equal-Weighted Synthetic Chart + Constituent Stocks (Filters / Pattern / Table / Chart)."""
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

    # Sibling Fragment 2: Persisted Deep Dive Filters + Pattern Engine + Table View / Chart View Switch
    _render_constituent_section_fragment(df_grp, selected_group, turnover_col, key_prefix)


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
