from concurrent.futures import ThreadPoolExecutor
import copy
import html as _html
import inspect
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
    get_full_nse_analytics_universe,
    fetch_group_synthetic_chart_data,
    fetch_screener_data,
    resolve_official_nse_symbol,
    resolve_index_filter_symbols,
    apply_sector_industry_mapping,
    build_screener_url,
    fetch_stock_chart_data,
    fetch_stock_company_and_fundamentals,
    fetch_peer_group_table,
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


# ==========================================
# PEER GROUP PERSISTED FILTER ENGINE
# ==========================================
_PEER_IPO_OPTIONS = [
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

_PEER_PERF_SPECS = [
    ("1 Week", "Perf.W", "Perf % 1W"),
    ("1 Month", "Perf.1M", "Perf % 1M"),
    ("3 Months", "Perf.3M", "Perf % 3M"),
    ("6 Months", "Perf.6M", "Perf % 6M"),
    ("YTD", "Perf.YTD", "Perf % YTD"),
    ("1 Year", "Perf.Y", "Perf % 1Y"),
]

_DEFAULT_PEER_MA_CONFIGS = [
    {"en": False, "type": "EMA", "len": 21},
    {"en": False, "type": "SMA", "len": 50},
    {"en": False, "type": "SMA", "len": 200},
    {"en": False, "type": "EMA", "len": 10},
    {"en": False, "type": "SMA", "len": 150},
]

DEFAULT_PEER_FILTERS = {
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
    "ma_configs": _DEFAULT_PEER_MA_CONFIGS,
    "perf_configs": {
        tv_c: {"en": False, "val": 0.0} for _, tv_c, _ in _PEER_PERF_SPECS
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


def _get_peer_available_indices():
    """Safely discovers the configured NSE index list."""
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


def _get_saved_peer_filters():
    """Returns persisted Peer Group filters from chart_settings (survives F5 & cross-device sync)."""
    base = copy.deepcopy(DEFAULT_PEER_FILTERS)
    cs = st.session_state.get("chart_settings")
    saved = cs.get("peer_group_filters") if isinstance(cs, dict) else None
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


def _persist_peer_filters(new_cfg):
    """Saves Peer Group filters into chart_settings (Firestore + local)."""
    if "chart_settings" not in st.session_state or not isinstance(st.session_state.chart_settings, dict):
        st.session_state.chart_settings = dict(DEFAULT_CHART_SETTINGS)
    st.session_state.chart_settings["peer_group_filters"] = copy.deepcopy(new_cfg)
    save_chart_settings(st.session_state.chart_settings)


def _preset_to_peer_filter_cfg(preset_dict):
    """Maps a saved Screener preset into Peer Group filters (excluding Sector/Industry)."""
    cfg = copy.deepcopy(DEFAULT_PEER_FILTERS)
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
    cfg["ipo_filter"] = ipo_v if ipo_v in _PEER_IPO_OPTIONS else "All Stocks (No IPO Filter)"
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
        for _, tv_c, _ in _PEER_PERF_SPECS:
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


def _seed_peer_dialog_keys(cfg):
    """Seeds Peer Group filter dialog widget keys from a config dict."""
    st.session_state["peer_df_indices"] = list(cfg.get("indices") or [])
    st.session_state["peer_df_idx_mode"] = cfg.get("index_match_mode", "Match ANY (OR)")
    st.session_state["peer_df_en_mcap"] = bool(cfg.get("en_mcap", False))
    st.session_state["peer_df_min_mcap"] = int(cfg.get("min_mcap_cr", 1000))
    st.session_state["peer_df_en_vol"] = bool(cfg.get("en_vol", False))
    vp = int(cfg.get("vol_period_days", 60))
    st.session_state["peer_df_vol_days"] = vp if vp in (10, 30, 60, 90) else 60
    st.session_state["peer_df_min_vol"] = float(cfg.get("min_vol_cr", 5.0))
    st.session_state["peer_df_en_ipo"] = bool(cfg.get("en_ipo", False))
    ipo_v = cfg.get("ipo_filter", "All Stocks (No IPO Filter)")
    st.session_state["peer_df_ipo"] = ipo_v if ipo_v in _PEER_IPO_OPTIONS else "All Stocks (No IPO Filter)"

    st.session_state["peer_df_en_eps_q"] = bool(cfg.get("en_eps_q", False))
    st.session_state["peer_df_min_eps_q"] = float(cfg.get("min_eps_q", 15.0))
    st.session_state["peer_df_en_sales_q"] = bool(cfg.get("en_sales_q", False))
    st.session_state["peer_df_min_sales_q"] = float(cfg.get("min_sales_q", 10.0))
    st.session_state["peer_df_allow_na"] = bool(cfg.get("allow_na_growth", True))
    st.session_state["peer_df_en_rs"] = bool(cfg.get("en_rs_rating", False))
    st.session_state["peer_df_min_rs"] = int(cfg.get("min_rs_rating", 80))

    st.session_state["peer_df_en_adr"] = bool(cfg.get("en_adr", False))
    st.session_state["peer_df_min_adr"] = float(cfg.get("min_adr", 2.5))
    st.session_state["peer_df_en_52l"] = bool(cfg.get("en_52l", False))
    st.session_state["peer_df_min_52l"] = int(cfg.get("min_above_52l", 20))
    st.session_state["peer_df_en_52h"] = bool(cfg.get("en_52h", False))
    st.session_state["peer_df_max_52h"] = int(cfg.get("max_below_52h", 25))
    st.session_state["peer_df_en_circ"] = bool(cfg.get("en_circuit", False))
    st.session_state["peer_df_circ_val"] = list(cfg.get("circuit_val") or ["2%", "5%", "10%"])

    mas = cfg.get("ma_configs") or _DEFAULT_PEER_MA_CONFIGS
    for i in range(5):
        m = mas[i] if i < len(mas) else _DEFAULT_PEER_MA_CONFIGS[i]
        st.session_state[f"peer_df_ma{i}_en"] = bool(m.get("en", False))
        st.session_state[f"peer_df_ma{i}_type"] = m.get("type", "SMA") if m.get("type") in ("EMA", "SMA") else "SMA"
        st.session_state[f"peer_df_ma{i}_len"] = int(m.get("len", 50))

    perfs = cfg.get("perf_configs") or {}
    for _, tv_c, _ in _PEER_PERF_SPECS:
        pc = perfs.get(tv_c, {})
        st.session_state[f"peer_df_perf_en_{tv_c}"] = bool(pc.get("en", False))
        st.session_state[f"peer_df_perf_val_{tv_c}"] = float(pc.get("val", 0.0))

    st.session_state["peer_df_en_price"] = bool(cfg.get("f_en_price_chk", False))
    st.session_state["peer_df_min_price"] = float(cfg.get("f_min_price_val", 30.0))
    st.session_state["peer_df_en_chg"] = bool(cfg.get("f_en_chg_chk", False))
    st.session_state["peer_df_min_chg"] = float(cfg.get("f_min_chg_val", 3.0))
    st.session_state["peer_df_en_avgv"] = bool(cfg.get("f_en_avg_vol_chk", False))
    tv_vd = int(cfg.get("f_vol_period_days_tv", 30))
    st.session_state["peer_df_avgv_days"] = tv_vd if tv_vd in (10, 30, 60, 90) else 30
    st.session_state["peer_df_min_avgv"] = float(cfg.get("f_min_avg_vol_k_val", 200.0))
    st.session_state["peer_df_en_relv"] = bool(cfg.get("f_en_rel_vol_chk", False))
    st.session_state["peer_df_min_relv"] = float(cfg.get("f_min_rel_vol_val", 3.0))
    st.session_state["peer_df_en_nh"] = bool(cfg.get("f_en_new_high_chk", False))
    nh_p = cfg.get("f_new_high_period_val", "1 month")
    nh_opts = ["1 month", "3 months", "6 months", "52 weeks", "All Time"]
    st.session_state["peer_df_nh_per"] = nh_p if nh_p in nh_opts else "1 month"

    wl_names = list(st.session_state.get("watchlists", {}).keys())
    st.session_state["peer_df_inc_wls"] = [w for w in (cfg.get("inc_wls") or []) if w in wl_names]
    valid_exc = ["[ALL WATCHLISTS]"] + wl_names
    st.session_state["peer_df_exc_wls"] = [w for w in (cfg.get("exc_wls") or []) if w in valid_exc]


def _cb_load_preset_into_peer_dialog():
    """Callback: loads a saved Screener preset into the Peer Group filter modal."""
    chosen = st.session_state.get("peer_df_preset_pick")
    presets = st.session_state.get("filter_presets") or {}
    if chosen and chosen in presets:
        _seed_peer_dialog_keys(_preset_to_peer_filter_cfg(presets[chosen]))


def _summarize_active_peer_filters(cfg):
    """Returns (active_count, short_tags) for the Peer Group filter summary strip."""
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
    for lbl, tv_c, _ in _PEER_PERF_SPECS:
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


def _apply_peer_filters(df_peers_raw, cfg):
    """Applies persisted Screener-grade filters (excluding Sector/Industry) to a Peer Group DataFrame."""
    active_cnt, _ = _summarize_active_peer_filters(cfg)
    if df_peers_raw is None or df_peers_raw.empty or active_cnt == 0:
        return df_peers_raw

    df = df_peers_raw.copy()
    if "_norm_name" not in df.columns:
        df["_norm_name"] = df["name"].apply(normalize_ticker_key)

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
    for _, tv_c, disp_c in _PEER_PERF_SPECS:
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

    # 1. NSE Index Filter
    if cfg.get("indices"):
        allowed_syms, _, _ = resolve_index_filter_symbols(
            cfg["indices"], cfg.get("index_match_mode", "Match ANY (OR)")
        )
        if allowed_syms is not None:
            df = df[df["_norm_name"].isin(allowed_syms)]

    # 2. Liquidity & Market Cap
    if cfg.get("en_mcap") and "Market Cap (₹ Cr)" in df.columns and not df.empty:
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

    # 6. Moving Averages (Close > MA)
    for m in (cfg.get("ma_configs") or []):
        if m.get("en") and not df.empty:
            col_name = f"{m['type']}{int(m['len'])}"
            if col_name in df.columns:
                c_sub = pd.to_numeric(df["close"] if "close" in df.columns else df["Close"], errors="coerce")
                df = df[c_sub > pd.to_numeric(df[col_name], errors="coerce")]

    # 7. Performance Filters
    perfs = cfg.get("perf_configs") or {}
    for _, tv_c, disp_c in _PEER_PERF_SPECS:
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


@st.dialog("🎛️ Peer Group Filters (Persisted Across Refresh)", width="large")
def _show_peer_filters_dialog():
    """Modal dialog exposing all Screener filters (except Sector/Industry) for Peer Group stocks."""
    st.caption("Filters here apply to the **Peer Group** table & charts below and save automatically across refreshes.")

    presets = st.session_state.get("filter_presets") or {}
    if presets:
        p1, p2 = st.columns([2.6, 1.2])
        with p1:
            st.selectbox(
                "Load from Saved Screener Preset:",
                options=list(presets.keys()),
                key="peer_df_preset_pick",
                label_visibility="collapsed",
            )
        with p2:
            st.button(
                "📥 Load Preset",
                use_container_width=True,
                key="peer_df_load_preset_btn",
                on_click=_cb_load_preset_into_peer_dialog,
            )

    tab_core, tab_tech, tab_tv = st.tabs([
        "💰 Liquidity, Fundamentals & Index",
        "📈 MAs, Performance & 52W",
        "⚡ TV Momentum & Watchlists",
    ])

    with tab_core:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            en_mcap = st.checkbox("Min Market Cap (₹ Cr)", key="peer_df_en_mcap")
            min_mcap = st.number_input("MCap ≥", min_value=0, max_value=500000, step=100, disabled=not en_mcap, key="peer_df_min_mcap", label_visibility="collapsed")
        with r1c2:
            en_rs = st.checkbox("Min RS Rating (1–99)", key="peer_df_en_rs")
            min_rs = st.number_input("RS ≥", min_value=1, max_value=99, step=5, disabled=not en_rs, key="peer_df_min_rs", label_visibility="collapsed")

        r2c1, r2c2, r2c3 = st.columns([1.1, 1.0, 1.2])
        with r2c1:
            en_vol = st.checkbox("Min Daily Turnover (₹ Cr)", key="peer_df_en_vol")
        with r2c2:
            vol_days = st.selectbox("Window", options=[10, 30, 60, 90], format_func=lambda d: f"{d} Days", disabled=not en_vol, key="peer_df_vol_days", label_visibility="collapsed")
        with r2c3:
            min_vol = st.number_input("Turnover ≥ ₹ Cr", min_value=0.0, max_value=1000.0, step=0.5, disabled=not en_vol, key="peer_df_min_vol", label_visibility="collapsed")

        r3c1, r3c2, r3c3 = st.columns([1.1, 1.1, 1.0])
        with r3c1:
            en_eps_q = st.checkbox("Min EPS Q YoY %", key="peer_df_en_eps_q")
            min_eps_q = st.number_input("EPS Q ≥ %", min_value=-200.0, max_value=1000.0, step=5.0, disabled=not en_eps_q, key="peer_df_min_eps_q", label_visibility="collapsed")
        with r3c2:
            en_sales_q = st.checkbox("Min Sales Q YoY %", key="peer_df_en_sales_q")
            min_sales_q = st.number_input("Sales Q ≥ %", min_value=-200.0, max_value=1000.0, step=5.0, disabled=not en_sales_q, key="peer_df_min_sales_q", label_visibility="collapsed")
        with r3c3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            allow_na = st.checkbox("Allow N/A Growth", disabled=not (en_eps_q or en_sales_q), key="peer_df_allow_na")

        r4c1, r4c2 = st.columns([1.0, 2.2])
        with r4c1:
            en_ipo = st.checkbox("IPO Vintage Filter", key="peer_df_en_ipo")
        with r4c2:
            ipo_filter = st.selectbox("IPO Window", options=_PEER_IPO_OPTIONS, disabled=not en_ipo, key="peer_df_ipo", label_visibility="collapsed")

        avail_indices = _get_peer_available_indices()
        if avail_indices:
            i1, i2 = st.columns([2.2, 1.1])
            with i1:
                sel_indices = st.multiselect("🏛️ NSE Index Constituents:", options=avail_indices, key="peer_df_indices")
            with i2:
                idx_mode = st.selectbox("Index Match Mode:", options=["Match ANY (OR)", "Match ALL (AND)"], disabled=not sel_indices, key="peer_df_idx_mode")
        else:
            sel_indices = list(st.session_state.get("peer_df_indices") or [])
            idx_mode = st.session_state.get("peer_df_idx_mode", "Match ANY (OR)")

    with tab_tech:
        v1, v2, v3 = st.columns(3)
        with v1:
            en_adr = st.checkbox("Min 20D ADR %", key="peer_df_en_adr")
            min_adr = st.number_input("ADR ≥ %", min_value=0.0, max_value=25.0, step=0.25, disabled=not en_adr, key="peer_df_min_adr", label_visibility="collapsed")
        with v2:
            en_52l = st.checkbox("Min % Above 52W Low", key="peer_df_en_52l")
            min_52l = st.number_input("Above 52WL ≥ %", min_value=0, max_value=500, step=5, disabled=not en_52l, key="peer_df_min_52l", label_visibility="collapsed")
        with v3:
            en_52h = st.checkbox("Max % Below 52W High", key="peer_df_en_52h")
            max_52h = st.number_input("Below 52WH ≤ %", min_value=0, max_value=95, step=5, disabled=not en_52h, key="peer_df_max_52h", label_visibility="collapsed")

        cc1, cc2 = st.columns([1.1, 2.0])
        with cc1:
            en_circ = st.checkbox("Exclude Circuit Bands", key="peer_df_en_circ")
        with cc2:
            circ_val = st.multiselect("Bands", options=["2%", "5%", "10%"], disabled=not en_circ, key="peer_df_circ_val", label_visibility="collapsed")

        st.markdown("**Moving Averages (Close > MA):**")
        ma_configs_out = []
        for i in range(5):
            mc1, mc2, mc3 = st.columns([0.9, 1.0, 1.0])
            with mc1:
                m_en = st.checkbox(f"MA {i + 1}", key=f"peer_df_ma{i}_en")
            with mc2:
                m_type = st.selectbox("Type", options=["EMA", "SMA"], disabled=not m_en, key=f"peer_df_ma{i}_type", label_visibility="collapsed")
            with mc3:
                m_len = st.number_input("Len", min_value=5, max_value=400, step=1, disabled=not m_en, key=f"peer_df_ma{i}_len", label_visibility="collapsed")
            ma_configs_out.append({"en": bool(m_en), "type": m_type, "len": int(m_len)})

        st.markdown("**Minimum Performance %:**")
        perf_configs_out = {}
        for row_i in range(0, len(_PEER_PERF_SPECS), 3):
            p_cols = st.columns(3)
            for ci, (lbl, tv_c, _) in enumerate(_PEER_PERF_SPECS[row_i : row_i + 3]):
                with p_cols[ci]:
                    p_en = st.checkbox(f"{lbl} ≥ %", key=f"peer_df_perf_en_{tv_c}")
                    p_val = st.number_input(f"{lbl} val", min_value=-100.0, max_value=1000.0, step=2.0, disabled=not p_en, key=f"peer_df_perf_val_{tv_c}", label_visibility="collapsed")
                    perf_configs_out[tv_c] = {"en": bool(p_en), "val": float(p_val)}

    with tab_tv:
        t1, t2 = st.columns(2)
        with t1:
            en_price = st.checkbox("Min Stock Price (₹)", key="peer_df_en_price")
            min_price = st.number_input("Price ≥ ₹", min_value=0.0, max_value=100000.0, step=10.0, disabled=not en_price, key="peer_df_min_price", label_visibility="collapsed")
        with t2:
            en_chg = st.checkbox("Min Daily Change % (>)", key="peer_df_en_chg")
            min_chg = st.number_input("Chg > %", min_value=-20.0, max_value=30.0, step=0.5, disabled=not en_chg, key="peer_df_min_chg", label_visibility="collapsed")

        t3a, t3b, t3c = st.columns([1.2, 0.9, 1.1])
        with t3a:
            en_avgv = st.checkbox("Min Avg Volume (TV)", key="peer_df_en_avgv")
        with t3b:
            avgv_days = st.selectbox("Vol Days", options=[10, 30, 60, 90], format_func=lambda d: f"{d}D", disabled=not en_avgv, key="peer_df_avgv_days", label_visibility="collapsed")
        with t3c:
            min_avgv = st.number_input("Min Avg Vol", min_value=0.0, max_value=1e9, step=50.0, disabled=not en_avgv, key="peer_df_min_avgv", label_visibility="collapsed")

        t4, t5a, t5b = st.columns([1.2, 0.95, 1.05])
        with t4:
            en_relv = st.checkbox("Min Relative Volume (>)", key="peer_df_en_relv")
            min_relv = st.number_input("Rel Vol >", min_value=0.0, max_value=50.0, step=0.25, disabled=not en_relv, key="peer_df_min_relv", label_visibility="collapsed")
        with t5a:
            en_nh = st.checkbox("New High Filter", key="peer_df_en_nh")
        with t5b:
            nh_per = st.selectbox("NH Period", options=["1 month", "3 months", "6 months", "52 weeks", "All Time"], disabled=not en_nh, key="peer_df_nh_per", label_visibility="collapsed")

        st.markdown("**Watchlist Cross-Filters:**")
        wl_names = list(st.session_state.get("watchlists", {}).keys())
        w1, w2 = st.columns(2)
        with w1:
            inc_wls = st.multiselect("🔍 Include ONLY stocks in:", options=wl_names, key="peer_df_inc_wls")
        with w2:
            exc_wls = st.multiselect("🚫 Exclude stocks in:", options=["[ALL WATCHLISTS]"] + wl_names, key="peer_df_exc_wls")

    st.markdown("---")
    b_clr, b_apply = st.columns(2)
    with b_clr:
        if st.button("🧹 Clear All & Save", use_container_width=True, key="peer_df_clear_save_btn"):
            _persist_peer_filters(copy.deepcopy(DEFAULT_PEER_FILTERS))
            _rerun_app()
    with b_apply:
        if st.button("✅ Apply & Save Filters", type="primary", use_container_width=True, key="peer_df_apply_save_btn"):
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
            _persist_peer_filters(new_cfg)
            _rerun_app()


def _on_toggle_research_group_chart():
    """Persists the Show Group Chart preference in chart_settings."""
    val = bool(st.session_state.get("research_show_grp_chart_chk", True))
    if "chart_settings" not in st.session_state or not isinstance(st.session_state.chart_settings, dict):
        st.session_state.chart_settings = dict(DEFAULT_CHART_SETTINGS)
    if st.session_state.chart_settings.get("research_show_group_chart") != val:
        st.session_state.chart_settings["research_show_group_chart"] = val
        save_chart_settings(st.session_state.chart_settings)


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
def _render_sector_industry_chart_fragment(target_class, official_sym):
    """
    Isolated @st.fragment rendering an Equal-Weighted Synthetic Index chart for the
    researched stock's Basic Industry / Industry / Sector with instant tier switching.
    """
    saved_show = bool(st.session_state.chart_settings.get("research_show_group_chart", True))
    st.session_state["research_show_grp_chart_chk"] = saved_show

    scope_opts = ["Basic Industry", "Industry", "Sector"]
    if st.session_state.get("research_grp_chart_scope") not in scope_opts:
        default_scope = "Basic Industry"
        for sc in scope_opts:
            val = str(target_class.get(sc, "") or "").strip()
            if val and val != "Unclassified":
                default_scope = sc
                break
        st.session_state["research_grp_chart_scope"] = default_scope

    active_scope = st.session_state["research_grp_chart_scope"]
    active_group_name = str(target_class.get(active_scope, "Unclassified") or "Unclassified").strip()

    gh_l, gh_scope, gh_show = st.columns([2.25, 1.55, 0.72])
    with gh_l:
        st.markdown(f"#### 📊 Sector / Industry Group Chart — **{active_group_name}** *({active_scope})*")
    with gh_scope:
        active_scope = st.radio(
            "Group Chart Scope:",
            options=scope_opts,
            horizontal=True,
            key="research_grp_chart_scope",
            label_visibility="collapsed",
        )
        active_group_name = str(target_class.get(active_scope, "Unclassified") or "Unclassified").strip()
    with gh_show:
        show_grp_chart = st.checkbox(
            "Show Chart",
            key="research_show_grp_chart_chk",
            on_change=_on_toggle_research_group_chart,
        )

    if not show_grp_chart:
        st.caption("Group chart collapsed. Check **Show Chart** above to view the Equal-Weighted Sector/Industry Index.")
        return

    if not active_group_name or active_group_name == "Unclassified":
        st.info(
            f"**{official_sym}** is currently **Unclassified** for `{active_scope}`. "
            "Switch to another tier above or sync missing classifications in the Screener tab."
        )
        return

    overrides_sig = get_overrides_signature()
    df_univ = get_full_nse_analytics_universe(overrides_sig=overrides_sig)
    if df_univ is None or df_univ.empty or active_scope not in df_univ.columns:
        st.info("NSE group universe unavailable right now to build the synthetic group chart.")
        return

    df_grp = df_univ[df_univ[active_scope] == active_group_name].copy()
    if df_grp.empty:
        st.info(f"No NSE equities found under **{active_group_name}** ({active_scope}).")
        return

    ctl_info, ctl_tf, ctl_bench = st.columns([2.1, 0.9, 1.4])
    with ctl_info:
        st.caption(
            f"🏛️ **{len(df_grp)} NSE Constituents** in **{active_group_name}** "
            f"(Top {min(15, len(df_grp))} liquid stocks equal-weighted)"
        )
    with ctl_tf:
        grp_tf = st.radio(
            "Group Chart Interval",
            options=["1 Day", "1 Week"],
            horizontal=True,
            key="research_grp_synth_tf",
            label_visibility="collapsed",
        )
    with ctl_bench:
        bench_opts = list(BENCHMARK_TICKER_MAP.keys())
        default_b = st.session_state.chart_settings.get("rs_benchmark", bench_opts[0])
        grp_bench_lbl = st.selectbox(
            "Group RS Benchmark",
            options=bench_opts,
            index=bench_opts.index(default_b) if default_b in bench_opts else 0,
            key="research_grp_synth_bench",
            label_visibility="collapsed",
        )

    med_rs = pd.to_numeric(df_grp["RS Rating"], errors="coerce").median()
    pct_50 = round(float(df_grp["Above_50SMA"].mean() * 100.0), 1) if "Above_50SMA" in df_grp.columns else np.nan
    pct_200 = round(float(df_grp["Above_200SMA"].mean() * 100.0), 1) if "Above_200SMA" in df_grp.columns else np.nan
    pct_15h = round(float((df_grp["Pct_Below_52WH"] <= 15.0).mean() * 100.0), 1) if "Pct_Below_52WH" in df_grp.columns else np.nan
    med_1w = df_grp["Perf % 1W"].median() if "Perf % 1W" in df_grp.columns else np.nan
    med_1m = df_grp["Perf % 1M"].median() if "Perf % 1M" in df_grp.columns else np.nan

    t1, t2, t3, t4, t5, t6 = st.columns(6)
    t1.metric("Group Median RS", f"{int(round(med_rs))}" if pd.notna(med_rs) else "N/A")
    t2.metric("Near 52WH (<15%)", f"{pct_15h:.0f}%" if pd.notna(pct_15h) else "N/A")
    t3.metric("> 50 SMA", f"{pct_50:.0f}%" if pd.notna(pct_50) else "N/A")
    t4.metric("> 200 SMA", f"{pct_200:.0f}%" if pd.notna(pct_200) else "N/A")
    t5.metric("Median 1W %", f"{med_1w:+.1f}%" if pd.notna(med_1w) else "N/A")
    t6.metric("Median 1M %", f"{med_1m:+.1f}%" if pd.notna(med_1m) else "N/A")

    turnover_col = "30D Close×AvgVol (₹ Cr)" if "30D Close×AvgVol (₹ Cr)" in df_grp.columns else "60D Close×AvgVol (₹ Cr)"
    sort_cols = [c for c in (turnover_col, "Market Cap (₹ Cr)") if c in df_grp.columns]
    df_liq_top = (
        df_grp.sort_values(by=sort_cols, ascending=[False] * len(sort_cols), na_position="last").head(15)
        if sort_cols
        else df_grp.head(15)
    )
    top_syms_tuple = tuple(df_liq_top["name"].astype(str).str.upper().tolist())

    cfg_synth = dict(st.session_state.chart_settings)
    cfg_synth["interval"] = grp_tf
    cfg_synth["rs_benchmark"] = grp_bench_lbl
    bench_ticker = BENCHMARK_TICKER_MAP.get(grp_bench_lbl, "^CRSLDX")
    yf_interval = "1wk" if grp_tf == "1 Week" else "1d"

    with st.spinner(f"📡 Building Equal-Weighted Index chart for {active_group_name} ({active_scope})..."):
        df_synth, df_bench, used_cnt = fetch_group_synthetic_chart_data(
            top_syms_tuple,
            period=cfg_synth.get("date_range", "1Y"),
            interval=yf_interval,
            benchmark_ticker=bench_ticker,
        )

    if not df_synth.empty:
        df_synth_plot = df_synth.copy()
        df_synth_plot["Volume"] = df_synth_plot["Volume"].fillna(0.0) * 1e7
        uid = f"res_grp_{normalize_ticker_key(active_scope).lower()}_{normalize_ticker_key(active_group_name).lower()[:20]}"
        _render_lightweight_chart(
            symbol=f"{active_group_name} (EW-{used_cnt})",
            df_full=df_synth_plot,
            df_bench=df_bench,
            earnings_dates=[],
            cfg=cfg_synth,
            rs_rating=round(med_rs) if pd.notna(med_rs) else None,
            interval_override=grp_tf,
            height=470,
            chart_uid=uid,
        )
        st.caption(
            f"📐 **Equal-Weighted Synthetic Index** built from the top **{used_cnt}** liquid NSE stocks in "
            f"**{active_group_name}** ({active_scope}, rebased to 100 · Volume pane = combined daily rupee turnover)."
        )
    else:
        st.warning("Could not fetch enough Yahoo Finance history to render the synthetic chart for this group.")


@_fragment
def _render_peer_group_fragment(official_sym, vol_period_days, wl_names):
    """
    Isolated @st.fragment for Peer Scope (Basic Industry / Industry / Sector), persisted Peer Group
    Screener Filters, Pattern Recognition Engine, Table View <-> Chart View toggle, row selection,
    Watchlist bulk-add, and Chart View pagination without re-rendering the main chart or fundamentals.
    """
    peer_level = st.session_state.get("research_peer_level", "Basic Industry")
    peer_df, _, group_name, total_peers = fetch_peer_group_table(
        official_sym, peer_level=peer_level, vol_period_days=vol_period_days
    )

    norm_sym = normalize_ticker_key(official_sym)
    norm_lvl = normalize_ticker_key(peer_level)

    # 1. Apply persisted Peer Group Screener filters FIRST (on clean raw peer_df)
    peer_filt_cfg = _get_saved_peer_filters()
    active_filt_cnt, active_filt_tags = _summarize_active_peer_filters(peer_filt_cfg)
    df_peer_filtered = (
        _apply_peer_filters(peer_df, peer_filt_cfg)
        if (peer_df is not None and not peer_df.empty and active_filt_cnt > 0)
        else (peer_df.copy() if peer_df is not None else pd.DataFrame())
    )
    filtered_count = len(df_peer_filtered)

    # 2. Enrich display badges (Watchlist dots, Circuit badges, Fundamental verdicts)
    df_p = df_peer_filtered.copy()
    if not df_p.empty:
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

        is_target_list = df_p["_is_target"].tolist() if "_is_target" in df_p.columns else [False] * len(df_p)
        df_p["name"] = [
            f"{'⭐ ' if is_t else ''}{nm}{' 🚨' if circ else ''}{(' ' + wl_dot_map[nn]) if nn in wl_dot_map else ''}".strip()
            for is_t, nm, nn, circ in zip(
                is_target_list,
                df_p["name"].tolist(),
                df_p["_norm_name"].tolist(),
                is_circuit.tolist(),
            )
        ]

    # 3. Peer-scoped Pattern Recognition Engine (off by default per stock+scope so switches stay instant)
    with st.expander(
        f"📐 Quantitative Pattern Recognition Engine — Scan {group_name} ({filtered_count} Peers)",
        expanded=False,
    ):
        st.caption(
            "Scans the active peers in this Peer Group using the shared OHLCV cache "
            "and draws detected trendlines, base channels & daily trigger arrows on Chart View and Stock Research."
        )
        c_en, c_mode = st.columns([1, 2])
        with c_en:
            peer_en_patterns = st.checkbox(
                "Enable Pattern Scan",
                value=False,
                key=f"peer_pat_en_{norm_sym}_{norm_lvl}",
            )
        with c_mode:
            peer_combo_mode = st.selectbox(
                "Match Logic:",
                options=["Match ANY Selected Pattern / Trigger", "Require Action Trigger INSIDE a Base"],
                disabled=not peer_en_patterns,
                label_visibility="collapsed",
                key="peer_pat_mode",
            )

        st.caption("🔹 **Base Structures (The Setup):**")
        col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns(5)
        with col_b1:
            peer_pat_flat = st.checkbox("📐 Flat Base (10+ Bars < 15%)", value=True, disabled=not peer_en_patterns, key="peer_pf")
        with col_b2:
            peer_pat_flag = st.checkbox("🚩 Bull Flag / Pennant", value=True, disabled=not peer_en_patterns, key="peer_pfl")
        with col_b3:
            peer_pat_asc_tri = st.checkbox("📐 Ascending Triangle", value=True, disabled=not peer_en_patterns, key="peer_pat")
        with col_b4:
            peer_pat_desc_tri = st.checkbox("🔻 Descending Triangle", value=True, disabled=not peer_en_patterns, key="peer_pdt")
        with col_b5:
            peer_pat_sym_tri = st.checkbox("🔷 Symmetrical Triangle", value=True, disabled=not peer_en_patterns, key="peer_pst")

        st.caption("⚡ **Action Triggers (Daily Entry Timing — Upper 40% Close + Range < ATR14):**")
        col_t1, col_t2, col_t3, col_t4 = st.columns(4)
        with col_t1:
            peer_pat_inside = st.checkbox("🎯 Inside Bar (NR14 + Vol Dry)", value=False, disabled=not peer_en_patterns, key="peer_pin")
        with col_t2:
            peer_pat_ema21 = st.checkbox("⚡ 21 EMA Shakeout", value=False, disabled=not peer_en_patterns, key="peer_p21")
        with col_t3:
            peer_pat_ema10 = st.checkbox("🔥 10 EMA Shakeout", value=False, disabled=not peer_en_patterns, key="peer_p10")
        with col_t4:
            peer_pat_gap_rev = st.checkbox("🔄 Gap Down Reversal", value=False, disabled=not peer_en_patterns, key="peer_pgr")

    peer_pat_config = {
        "flat": peer_pat_flat,
        "flag": peer_pat_flag,
        "asc_tri": peer_pat_asc_tri,
        "desc_tri": peer_pat_desc_tri,
        "sym_tri": peer_pat_sym_tri,
        "inside": peer_pat_inside,
        "ema21": peer_pat_ema21,
        "ema10": peer_pat_ema10,
        "gap_rev": peer_pat_gap_rev,
    }

    df_active = df_p
    pat_ran = False
    if peer_en_patterns and not df_p.empty and any(peer_pat_config.values()):
        with st.spinner(f"📐 Scanning {filtered_count} peers in {group_name} via cached OHLCV..."):
            from modules.patterns import run_pattern_engine
            df_active = run_pattern_engine(df_p, peer_pat_config, peer_combo_mode)
            pat_ran = True

    # 4. Header + Peer Scope + Compact Filter Icon + Table/Chart View Switch
    ph1, ph2, ph_filt, ph3 = st.columns([2.05, 1.28, 0.65, 1.12])
    with ph1:
        if pat_ran:
            st.markdown(
                f"#### 🏆 Peer Group — **{group_name}** "
                f"— 📐 **{len(df_active)} of {filtered_count}** Pattern Matches"
            )
        elif active_filt_cnt > 0:
            st.markdown(
                f"#### 🏆 Peer Group — **{group_name}** "
                f"— **{filtered_count} of {total_peers}** Filtered"
            )
        else:
            st.markdown(f"#### 🏆 Peer Group — **{group_name}** ({total_peers} Stocks)")
    with ph2:
        st.radio(
            "Peer Scope:",
            options=["Basic Industry", "Industry", "Sector"],
            horizontal=True,
            key="research_peer_level",
            label_visibility="collapsed",
        )
    with ph_filt:
        btn_supports_icon = "icon" in inspect.signature(st.button).parameters
        btn_lbl = f"({active_filt_cnt})" if active_filt_cnt > 0 else "Filter"
        btn_type = "primary" if active_filt_cnt > 0 else "secondary"
        btn_kwargs = {
            "type": btn_type,
            "use_container_width": True,
            "key": f"peer_open_filt_btn_{norm_sym}_{norm_lvl}",
            "help": "Screener Filters for Peer Group stocks (saved automatically across refreshes)",
        }
        if btn_supports_icon:
            btn_kwargs["icon"] = ":material/filter_alt:"
            clicked_filt = st.button(btn_lbl, **btn_kwargs)
        else:
            clicked_filt = st.button(f"🎛️ {btn_lbl}", **btn_kwargs)

        if clicked_filt:
            _seed_peer_dialog_keys(peer_filt_cfg)
            _show_peer_filters_dialog()
    with ph3:
        peer_view_mode = st.radio(
            "Display Mode:",
            options=["📋 Table View", "📈 Chart View"],
            horizontal=True,
            key="research_peer_view_mode",
            label_visibility="collapsed",
        )

    # Compact active-filter summary strip with 1-click Clear
    if active_filt_cnt > 0:
        af_l, af_r = st.columns([4.2, 0.75])
        with af_l:
            st.caption(f"🎛️ **Saved Peer Filters ({active_filt_cnt}):** " + " · ".join(active_filt_tags))
        with af_r:
            if st.button("✕ Clear", use_container_width=True, key=f"peer_clr_filt_btn_{norm_sym}_{norm_lvl}"):
                _persist_peer_filters(copy.deepcopy(DEFAULT_PEER_FILTERS))
                _rerun_app()

    if peer_df is None or peer_df.empty:
        st.info("No peer group data found for this classification.")
        return

    if df_active.empty:
        if pat_ran:
            st.warning(
                f"No peers in **{group_name}** matched the selected geometric patterns or triggers. "
                "Uncheck **Enable Pattern Scan** or loosen your Peer Filters above."
            )
        else:
            st.warning(
                f"No peers in **{group_name}** passed your saved Peer Filters. "
                "Click the **Filter** button or **✕ Clear** above to view all peers."
            )
        return

    # Full-group health metrics for context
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

    if peer_view_mode == "📈 Chart View":
        st.caption(
            f"📊 **Group Health:** #1 RS Leader: **{leader_txt}** &nbsp;|&nbsp; "
            f"Median RS: **{med_rs}** &nbsp;|&nbsp; "
            f"Peers > 50 SMA: **{above_50}/{len(peer_df)} ({pct_above_50}%)** &nbsp;|&nbsp; "
            f"Sorted by RS Rating (searched stock first)."
        )
        cg_key = f"peer_{norm_sym}_{norm_lvl}_f{active_filt_cnt}{'_pat' if pat_ran else ''}"
        render_chart_grid_body(
            df_active,
            key_prefix=cg_key,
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
            df_active,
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
                f"Peers > 50 SMA: **{above_50}/{len(peer_df)} ({pct_above_50}%)** &nbsp;|&nbsp; "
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
        if pat_ran and "Detected_Pattern" in df_active.columns:
            peer_cols.insert(4, "Detected_Pattern")
        peer_cols = [c for c in peer_cols if c in df_active.columns]

        is_one_click = peer_click_mode.startswith("🖱️")
        sel_mode = "single-row" if is_one_click else "multi-row"

        peer_event = st.dataframe(
            df_active[peer_cols],
            use_container_width=True,
            hide_index=True,
            height=430,
            on_select="rerun",
            selection_mode=sel_mode,
            column_config=get_left_aligned_column_config(peer_cols),
            key=f"research_peer_tbl_{official_sym}_{peer_level}_{sel_mode}_f{active_filt_cnt}{'_pat' if pat_ran else ''}",
        )

        sel_peers = parse_table_selection_multi(peer_event, df_active, "TV_Symbol")

        if is_one_click and len(sel_peers) == 1:
            clicked_sym = resolve_official_nse_symbol(sel_peers[0])
            if normalize_ticker_key(clicked_sym) != norm_sym:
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
    # 3. SECTOR / INDUSTRY GROUP SYNTHETIC CHART (ISOLATED @st.fragment)
    # ==========================================
    _render_sector_industry_chart_fragment(target_class, official_sym)

    st.markdown("---")

    # ==========================================
    # 4. PEER GROUP (ISOLATED @st.fragment — FILTERS / PATTERN ENGINE / TABLE / CHART)
    # ==========================================
    _render_peer_group_fragment(official_sym, vol_period_days, wl_names)
