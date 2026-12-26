from concurrent.futures import ThreadPoolExecutor
import csv
import difflib
import io
import json
import os
import random
import re
import threading
import time
from datetime import datetime, timedelta
from urllib.parse import quote
import numpy as np
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from modules.config import NSE_INDEX_REGISTRY
from modules.state import (
    get_overrides_signature,
    load_sector_overrides,
    save_sector_overrides,
)

GITHUB_TOKEN = st.secrets.get("GITHUB_TOKEN", None)

EPS_Q_ALIASES = [
    "earnings_per_share_diluted_yoy_growth_fq",
    "earnings_per_share_fq_yoy_growth",
    "earnings_per_share_diluted_yoy_growth_quarterly",
    "basic_eps_yoy_growth_fq",
]

SALES_Q_ALIASES = [
    "revenue_yoy_growth_fq",
    "total_revenue_yoy_growth_fq",
    "revenue_yoy_growth_quarterly",
    "sales_yoy_growth_fq",
]

_MASTER_SNAPSHOT_COLS = list(dict.fromkeys(
    [
        "name", "close", "change", "high", "low", "open", "volume", "market_cap_basic",
        "average_volume_10d_calc", "average_volume_30d_calc",
        "average_volume_60d_calc", "average_volume_90d_calc",
        "relative_volume_10d_calc", "ADR",
        "price_52_week_high", "price_52_week_low",
        "High.1M", "High.3M", "High.6M", "High.All",
        "EMA10", "EMA20", "EMA21", "SMA20", "SMA50", "SMA150", "SMA200",
        "exchange", "type", "industry", "sector",
        "ipo_offer_date", "offer_date", "recent_ipo_date", "ipo_date", "listing_date",
        "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y",
    ]
    + EPS_Q_ALIASES
    + SALES_Q_ALIASES
))

REIT_CLASSIFICATION = {
    "Macro": "Consumer Discretionary",
    "Sector": "Realty",
    "Industry": "Realty",
    "Basic Industry": "Real Estate Investment Trusts (REITs)",
}

_REIT_TUPLE = (
    REIT_CLASSIFICATION["Macro"],
    REIT_CLASSIFICATION["Sector"],
    REIT_CLASSIFICATION["Industry"],
    REIT_CLASSIFICATION["Basic Industry"],
)
_UNCLASS_TUPLE = ("Unclassified", "Unclassified", "Unclassified", "Unclassified")

_TV_SERIES_SUFFIX_RE = re.compile(r"\.(RR|E\d+|IV|SM|ST|BE|BZ|IT|W\d+)$", re.IGNORECASE)

# Exact normalized keys for the 22 official NSE Indices Sectors
_OFFICIAL_NSE_SECTOR_KEYS = {
    "automobile and auto components",
    "capital goods",
    "chemicals",
    "construction",
    "construction materials",
    "consumer durables",
    "consumer services",
    "diversified",
    "fast moving consumer goods",
    "financial services",
    "forest materials",
    "healthcare",
    "information technology",
    "media entertainment and publication",
    "metals and mining",
    "oil gas and consumable fuels",
    "power",
    "realty",
    "services",
    "telecommunication",
    "textiles",
    "utilities",
}

_SECTOR_ALIAS_KEYS = {
    "metals": "metals and mining",
    "metal": "metals and mining",
    "oil and gas": "oil gas and consumable fuels",
    "oil gas": "oil gas and consumable fuels",
    "it": "information technology",
    "tech": "information technology",
    "fmcg": "fast moving consumer goods",
    "auto": "automobile and auto components",
    "automobiles": "automobile and auto components",
    "telecom": "telecommunication",
    "media": "media entertainment and publication",
    "real estate": "realty",
    "pharma": "healthcare",
    "banking": "financial services",
    "finance": "financial services",
}

_INDUSTRY_ALIAS_KEYS = {
    "chemicals": ("chemicals and petrochemicals",),
}

_BASIC_INDUSTRY_ALIAS_KEYS = {
    "chemicals speciality": ("specialty chemicals", "speciality chemicals"),
    "chemicals specialty": ("specialty chemicals", "speciality chemicals"),
    "copper and copper products": ("copper",),
    "copper copper products": ("copper",),
    "industrial equipments": ("industrial products",),
    "industrial equipment": ("industrial products",),
}

_INDEX_CACHE_TTL_SEC = 21600  # 6 hours
_OHLCV_STOCK_TTL_SEC = 900    # 15 minutes
_OHLCV_BENCH_TTL_SEC = 1800   # 30 minutes
_OHLCV_MAX_ENTRIES = 1600

_THREAD_LOCAL = threading.local()


def _get_yf_http_session():
    """Returns a per-thread pooled requests.Session for fast concurrent Yahoo v8 fetches."""
    sess = getattr(_THREAD_LOCAL, "yf_session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        sess.mount("https://", adapter)
        sess.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json,text/plain,*/*",
        })
        _THREAD_LOCAL.yf_session = sess
    return sess


@st.cache_resource
def _get_ohlcv_ram_cache():
    """
    Thread-safe shared per-symbol OHLCV cache with in-flight Event deduplication.
    Eliminates duplicate downloads across tabs, re-sorts, range switches, and prefetching.
    """
    return {
        "lock": threading.Lock(),
        "store": {},     # (cache_sym, dl_period, interval) -> (ts, df)
        "inflight": {},  # (cache_sym, dl_period, interval) -> threading.Event
    }


def _norm_sym(sym):
    """Normalizes NSE/TV ticker punctuation so M_M matches M&M and BAJAJ_AUTO matches BAJAJ-AUTO."""
    clean = str(sym).replace("🚨", "").split(":")[-1].strip().upper()
    return re.sub(r"[^A-Z0-9]+", "_", clean).strip("_")


def normalize_ticker_key(sym):
    """Public normalized ticker helper for matching NSE constituents against TradingView symbols."""
    return _norm_sym(sym)


def _norm_label(text):
    """Normalizes NSE taxonomy labels (case, &/and, commas, hyphens) for canonical matching."""
    s = str(text or "").lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _resolve_alias_key(raw_key, alias_map, valid_keys):
    """Resolves a retired alias key to whichever candidate target exists in the canonical index."""
    targets = alias_map.get(raw_key)
    if not targets:
        return raw_key
    for candidate in targets:
        if candidate in valid_keys:
            return candidate
    return targets[0]


def fetch_tv_scanner(
    columns,
    filters=None,
    tickers=None,
    sort_by=None,
    sort_order="desc",
    limit=1500,
    market="india",
):
    """Direct replacement for tradingview_screener using TradingView's public scanner API."""
    url = f"https://scanner.tradingview.com/{market}/scan"
    ordered_cols = list(dict.fromkeys(columns))

    if tickers:
        symbols_payload = {"tickers": list(dict.fromkeys(tickers))}
        effective_limit = max(limit, len(symbols_payload["tickers"]))
    else:
        symbols_payload = {"query": {"types": []}, "tickers": []}
        effective_limit = limit

    payload = {
        "columns": ordered_cols,
        "options": {"lang": "en"},
        "markets": [market],
        "symbols": symbols_payload,
        "range": [0, effective_limit],
    }
    if filters:
        payload["filter"] = filters
    if sort_by:
        payload["sort"] = {"sortBy": sort_by, "sortOrder": sort_order}

    res = requests.post(
        url,
        json=payload,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Content-Type": "application/json",
        },
        timeout=20,
    )
    res.raise_for_status()
    data = res.json().get("data", [])
    if not data:
        return pd.DataFrame(columns=ordered_cols)

    df = pd.DataFrame([item["d"] for item in data], columns=ordered_cols)
    df.insert(0, "ticker", [item["s"] for item in data])
    return df


# ==========================================
# LIVE NSE INDEX CONSTITUENT RESOLVER (37 INDICES)
# ==========================================

@st.cache_resource
def _get_index_constituent_cache():
    """Shared in-memory cache that only stores successful non-empty index fetches."""
    return {}


def _fetch_tv_index_constituents(tv_index_sym):
    """Layer 1: Queries TradingView's native SYML:NSE;<INDEX> symbolset endpoint."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Content-Type": "application/json",
    }
    payload = {
        "columns": ["name", "exchange"],
        "options": {"lang": "en"},
        "markets": ["india"],
        "symbols": {"symbolset": [f"SYML:NSE;{tv_index_sym}"]},
        "range": [0, 2000],
    }

    for endpoint in (
        "https://scanner.tradingview.com/india/scan",
        "https://scanner.tradingview.com/global/scan",
    ):
        try:
            res = requests.post(endpoint, json=payload, headers=headers, timeout=12)
            if res.status_code != 200:
                continue
            rows = res.json().get("data", [])
            syms = set()
            for item in rows:
                vals = item.get("d") or []
                if len(vals) >= 2:
                    sym = str(vals[0] or "").strip().upper()
                    exc = str(vals[1] or "").strip().upper()
                    if sym and exc == "NSE" and not sym.startswith("DUMMY"):
                        syms.add(sym)
            if len(syms) >= 5:
                return syms
        except Exception:
            continue
    return set()


def _download_niftyindices_text(url):
    """Downloads text from niftyindices.com directly, falling back to public proxy if blocked."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/html,application/xhtml+xml,*/*;q=0.8",
        "Referer": "https://www.niftyindices.com/",
    }
    try:
        r = requests.get(url, headers=headers, timeout=10, allow_redirects=True)
        if r.status_code == 200 and r.text.strip():
            return r.text
        if r.status_code == 404:
            return None
    except Exception:
        pass

    try:
        proxy_url = f"https://api.allorigins.win/raw?url={quote(url, safe='')}"
        r = requests.get(proxy_url, timeout=12)
        if r.status_code == 200 and r.text.strip():
            return r.text
    except Exception:
        pass

    return None


def _parse_niftyindices_csv_symbols(csv_text):
    """Extracts equity symbols from an official niftyindices.com constituent CSV."""
    if not csv_text or "<html" in csv_text[:400].lower():
        return set()

    syms = set()
    try:
        reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
        for row in reader:
            sym = ""
            for col, val in row.items():
                if col and col.strip().lower() == "symbol":
                    sym = str(val or "").strip().upper()
                    break
            if sym and not sym.startswith("DUMMY"):
                syms.add(sym)
    except Exception:
        return set()
    return syms


def _fetch_niftyindices_constituents(csv_candidates, page_slug):
    """
    Layer 2: Tries direct niftyindices.com/IndexConstituent/*.csv filenames.
    Layer 3: Auto-discovers the CSV download link from the index's official niftyindices.com page.
    """
    for fname in csv_candidates:
        url = f"https://www.niftyindices.com/IndexConstituent/{fname}"
        txt = _download_niftyindices_text(url)
        syms = _parse_niftyindices_csv_symbols(txt)
        if len(syms) >= 5:
            return syms

    if page_slug:
        page_url = f"https://www.niftyindices.com/indices/equity/{page_slug}"
        html = _download_niftyindices_text(page_url)
        if html:
            matches = re.findall(
                r"(?:https?://(?:www\.)?niftyindices\.com)?(/IndexConstituent/[^\"'\s<>]+\.csv)",
                html,
                flags=re.IGNORECASE,
            )
            seen = set()
            for rel_path in matches:
                if rel_path in seen:
                    continue
                seen.add(rel_path)
                txt = _download_niftyindices_text(f"https://www.niftyindices.com{rel_path}")
                syms = _parse_niftyindices_csv_symbols(txt)
                if len(syms) >= 5:
                    return syms

    return set()


def get_nse_index_constituents(index_name):
    """
    Returns (normalized_symbol_set, raw_count, source_tag) for any index in NSE_INDEX_REGISTRY.
    Caches successful fetches for 6 hours; never caches transient empty failures.
    """
    meta = NSE_INDEX_REGISTRY.get(index_name)
    if not meta:
        return set(), 0, "unknown"

    cache = _get_index_constituent_cache()
    now = time.time()
    cached = cache.get(index_name)
    if cached and (now - cached[0]) < _INDEX_CACHE_TTL_SEC:
        return set(cached[1]), cached[2], cached[3]

    source_tag = "TV"
    raw_syms = _fetch_tv_index_constituents(meta["tv"])

    if not raw_syms:
        source_tag = "NSE CSV"
        raw_syms = _fetch_niftyindices_constituents(meta.get("csvs", []), meta.get("page", ""))

    if not raw_syms:
        return set(), 0, "failed"

    rename_map = load_symbol_changes_csv()
    reverse_rename = {}
    for old_s, new_s in rename_map.items():
        reverse_rename.setdefault(_norm_sym(new_s), set()).add(_norm_sym(old_s))

    norm_syms = set()
    for s in raw_syms:
        ns = _norm_sym(s)
        if not ns:
            continue
        norm_syms.add(ns)
        if s in rename_map:
            norm_syms.add(_norm_sym(rename_map[s]))
        if ns in reverse_rename:
            norm_syms.update(reverse_rename[ns])

    raw_count = len(raw_syms)
    cache[index_name] = (now, frozenset(norm_syms), raw_count, source_tag)
    return norm_syms, raw_count, source_tag


def resolve_index_filter_symbols(selected_indices, match_mode="Match ANY (OR)"):
    """
    Resolves one or more selected NSE indices into a single allowed normalized symbol set
    using either Match ANY (OR / union) or Match ALL (AND / intersection).
    Returns (allowed_norm_syms, index_stats, failed_indices).
    """
    valid_sets = []
    index_stats = []
    failed_indices = []

    for idx_name in selected_indices:
        norm_syms, raw_count, source_tag = get_nse_index_constituents(idx_name)
        if norm_syms:
            valid_sets.append(norm_syms)
            index_stats.append((idx_name, raw_count, source_tag))
        else:
            failed_indices.append(idx_name)

    if not valid_sets:
        return set(), index_stats, failed_indices

    is_and = str(match_mode).startswith("Match ALL")
    if is_and:
        if failed_indices:
            return set(), index_stats, failed_indices
        allowed = set.intersection(*valid_sets)
    else:
        allowed = set.union(*valid_sets)

    return allowed, index_stats, failed_indices


def coalesce_columns(df, col_list):
    res = pd.Series(index=df.index, dtype="float64")
    for c in col_list:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            res = res.fillna(s)
    return res


def clean_tv_date_col(val_series):
    num_s = pd.to_numeric(val_series, errors="coerce")
    num_valid = num_s.where(num_s > 0)
    dt_unix_s = pd.to_datetime(num_valid.where(num_valid <= 1e11), unit="s", errors="coerce")
    dt_unix_ms = pd.to_datetime(num_valid.where(num_valid > 1e11), unit="ms", errors="coerce")
    dt_unix = dt_unix_s.fillna(dt_unix_ms)
    dt_iso = pd.to_datetime(val_series, errors="coerce")
    dt_combined = dt_unix.fillna(dt_iso)
    return dt_combined.where(dt_combined >= pd.Timestamp("1980-01-01"), pd.NaT)


def add_clean_ipo_date_col(df):
    ipo_cols = [
        c for c in ["ipo_offer_date", "offer_date", "recent_ipo_date", "ipo_date", "listing_date"]
        if c in df.columns
    ]
    if ipo_cols:
        clean_dt_df = pd.DataFrame(index=df.index)
        for c in ipo_cols:
            clean_dt_df[c] = clean_tv_date_col(df[c])
        df["IPO_Date_DT"] = clean_dt_df.max(axis=1)
    else:
        df["IPO_Date_DT"] = pd.NaT
    df["IPO Date"] = df["IPO_Date_DT"].dt.strftime("%Y-%m-%d").fillna("N/A")
    return df


# ==========================================
# OFFICIAL 4-TIER NSE CLASSIFICATION ENGINE (CACHED + FAST)
# ==========================================

def _fetch_repo_text_file(filename):
    """Reads a repo file locally first, falling back to GitHub raw."""
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8-sig") as f:
                return f.read()
        except Exception:
            pass

    headers_list = []
    if GITHUB_TOKEN:
        headers_list.append({"User-Agent": "Mozilla/5.0", "Authorization": f"Bearer {GITHUB_TOKEN}"})
    headers_list.append({"User-Agent": "Mozilla/5.0"})

    repos = [
        "chethanshivaraju94-netizen/StockHome",
        "chethanshivaraju94-netizen/india-equities-screener-v2",
    ]
    branches = ["main", "master"]

    for repo in repos:
        for branch in branches:
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/{filename}"
            for headers in headers_list:
                try:
                    res = requests.get(url, headers=headers, timeout=8)
                    if res.status_code == 200 and res.text.strip():
                        return res.text
                except Exception:
                    pass
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def load_nse_master_csv():
    """
    Loads committed nse_stock_master.csv (symbol, company, series, isin, macro, sector, industry, basicIndustry).
    Returns {SYMBOL: {"Macro": ..., "Sector": ..., "Industry": ..., "Basic Industry": ...}}.
    """
    text = _fetch_repo_text_file("nse_stock_master.csv")
    if not text:
        return {}

    master = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        sym = (row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        macro = (row.get("macro") or "").strip() or "Unclassified"
        sector = (row.get("sector") or "").strip() or "Unclassified"
        industry = (row.get("industry") or "").strip() or "Unclassified"
        basic_ind = (row.get("basicIndustry") or row.get("basic_industry") or "").strip() or "Unclassified"

        master[sym] = {
            "Macro": macro,
            "Sector": sector,
            "Industry": industry,
            "Basic Industry": basic_ind,
        }
    return master


@st.cache_data(ttl=86400, show_spinner=False)
def load_symbol_changes_csv():
    """
    Loads committed nse_symbol_changes.csv (old, new, isin, date) and chains renames.
    Returns {OLD_SYMBOL: LATEST_SYMBOL}.
    """
    text = _fetch_repo_text_file("nse_symbol_changes.csv")
    if not text:
        return {}

    raw_map = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        old_s = (row.get("old") or "").strip().upper()
        new_s = (row.get("new") or "").strip().upper()
        if old_s and new_s and old_s != new_s:
            raw_map[old_s] = new_s

    resolved = {}
    for old_s in raw_map:
        curr = old_s
        seen = {curr}
        while curr in raw_map and raw_map[curr] not in seen:
            curr = raw_map[curr]
            seen.add(curr)
        resolved[old_s] = curr
    return resolved


@st.cache_data(ttl=86400, show_spinner=False)
def _get_static_symbol_slug_maps():
    """Cached official symbol lookup + normalized rename map for instant Screener URL generation."""
    base_master = load_nse_master_csv()
    rename_map = load_symbol_changes_csv()
    official_lookup = {_norm_sym(sym): sym for sym in base_master}
    norm_rename = dict(rename_map)
    for old_s, new_s in rename_map.items():
        norm_rename.setdefault(_norm_sym(old_s), new_s)
    return official_lookup, norm_rename


@st.cache_data(ttl=86400, show_spinner=False)
def _get_canonical_taxonomy():
    """
    Builds cached canonical lookup tables strictly restricted to NSE's official taxonomy
    from nse_stock_master.csv (+ REIT_CLASSIFICATION), excluding retired/shortened labels.
    """
    base_master = load_nse_master_csv()

    pair_to_full = {}
    basic_to_full = {}
    ind_to_parent = {}
    sec_to_macro = {}
    sec_to_ind_map = {}
    ind_to_basic_map = {}

    for entry in list(base_master.values()) + [REIT_CLASSIFICATION]:
        macro = entry.get("Macro", "Unclassified")
        sec = entry.get("Sector", "Unclassified")
        ind = entry.get("Industry", "Unclassified")
        basic = entry.get("Basic Industry", "Unclassified")

        if not sec or sec == "Unclassified":
            continue

        sec_key = _norm_label(sec)
        if sec_key not in _OFFICIAL_NSE_SECTOR_KEYS:
            continue

        sec_to_macro.setdefault(sec_key, (macro, sec))
        canon_macro, canon_sec = sec_to_macro[sec_key]

        ind_key = _norm_label(ind)
        if ind_key and ind != "Unclassified" and ind_key not in _INDUSTRY_ALIAS_KEYS:
            ind_to_parent.setdefault(ind_key, (canon_macro, canon_sec, ind))
            _, _, canon_ind = ind_to_parent[ind_key]
            sec_to_ind_map.setdefault(canon_sec, {}).setdefault(ind_key, canon_ind)
        else:
            canon_ind = "Unclassified"

        basic_key = _norm_label(basic)
        if basic_key and basic != "Unclassified" and basic_key not in _BASIC_INDUSTRY_ALIAS_KEYS:
            if canon_ind != "Unclassified":
                basic_to_full.setdefault(basic_key, (canon_macro, canon_sec, canon_ind, basic))
                pair_to_full.setdefault((ind_key, basic_key), (canon_macro, canon_sec, canon_ind, basic))
                ind_to_basic_map.setdefault(canon_ind, {}).setdefault(basic_key, basic)

    return {
        "pair_to_full": pair_to_full,
        "basic_to_full": basic_to_full,
        "ind_to_parent": ind_to_parent,
        "sec_to_macro": sec_to_macro,
        "sec_to_ind_map": sec_to_ind_map,
        "ind_to_basic_map": ind_to_basic_map,
    }


def _canonicalize_entry(entry, canon=None):
    """
    Snaps any classification dict (from CSV edge-cases, Firestore overrides, or Screener.in)
    to exact official NSE spellings so duplicate buckets never appear.
    """
    if canon is None:
        canon = _get_canonical_taxonomy()

    macro = str(entry.get("Macro", "") or "").strip()
    sec = str(entry.get("Sector", "") or "").strip()
    ind = str(entry.get("Industry", "") or "").strip()
    basic = str(entry.get("Basic Industry", "") or "").strip()

    if macro.lower() == "unclassified":
        macro = ""
    if sec.lower() == "unclassified":
        sec = ""
    if ind.lower() == "unclassified":
        ind = ""
    if basic.lower() == "unclassified":
        basic = ""

    sec_key = _SECTOR_ALIAS_KEYS.get(_norm_label(sec), _norm_label(sec))
    ind_key = _resolve_alias_key(_norm_label(ind), _INDUSTRY_ALIAS_KEYS, canon["ind_to_parent"])
    basic_key = _resolve_alias_key(_norm_label(basic), _BASIC_INDUSTRY_ALIAS_KEYS, canon["basic_to_full"])

    if ind_key and basic_key:
        hit = canon["pair_to_full"].get((ind_key, basic_key))
        if hit:
            return {"Macro": hit[0], "Sector": hit[1], "Industry": hit[2], "Basic Industry": hit[3]}

    if basic_key:
        hit = canon["basic_to_full"].get(basic_key)
        if hit:
            return {"Macro": hit[0], "Sector": hit[1], "Industry": hit[2], "Basic Industry": hit[3]}

    if ind_key:
        hit = canon["ind_to_parent"].get(ind_key)
        if hit:
            c_macro, c_sec, c_ind = hit
            c_basic = basic or "Unclassified"
            if basic_key:
                child_basics = canon["ind_to_basic_map"].get(c_ind, {})
                if basic_key in child_basics:
                    c_basic = child_basics[basic_key]
                elif child_basics:
                    close = difflib.get_close_matches(basic_key, list(child_basics.keys()), n=1, cutoff=0.82)
                    if close:
                        c_basic = child_basics[close[0]]
            return {"Macro": c_macro, "Sector": c_sec, "Industry": c_ind, "Basic Industry": c_basic}

    c_macro, c_sec = macro, sec
    if sec_key:
        hit = canon["sec_to_macro"].get(sec_key)
        if not hit:
            close_sec = difflib.get_close_matches(sec_key, list(canon["sec_to_macro"].keys()), n=1, cutoff=0.84)
            if close_sec:
                hit = canon["sec_to_macro"][close_sec[0]]
        if hit:
            c_macro, c_sec = hit

    c_ind = ind
    if c_sec and ind_key:
        child_inds = canon["sec_to_ind_map"].get(c_sec, {})
        if ind_key in child_inds:
            c_ind = child_inds[ind_key]
        elif child_inds:
            close_ind = difflib.get_close_matches(ind_key, list(child_inds.keys()), n=1, cutoff=0.82)
            if close_ind:
                c_ind = child_inds[close_ind[0]]

    c_basic = basic
    if c_ind and basic_key:
        child_basics = canon["ind_to_basic_map"].get(c_ind, {})
        if basic_key in child_basics:
            c_basic = child_basics[basic_key]
        elif child_basics:
            close_b = difflib.get_close_matches(basic_key, list(child_basics.keys()), n=1, cutoff=0.82)
            if close_b:
                c_basic = child_basics[close_b[0]]

    if basic_key and (not c_sec or c_sec not in canon["sec_to_ind_map"]):
        close_global_b = difflib.get_close_matches(basic_key, list(canon["basic_to_full"].keys()), n=1, cutoff=0.90)
        if close_global_b:
            hit = canon["basic_to_full"][close_global_b[0]]
            return {"Macro": hit[0], "Sector": hit[1], "Industry": hit[2], "Basic Industry": hit[3]}

    if ind_key and (not c_sec or c_sec not in canon["sec_to_ind_map"]):
        close_global_i = difflib.get_close_matches(ind_key, list(canon["ind_to_parent"].keys()), n=1, cutoff=0.90)
        if close_global_i:
            hit = canon["ind_to_parent"][close_global_i[0]]
            return {
                "Macro": hit[0],
                "Sector": hit[1],
                "Industry": hit[2],
                "Basic Industry": c_basic or "Unclassified",
            }

    return {
        "Macro": c_macro or "Unclassified",
        "Sector": c_sec or "Unclassified",
        "Industry": c_ind or "Unclassified",
        "Basic Industry": c_basic or "Unclassified",
    }


@st.cache_data(ttl=86400, show_spinner=False)
def _get_canonical_base_master():
    """Pre-canonicalizes nse_stock_master.csv once per day instead of on every rerun."""
    base_master = load_nse_master_csv()
    canon = _get_canonical_taxonomy()
    cleaned = {}
    for sym, entry in base_master.items():
        sec_k = _norm_label(entry.get("Sector", ""))
        ind_k = _norm_label(entry.get("Industry", ""))
        basic_k = _norm_label(entry.get("Basic Industry", ""))
        if (
            sec_k in _OFFICIAL_NSE_SECTOR_KEYS
            and ind_k not in _INDUSTRY_ALIAS_KEYS
            and basic_k not in _BASIC_INDUSTRY_ALIAS_KEYS
        ):
            cleaned[sym] = entry
        else:
            cleaned[sym] = _canonicalize_entry(entry, canon=canon)
    return cleaned


def _get_classification_bundle(overrides_dict=None):
    """
    Session-memoized classification bundle keyed on overrides signature.
    Eliminates repeated 2,500-row merges, index builds, and hierarchy sorts on every rerun.
    """
    use_session_cache = overrides_dict is None
    if overrides_dict is None:
        overrides_dict = st.session_state.get("sector_overrides")
        if overrides_dict is None:
            overrides_dict = load_sector_overrides()

    sig = get_overrides_signature(overrides_dict)
    if use_session_cache:
        cached = st.session_state.get("_cls_bundle_cache")
        if cached and cached.get("sig") == sig:
            return cached

    base_clean = _get_canonical_base_master()
    rename_map = load_symbol_changes_csv()
    canon = _get_canonical_taxonomy()

    merged = dict(base_clean)
    if isinstance(overrides_dict, dict):
        for sym, entry in overrides_dict.items():
            if not isinstance(entry, dict):
                continue
            raw_sec = str(entry.get("Sector", "")).strip()
            if not raw_sec or raw_sec == "Unclassified":
                continue
            snapped = _canonicalize_entry(entry, canon=canon)
            if snapped["Sector"] != "Unclassified":
                merged[sym.strip().upper()] = snapped

    # Flat O(1) lookup tables for ultra-fast vectorized mapping
    exact_tuple = {}
    norm_tuple = {}
    norm_master = {}
    norm_to_official = {}

    for sym, entry in merged.items():
        t4 = (
            entry.get("Macro", "Unclassified"),
            entry.get("Sector", "Unclassified"),
            entry.get("Industry", "Unclassified"),
            entry.get("Basic Industry", "Unclassified"),
        )
        exact_tuple[sym] = t4
        nsym = _norm_sym(sym)
        norm_tuple.setdefault(nsym, t4)
        norm_master[nsym] = entry
        norm_to_official.setdefault(nsym, sym)

    norm_rename = {}
    for old_s, new_s in rename_map.items():
        n_old = _norm_sym(old_s)
        norm_rename[n_old] = new_s
        target_t4 = exact_tuple.get(new_s) or norm_tuple.get(_norm_sym(new_s))
        if target_t4:
            exact_tuple.setdefault(old_s, target_t4)
            norm_tuple.setdefault(n_old, target_t4)

    # Dynamic cascading hierarchy
    sectors_set = set()
    industries_set = set()
    basic_set = set()
    sector_to_industries = {}
    sector_to_basic = {}
    industry_to_basic = {}

    for entry in list(merged.values()) + [REIT_CLASSIFICATION]:
        sec = entry.get("Sector", "Unclassified")
        ind = entry.get("Industry", "Unclassified")
        basic = entry.get("Basic Industry", "Unclassified")

        if sec and sec != "Unclassified":
            sectors_set.add(sec)
            sector_to_industries.setdefault(sec, set())
            sector_to_basic.setdefault(sec, set())
            if ind and ind != "Unclassified":
                sector_to_industries[sec].add(ind)
            if basic and basic != "Unclassified":
                sector_to_basic[sec].add(basic)

        if ind and ind != "Unclassified":
            industries_set.add(ind)
            industry_to_basic.setdefault(ind, set())
            if basic and basic != "Unclassified":
                industry_to_basic[ind].add(basic)

        if basic and basic != "Unclassified":
            basic_set.add(basic)

    hierarchy = {
        "sectors": sorted(sectors_set),
        "all_industries": sorted(industries_set),
        "all_basic_industries": sorted(basic_set),
        "sector_to_industries": {k: sorted(v) for k, v in sector_to_industries.items()},
        "sector_to_basic": {k: sorted(v) for k, v in sector_to_basic.items()},
        "industry_to_basic": {k: sorted(v) for k, v in industry_to_basic.items()},
    }

    bundle = {
        "sig": sig,
        "merged": merged,
        "rename_map": rename_map,
        "exact_tuple": exact_tuple,
        "norm_tuple": norm_tuple,
        "norm_master": norm_master,
        "norm_rename": norm_rename,
        "norm_to_official": norm_to_official,
        "hierarchy": hierarchy,
    }
    if use_session_cache:
        st.session_state["_cls_bundle_cache"] = bundle
    return bundle


def get_merged_classification_master(overrides_dict=None):
    """Returns (merged_master, rename_map) from the session-cached bundle."""
    bundle = _get_classification_bundle(overrides_dict)
    return bundle["merged"], bundle["rename_map"]


def _build_symbol_lookup_indexes(merged_master, rename_map):
    """Builds exact + normalized symbol lookup maps."""
    norm_master = {}
    norm_to_official = {}
    for sym, entry in merged_master.items():
        nsym = _norm_sym(sym)
        norm_master[nsym] = entry
        norm_to_official.setdefault(nsym, sym)

    norm_rename = {}
    for old_s, new_s in rename_map.items():
        norm_rename[_norm_sym(old_s)] = new_s

    return norm_master, norm_rename, norm_to_official


def _lookup_symbol_entry(raw_sym, merged_master, rename_map, norm_master, norm_rename):
    """Resolves .RR REITs, exact symbols, renamed symbols, and TV underscore-normalized symbols."""
    sym = str(raw_sym).replace("🚨", "").split(":")[-1].strip().upper()
    if not sym:
        return None

    if sym.endswith(".RR"):
        return REIT_CLASSIFICATION

    if sym in merged_master:
        return merged_master[sym]

    renamed = rename_map.get(sym)
    if renamed and renamed in merged_master:
        return merged_master[renamed]

    nsym = _norm_sym(sym)
    if nsym in norm_master:
        return norm_master[nsym]

    renamed_norm = norm_rename.get(nsym)
    if renamed_norm:
        if renamed_norm in merged_master:
            return merged_master[renamed_norm]
        if _norm_sym(renamed_norm) in norm_master:
            return norm_master[_norm_sym(renamed_norm)]

    return None


def get_screener_symbol(raw_sym, official_lookup=None, rename_map=None):
    """
    Converts a TradingView/NSE symbol into a clean Screener.in URL slug:
      - Strips .RR / .E1 / .E2 / .IV series suffixes
      - Restores exact official NSE punctuation via nse_stock_master.csv (M_M -> M&M, BAJAJ_AUTO -> BAJAJ-AUTO)
      - Resolves renamed symbols (ZOMATO -> ETERNAL)
    """
    sym = str(raw_sym).replace("🚨", "").split(":")[-1].strip().upper()
    if not sym:
        return ""

    stripped = _TV_SERIES_SUFFIX_RE.sub("", sym)

    if rename_map:
        if stripped in rename_map:
            stripped = rename_map[stripped]
        elif _norm_sym(stripped) in rename_map:
            stripped = rename_map[_norm_sym(stripped)]

    if official_lookup:
        nsym = _norm_sym(stripped)
        if nsym in official_lookup:
            return official_lookup[nsym]

    return stripped


def build_screener_url(raw_sym, official_lookup=None, rename_map=None):
    """Builds a 404-safe Screener.in company URL."""
    if official_lookup is None or rename_map is None:
        official_lookup, rename_map = _get_static_symbol_slug_maps()
    slug = get_screener_symbol(raw_sym, official_lookup=official_lookup, rename_map=rename_map)
    if not slug:
        return "https://www.screener.in/"
    return f"https://www.screener.in/company/{quote(slug, safe='&-')}/"


def build_screener_url_series(name_series):
    """Fast cached helper to generate 404-safe Screener.in URLs for Screener & Watchlist tables."""
    official_lookup, norm_rename = _get_static_symbol_slug_maps()
    urls = [
        build_screener_url(x, official_lookup=official_lookup, rename_map=norm_rename)
        for x in name_series.tolist()
    ]
    return pd.Series(urls, index=name_series.index)


def get_classification_hierarchy(overrides_dict=None):
    """Returns cached dynamic cascading hierarchy dictionaries from the official NSE master."""
    return _get_classification_bundle(overrides_dict)["hierarchy"]


def apply_sector_industry_mapping(df):
    """
    Ultra-fast O(1) dictionary mapper for official 4-tier NSE classification (Macro, Sector, Industry, Basic Industry).
    """
    if df.empty or "name" not in df.columns:
        return df

    bundle = _get_classification_bundle()
    exact_tuple = bundle["exact_tuple"]
    norm_tuple = bundle["norm_tuple"]

    macros = []
    sectors = []
    industries = []
    basics = []

    for raw_val in df["name"].tolist():
        s = str(raw_val or "")
        if "🚨" in s:
            s = s.replace("🚨", "")
        if ":" in s:
            s = s.rsplit(":", 1)[-1]
        sym = s.strip().upper()

        if not sym:
            t4 = _UNCLASS_TUPLE
        elif sym.endswith(".RR"):
            t4 = _REIT_TUPLE
        else:
            t4 = exact_tuple.get(sym)
            if t4 is None:
                nsym = re.sub(r"[^A-Z0-9]+", "_", sym).strip("_")
                t4 = norm_tuple.get(nsym, _UNCLASS_TUPLE)

        macros.append(t4[0])
        sectors.append(t4[1])
        industries.append(t4[2])
        basics.append(t4[3])

    df["Macro"] = macros
    df["Sector"] = sectors
    df["Industry"] = industries
    df["Basic Industry"] = basics
    return df


# ==========================================
# UNIFIED CACHED NSE MASTER SNAPSHOT ENGINE
# ==========================================

@st.cache_data(ttl=600, show_spinner=False)
def get_master_nse_snapshot():
    """
    Single unified full-NSE TradingView scan shared across Screener, Sector & Industry Analysis,
    Stock Research & Peers, Watchlists, and Tradebook live prices.
    Returns (df_snapshot, rs_rating_map).
    """
    try:
        df = fetch_tv_scanner(
            columns=_MASTER_SNAPSHOT_COLS,
            filters=[
                {"left": "exchange", "operation": "equal", "right": "NSE"},
                {"left": "type", "operation": "equal", "right": "stock"},
            ],
            sort_by="market_cap_basic",
            sort_order="desc",
            limit=5000,
            market="india",
        )
    except Exception:
        return pd.DataFrame(), {}

    if df.empty:
        return pd.DataFrame(), {}

    df = df[df["exchange"] == "NSE"].copy()
    if "type" in df.columns:
        df = df[df["type"] == "stock"]
    df = df.drop_duplicates(subset=["name"], keep="first")

    num_cols = [
        "close", "change", "high", "low", "open", "volume", "market_cap_basic",
        "average_volume_10d_calc", "average_volume_30d_calc",
        "average_volume_60d_calc", "average_volume_90d_calc",
        "relative_volume_10d_calc", "ADR",
        "price_52_week_high", "price_52_week_low",
        "High.1M", "High.3M", "High.6M", "High.All",
        "EMA10", "EMA20", "EMA21", "SMA20", "SMA50", "SMA150", "SMA200",
        "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[df["close"] > 0].copy()
    if df.empty:
        return pd.DataFrame(), {}

    # Compute stable full-NSE 1-99 IBD RS Ratings on active stocks (vol > 0 or avg30 > 0)
    active_mask = (df["volume"].fillna(0) > 0) | (df["average_volume_30d_calc"].fillna(0) > 0)
    df_active = df[active_mask]

    p3 = df_active["Perf.3M"]
    p6 = df_active["Perf.6M"]
    p12 = df_active["Perf.Y"]

    f3 = (1.0 + p3 / 100.0).where(p3.notna()).clip(lower=0.001)
    f6 = (1.0 + p6 / 100.0).where(p6.notna()).clip(lower=0.001)
    f12 = (1.0 + p12 / 100.0).where(p12.notna()).clip(lower=0.001)

    r_q4 = f3 - 1.0
    r_q3 = (f6 / f3) - 1.0
    r_q12 = (f12 / f6).pow(0.5) - 1.0

    w_q4 = r_q4.notna().astype(float) * 0.40
    w_q3 = r_q3.notna().astype(float) * 0.20
    w_q12 = r_q12.notna().astype(float) * 0.40

    total_w = w_q4 + w_q3 + w_q12
    weighted_sum = (
        r_q4.fillna(0.0) * w_q4
        + r_q3.fillna(0.0) * w_q3
        + r_q12.fillna(0.0) * w_q12
    )
    raw_score = (weighted_sum / total_w.where(total_w > 0)).where(r_q4.notna())
    rs_pct = raw_score.rank(pct=True, na_option="keep")
    rs_int = ((rs_pct * 98.0) + 1.0).round().clip(lower=1, upper=99)

    rs_map = {}
    for sym_raw, score in zip(df_active["name"].tolist(), rs_int.tolist()):
        if pd.notna(score):
            sym = str(sym_raw).strip().upper()
            val = int(score)
            rs_map[sym] = val
            rs_map.setdefault(_norm_sym(sym), val)

    names_upper = df["name"].astype(str).str.upper()
    df["_norm_name"] = [re.sub(r"[^A-Z0-9]+", "_", s).strip("_") for s in names_upper.tolist()]
    df["RS Rating"] = (
        names_upper.map(rs_map)
        .fillna(df["_norm_name"].map(rs_map))
        .astype("Int64")
    )

    df["Close"] = df["close"].round(2)
    df["Change %"] = df["change"].round(2)
    df["ADR_pct"] = ((df["ADR"] / df["close"]) * 100.0).round(2)
    df["ADR %"] = df["ADR_pct"]
    df["Market Cap (₹ Cr)"] = (df["market_cap_basic"] / 10_000_000).round(2)
    df["30D Close×AvgVol (₹ Cr)"] = ((df["close"] * df["average_volume_30d_calc"]) / 10_000_000).round(2)
    df["60D Close×AvgVol (₹ Cr)"] = ((df["close"] * df["average_volume_60d_calc"]) / 10_000_000).round(2)
    df["Rel Vol"] = df["relative_volume_10d_calc"].round(2)
    df["EPS Q YoY %"] = coalesce_columns(df, EPS_Q_ALIASES).round(2)
    df["Sales Q YoY %"] = coalesce_columns(df, SALES_Q_ALIASES).round(2)
    df = add_clean_ipo_date_col(df)

    for tv_c, disp_c in [
        ("Perf.W", "Perf % 1W"), ("Perf.1M", "Perf % 1M"),
        ("Perf.3M", "Perf % 3M"), ("Perf.6M", "Perf % 6M"),
        ("Perf.YTD", "Perf % YTD"), ("Perf.Y", "Perf % 1Y"),
    ]:
        df[disp_c] = df[tv_c].round(2) if tv_c in df.columns else np.nan

    hi52 = df["price_52_week_high"].where(df["price_52_week_high"] > 0)
    df["Pct_Below_52WH"] = (((hi52 - df["close"]) / hi52) * 100.0).clip(lower=0.0).round(2)

    ema21_ref = df["EMA21"].fillna(df["EMA20"]) if "EMA21" in df.columns else df.get("EMA20")
    df["Above_21EMA"] = (df["close"] > ema21_ref) & ema21_ref.notna()
    df["Above_20SMA"] = (df["close"] > df["SMA20"]) & df["SMA20"].notna()
    df["Above_50SMA"] = (df["close"] > df["SMA50"]) & df["SMA50"].notna()
    df["Above_200SMA"] = (df["close"] > df["SMA200"]) & df["SMA200"].notna()

    df["TV_Symbol"] = df["exchange"] + ":" + df["name"]
    df["TV_Link"] = "https://www.tradingview.com/chart/?symbol=" + df["TV_Symbol"]
    df["Screener_Link"] = build_screener_url_series(df["name"])

    return df.reset_index(drop=True), rs_map


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_extra_nse_columns(extra_cols_tuple):
    """Fetches only non-standard custom MA columns if the user picks a length not in the core snapshot."""
    if not extra_cols_tuple:
        return pd.DataFrame()
    cols = ["name"] + list(extra_cols_tuple)
    try:
        df_ex = fetch_tv_scanner(
            columns=cols,
            filters=[
                {"left": "exchange", "operation": "equal", "right": "NSE"},
                {"left": "type", "operation": "equal", "right": "stock"},
            ],
            sort_by="market_cap_basic",
            sort_order="desc",
            limit=5000,
            market="india",
        )
        if not df_ex.empty:
            df_ex = df_ex.drop_duplicates(subset=["name"], keep="first")
            for c in extra_cols_tuple:
                if c in df_ex.columns:
                    df_ex[c] = pd.to_numeric(df_ex[c], errors="coerce")
        return df_ex[["name"] + [c for c in extra_cols_tuple if c in df_ex.columns]]
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_tv_tickers_cached(tv_tickers_tuple, select_cols_tuple):
    """Cached targeted TradingView fetch for non-NSE/BSE/REIT tickers not in the NSE stock snapshot."""
    if not tv_tickers_tuple:
        return pd.DataFrame()
    try:
        return fetch_tv_scanner(
            columns=list(select_cols_tuple),
            tickers=list(tv_tickers_tuple),
            limit=max(len(tv_tickers_tuple) * 2, 200),
            market="india",
        )
    except Exception:
        return pd.DataFrame()


def get_nse_rs_rating_map():
    """Returns the full-NSE 1-99 IBD RS Rating map directly from the unified cached snapshot."""
    _, rs_map = get_master_nse_snapshot()
    return rs_map


def get_live_prices_for_tickers(tickers_list):
    """
    Fast live price lookup for Tradebook open positions.
    Reads NSE stocks directly from the unified snapshot; only queries TV for missing/BSE tickers.
    """
    if not tickers_list:
        return {}

    df_snap, _ = get_master_nse_snapshot()
    live_price_map = {}

    if not df_snap.empty:
        for sym, cl in zip(df_snap["name"].tolist(), df_snap["close"].tolist()):
            if pd.notna(cl) and cl > 0:
                s_up = str(sym).strip().upper()
                f_cl = float(cl)
                live_price_map[f"NSE:{s_up}"] = f_cl
                live_price_map[s_up] = f_cl

    missing_tv = []
    for raw_t in tickers_list:
        t_clean = str(raw_t).strip().upper()
        if not t_clean or t_clean in live_price_map:
            continue
        bare = t_clean.split(":")[-1]
        if bare in live_price_map and not t_clean.startswith("BSE:"):
            live_price_map[t_clean] = live_price_map[bare]
            continue
        if ":" in t_clean:
            missing_tv.append(t_clean)
        else:
            missing_tv.extend([f"NSE:{t_clean}", f"BSE:{t_clean}"])

    if missing_tv:
        df_extra = _fetch_tv_tickers_cached(
            tuple(sorted(set(missing_tv))),
            ("name", "close", "exchange"),
        )
        if not df_extra.empty:
            for _, r in df_extra.iterrows():
                sym = str(r.get("name", "")).strip().upper()
                exc = str(r.get("exchange", "")).strip().upper()
                p = pd.to_numeric(r.get("close"), errors="coerce")
                if pd.notna(p) and p > 0:
                    live_price_map[f"{exc}:{sym}"] = float(p)
                    live_price_map.setdefault(sym, float(p))

    return live_price_map


def clear_live_market_caches():
    """Clears live TradingView, per-symbol OHLCV RAM cache, and Streamlit caches."""
    try:
        ram = _get_ohlcv_ram_cache()
        with ram["lock"]:
            ram["store"].clear()
    except Exception:
        pass

    for fn in (
        get_master_nse_snapshot,
        _fetch_extra_nse_columns,
        _fetch_tv_tickers_cached,
        fetch_stock_chart_data,
        fetch_group_synthetic_chart_data,
    ):
        try:
            fn.clear()
        except Exception:
            pass


def _make_screener_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.screener.in/",
    })
    return session


def _fetch_screener_page(url, session=None):
    """Fetches a public Screener.in HTML page with Retry-After backoff on 429 and proxy fallback."""
    sess = session or _make_screener_session()
    last_status = None

    for attempt in range(2):
        try:
            r = sess.get(url, timeout=10, allow_redirects=True)
            last_status = r.status_code
            if r.status_code == 200 and r.text:
                return r.text, 200
            if r.status_code == 404:
                return None, 404
            if r.status_code == 429 and attempt == 0:
                retry_hdr = r.headers.get("Retry-After")
                try:
                    wait_s = min(max(float(retry_hdr), 2.0), 12.0)
                except (TypeError, ValueError):
                    wait_s = 4.0
                time.sleep(wait_s + random.uniform(0.3, 1.0))
                continue
            break
        except requests.RequestException:
            last_status = "network_error"
            break

    if last_status != 404:
        try:
            proxy_url = f"https://api.allorigins.win/raw?url={quote(url, safe='')}"
            r = requests.get(proxy_url, timeout=12)
            if r.status_code == 200 and r.text and "<html" in r.text.lower():
                return r.text, 200
        except Exception:
            pass

    return None, last_status


def _fetch_market_code_title(market_path, session=None, code_cache=None):
    """Fallback: reads the official NSE tier name from Screener's /market/INxx/... heading."""
    if code_cache is not None and market_path in code_cache:
        return code_cache[market_path]

    url = f"https://www.screener.in{market_path}"
    html, status = _fetch_screener_page(url, session=session)
    title_text = ""
    if status == 200 and html:
        soup = BeautifulSoup(html, "html.parser")
        h1 = soup.find("h1")
        if h1:
            title_text = h1.get_text(" ", strip=True)
            title_text = re.sub(r"\s+Companies$", "", title_text, flags=re.IGNORECASE).strip()

    if code_cache is not None:
        code_cache[market_path] = title_text
    return title_text


def _extract_screener_market_links(soup):
    """Extracts /market/IN... classification links from Screener #peers (or full page fallback)."""
    def _scan(container):
        found = {}
        codes = {}
        if not container:
            return found, codes
        for a in container.find_all("a", href=True):
            href = a["href"].strip()
            m = re.search(r"/market/(IN[0-9A-Z/]+)", href, re.IGNORECASE)
            if not m:
                continue
            segments = [p for p in m.group(1).strip("/").split("/") if p]
            depth = len(segments)
            label = a.get_text(" ", strip=True)
            if label and 1 <= depth <= 4:
                found.setdefault(depth, label)
                for d in range(1, depth + 1):
                    codes.setdefault(d, "/market/" + "/".join(segments[:d]) + "/")
        return found, codes

    by_depth, code_paths = _scan(soup.find(id="peers"))
    if not by_depth:
        by_depth, code_paths = _scan(soup)
    return by_depth, code_paths


def scrape_screener_classification(symbol, canon=None, session=None, code_cache=None):
    """
    Extracts official 4-tier NSE classification from Screener.in Peer Comparison breadcrumbs
    and snaps all 4 levels to exact official nse_stock_master.csv spellings.
    Returns (result_dict, status_message, is_definitive_miss).
    """
    if canon is None:
        canon = _get_canonical_taxonomy()

    clean_sym = get_screener_symbol(symbol)
    encoded_sym = quote(clean_sym, safe="&-")

    by_depth = {}
    code_paths = {}
    saw_valid_company_page = False
    saw_404 = False
    last_status = None

    for path in (f"/company/{encoded_sym}/", f"/company/{encoded_sym}/consolidated/"):
        html, status = _fetch_screener_page(f"https://www.screener.in{path}", session=session)
        last_status = status
        if status == 404:
            saw_404 = True
            continue
        if status != 200 or not html:
            continue

        soup = BeautifulSoup(html, "html.parser")
        if soup.find(id="peers") or soup.find(id="top-ratios") or soup.find(id="company-info"):
            saw_valid_company_page = True

        found_depth, found_codes = _extract_screener_market_links(soup)
        if found_depth:
            by_depth, code_paths = found_depth, found_codes
            break

    if not by_depth:
        if saw_valid_company_page:
            return None, "No NSE classification links on Screener page", True
        if saw_404 and last_status == 404:
            return None, "Not found on Screener.in (404)", True
        return None, f"Temporary/rate-limit response ({last_status}) — will retry", False

    raw_entry = {
        "Macro": by_depth.get(1, "").strip(),
        "Sector": by_depth.get(2, "").strip(),
        "Industry": by_depth.get(3, "").strip(),
        "Basic Industry": by_depth.get(4, "").strip(),
    }

    snapped = _canonicalize_entry(raw_entry, canon=canon)

    if snapped["Sector"] == "Unclassified" and 2 in code_paths:
        raw_entry["Sector"] = _fetch_market_code_title(code_paths[2], session=session, code_cache=code_cache)
    if snapped["Macro"] == "Unclassified" and 1 in code_paths:
        raw_entry["Macro"] = _fetch_market_code_title(code_paths[1], session=session, code_cache=code_cache)
    if snapped["Industry"] == "Unclassified" and 3 in code_paths:
        raw_entry["Industry"] = _fetch_market_code_title(code_paths[3], session=session, code_cache=code_cache)

    snapped = _canonicalize_entry(raw_entry, canon=canon)

    if snapped["Sector"] == "Unclassified":
        return None, "Could not resolve official NSE Sector from Screener links", True

    return {
        "Macro": snapped["Macro"],
        "Sector": snapped["Sector"],
        "Industry": snapped["Industry"],
        "Basic Industry": snapped["Basic Industry"],
        "source": "screener",
        "updated_on": time.strftime("%Y-%m-%d"),
    }, "ok", False


def sync_missing_classifications(
    symbols,
    overrides_dict=None,
    max_batch=50,
    force=False,
    status_log=None,
    progress_bar=None,
    checkpoint_every=15,
):
    """
    Self-healing updater for newly listed / SME / unmapped NSE tickers.
    Set max_batch=None (or <=0) to sync ALL eligible symbols in one click.
    Checkpoints progress to Firestore every `checkpoint_every` stocks and pauses cleanly on sustained rate-limits.
    """
    if overrides_dict is None:
        overrides_dict = st.session_state.get("sector_overrides", {})
    if not isinstance(overrides_dict, dict):
        overrides_dict = {}

    canon = _get_canonical_taxonomy()
    session = _make_screener_session()
    code_cache = {}

    today_dt = datetime.now()
    today_str = today_dt.strftime("%Y-%m-%d")

    eligible = []
    skipped_cooldown = 0
    for s in symbols:
        sym = str(s).replace("🚨", "").split(":")[-1].strip().upper()
        if not sym or sym in eligible or sym.endswith(".RR"):
            continue
        existing = overrides_dict.get(sym, {})
        if isinstance(existing, dict) and existing.get("Sector") and existing.get("Sector") != "Unclassified":
            continue
        if not force and isinstance(existing, dict) and existing.get("not_found_on"):
            try:
                last_try = datetime.strptime(existing["not_found_on"], "%Y-%m-%d")
                if today_dt - last_try < timedelta(days=7):
                    skipped_cooldown += 1
                    continue
            except Exception:
                pass
        eligible.append(sym)

    batch = eligible if (max_batch is None or max_batch <= 0) else eligible[:max_batch]
    total_batch = len(batch)
    resolved_cnt = 0
    missed_cnt = 0
    transient_cnt = 0
    consecutive_transient = 0
    paused_for_rate_limit = False
    dirty = False

    for idx, sym in enumerate(batch, 1):
        if status_log:
            status_log.write(f"🔎 [{idx}/{total_batch}] Looking up **{sym}** on Screener.in...")

        result, msg, is_definitive = scrape_screener_classification(
            sym,
            canon=canon,
            session=session,
            code_cache=code_cache,
        )
        if result:
            overrides_dict[sym] = result
            resolved_cnt += 1
            consecutive_transient = 0
            dirty = True
            if status_log:
                status_log.write(
                    f"  ✅ **{sym}** → {result['Sector']} › {result['Industry']} › {result['Basic Industry']}"
                )
        elif is_definitive:
            overrides_dict[sym] = {"not_found_on": today_str}
            missed_cnt += 1
            consecutive_transient = 0
            dirty = True
            if status_log:
                status_log.write(f"  ⚪ **{sym}** — {msg} (recheck in 7d)")
        else:
            transient_cnt += 1
            consecutive_transient += 1
            if status_log:
                status_log.write(f"  ⚠️ **{sym}** — {msg}")

        if progress_bar is not None and total_batch > 0:
            progress_bar.progress(idx / total_batch)

        if dirty and (idx % checkpoint_every == 0):
            st.session_state.sector_overrides = overrides_dict
            save_sector_overrides(overrides_dict)
            dirty = False
            if status_log:
                status_log.write(f"💾 Checkpoint saved to Firestore ({resolved_cnt} resolved so far).")

        if consecutive_transient >= 3:
            paused_for_rate_limit = True
            if status_log:
                status_log.warning(
                    "⚠️ Screener.in rate-limiting detected (3 consecutive temporary errors). "
                    "Paused safely with all progress saved — wait 1–2 minutes and click Sync again."
                )
            break

        if idx < total_batch:
            time.sleep(random.uniform(0.7, 1.2))

    if dirty:
        st.session_state.sector_overrides = overrides_dict
        save_sector_overrides(overrides_dict)

    processed = resolved_cnt + missed_cnt + transient_cnt
    return {
        "attempted": processed,
        "resolved": resolved_cnt,
        "missed": missed_cnt,
        "transient": transient_cnt,
        "remaining": max(0, len(eligible) - processed),
        "skipped_cooldown": skipped_cooldown,
        "paused_for_rate_limit": paused_for_rate_limit,
    }


@st.cache_data(ttl=43200, show_spinner=False)
def get_nse_circuit_bands():
    symbol_to_band = {}
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json, text/plain, */*",
        }
        session = requests.Session()
        session.headers.update(headers)
        session.get("https://www.nseindia.com", timeout=5)
        url = "https://www.nseindia.com/api/equity-stockIndices?index=SECURITIES%20IN%20F%26O"
        res = session.get(url, timeout=6)
        if res.status_code == 200:
            data = res.json()
            for row in data.get("data", []):
                sym = str(row.get("symbol", "")).strip().upper()
                band_val = str(row.get("priceBand", "")).strip()
                if sym and band_val:
                    symbol_to_band[sym] = band_val
    except Exception:
        pass
    return symbol_to_band


def fetch_excel_file(filename):
    if os.path.exists(filename):
        return filename
    headers_list = []
    if GITHUB_TOKEN:
        headers_list.append({"User-Agent": "Mozilla/5.0", "Authorization": f"Bearer {GITHUB_TOKEN}"})
    headers_list.append({"User-Agent": "Mozilla/5.0"})

    repos = [
        "chethanshivaraju94-netizen/nse-market-monitor",
        "chethanshivaraju94-netizen/India-equities-screener",
        "chethanshivaraju94-netizen/StockHome",
    ]
    branches = ["main", "master"]

    for repo in repos:
        for branch in branches:
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/{filename}"
            for headers in headers_list:
                try:
                    res = requests.get(url, headers=headers, timeout=10)
                    if res.status_code == 200:
                        return io.BytesIO(res.content)
                except Exception:
                    pass
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_monitor_data():
    file_source = fetch_excel_file("NSE_Market_Monitor.xlsx")
    if file_source is None:
        return pd.DataFrame()
    try:
        df = pd.read_excel(file_source, sheet_name=0)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def load_sector_monitor_data():
    file_source = fetch_excel_file("NSE_Sector_Monitor.xlsx")
    if file_source is None:
        return pd.DataFrame(), pd.DataFrame()
    try:
        xls = pd.ExcelFile(file_source)
        df_heat = pd.read_excel(xls, sheet_name="Heatmap") if "Heatmap" in xls.sheet_names else pd.DataFrame()
        df_rot = pd.read_excel(xls, sheet_name="Rotation Tracker") if "Rotation Tracker" in xls.sheet_names else pd.DataFrame()
        if "Date" in df_rot.columns:
            df_rot["Date"] = pd.to_datetime(df_rot["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        return df_heat, df_rot
    except Exception:
        return pd.DataFrame(), pd.DataFrame()


def fetch_screener_data(exchanges, min_mcap, vol_period_days, ma_columns_to_fetch, limit_rows):
    """
    Slices Screener data directly from the unified cached NSE snapshot in memory (~10 ms).
    Only queries TradingView if the user selects an unusual custom MA length outside the core snapshot.
    """
    df_snap, _ = get_master_nse_snapshot()
    if df_snap.empty:
        return pd.DataFrame()

    min_mcap_inr = float(min_mcap) * 10_000_000
    df = df_snap[df_snap["market_cap_basic"].fillna(0) >= min_mcap_inr].copy()

    missing_cols = [c for c in (ma_columns_to_fetch or []) if c and c not in df.columns]
    if missing_cols:
        df_ex = _fetch_extra_nse_columns(tuple(sorted(set(missing_cols))))
        if not df_ex.empty:
            df = df.merge(df_ex, on="name", how="left")

    df = df.sort_values(by="volume", ascending=False, na_position="last").head(int(limit_rows)).reset_index(drop=True)
    df = apply_sector_industry_mapping(df)
    return df


def fetch_watchlist_enrichMENT(symbol_list):
    """
    Enriches watchlist tickers directly from the unified cached NSE snapshot.
    Only performs a targeted cached TradingView request for symbols missing from the NSE snapshot (e.g. BSE/ETFs).
    """
    if not symbol_list:
        return pd.DataFrame()

    df_snap, _ = get_master_nse_snapshot()
    norm_targets = []
    raw_by_norm = {}
    for s in symbol_list:
        s_clean = str(s).strip().upper()
        if not s_clean:
            continue
        ns = _norm_sym(s_clean)
        norm_targets.append(ns)
        raw_by_norm.setdefault(ns, s_clean if ":" in s_clean else f"NSE:{s_clean}")

    frames = []
    found_norms = set()

    if not df_snap.empty and norm_targets:
        sub = df_snap[df_snap["_norm_name"].isin(set(norm_targets))].copy()
        if not sub.empty:
            frames.append(sub)
            found_norms.update(sub["_norm_name"].tolist())

    missing_tv = [
        raw_by_norm[ns]
        for ns in dict.fromkeys(norm_targets)
        if ns not in found_norms
    ]

    if missing_tv:
        select_cols = tuple(
            ["name", "close", "change", "high", "low", "open", "ADR", "market_cap_basic",
             "exchange", "industry", "sector",
             "ipo_offer_date", "offer_date", "recent_ipo_date", "ipo_date", "listing_date",
             "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y"]
            + EPS_Q_ALIASES + SALES_Q_ALIASES
        )
        df_extra = _fetch_tv_tickers_cached(tuple(sorted(set(missing_tv))), select_cols)
        if not df_extra.empty:
            for c in ["close", "change", "high", "low", "open", "ADR", "market_cap_basic"]:
                if c in df_extra.columns:
                    df_extra[c] = pd.to_numeric(df_extra[c], errors="coerce")
            df_extra["ADR_pct"] = ((df_extra["ADR"] / df_extra["close"]) * 100).round(2)
            df_extra["Close"] = df_extra["close"].round(2)
            df_extra["Change %"] = df_extra["change"].round(2)
            df_extra["Market Cap (₹ Cr)"] = (df_extra["market_cap_basic"] / 10_000_000).round(2)
            df_extra["EPS Q YoY %"] = coalesce_columns(df_extra, EPS_Q_ALIASES).round(2)
            df_extra["Sales Q YoY %"] = coalesce_columns(df_extra, SALES_Q_ALIASES).round(2)
            df_extra = add_clean_ipo_date_col(df_extra)
            for tv_c, disp_c in [
                ("Perf.W", "Perf % 1W"), ("Perf.1M", "Perf % 1M"),
                ("Perf.3M", "Perf % 3M"), ("Perf.6M", "Perf % 6M"),
                ("Perf.YTD", "Perf % YTD"), ("Perf.Y", "Perf % 1Y"),
            ]:
                if tv_c in df_extra.columns:
                    df_extra[disp_c] = pd.to_numeric(df_extra[tv_c], errors="coerce").round(2)
            df_extra = df_extra.drop_duplicates(subset=["name"], keep="first")
            frames.append(df_extra)

    if not frames:
        return pd.DataFrame()

    df_out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["name"], keep="first")
    df_out = apply_sector_industry_mapping(df_out)
    return df_out


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_nifty500_yf_on_date(date_str):
    """Cached single-date Yahoo Finance fallback so Tradebook never re-fetches historical dates."""
    try:
        dt_obj = pd.to_datetime(date_str)
        p_start = int(dt_obj.timestamp())
        p_end = p_start + 86400 * 4
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/^CRSLDX?period1={p_start}&period2={p_end}&interval=1d"
        res = _get_yf_http_session().get(url, timeout=5)
        if res.status_code == 200:
            data = res.json()
            quotes = data["chart"]["result"][0]["indicators"]["quote"][0]["close"]
            for q in quotes:
                if q is not None and q > 0:
                    return float(q)
    except Exception:
        pass
    return 23700.0


def fetch_nifty500_close_on_date(date_str, df_mm=None):
    try:
        if df_mm is not None and not df_mm.empty and "Date" in df_mm.columns and "Nifty 500 Close" in df_mm.columns:
            match = df_mm[df_mm["Date"] == date_str]
            if not match.empty:
                val = pd.to_numeric(match.iloc[0]["Nifty 500 Close"], errors="coerce")
                if pd.notna(val) and val > 0:
                    return float(val)
    except Exception:
        pass
    return _fetch_nifty500_yf_on_date(str(date_str))


@st.cache_data(ttl=900, show_spinner=False)
def fetch_historical_data_yf_v7(symbols_tuple, period="3mo"):
    tickers = []
    sym_map = {}
    for s in symbols_tuple:
        clean = str(s).split(":")[-1].strip().upper()
        yf_t = f"{clean}.BO" if "BSE" in str(s).upper() else f"{clean}.NS"
        tickers.append(yf_t)
        sym_map[yf_t] = s

    data_dict = {}
    if not tickers:
        return data_dict, sym_map

    data = yf.download(tickers, period=period, progress=False)

    if data.empty:
        return data_dict, sym_map

    if len(tickers) == 1:
        df_t = data.dropna(how="all")
        if not df_t.empty:
            data_dict[tickers[0]] = df_t
    else:
        for t in tickers:
            try:
                df_t = pd.DataFrame()
                if "Open" in data: df_t["Open"] = data["Open"][t]
                if "High" in data: df_t["High"] = data["High"][t]
                if "Low" in data: df_t["Low"] = data["Low"][t]
                if "Close" in data: df_t["Close"] = data["Close"][t]
                if "Volume" in data: df_t["Volume"] = data["Volume"][t]

                df_t = df_t.dropna(how="all")
                if not df_t.empty:
                    data_dict[t] = df_t
            except Exception:
                pass

    return data_dict, sym_map


# ==========================================
# STOCK RESEARCH, OHLCV CACHE & PEER ENGINE
# ==========================================

BENCHMARK_TICKER_MAP = {
    "Nifty 500 (^CRSLDX)": "^CRSLDX",
    "Nifty MidSmallcap 400": "NIFTYMIDSML400_AUTO",
    "Nifty 50 (^NSEI)": "^NSEI",
    "Nifty Midcap 150 ETF (MID150BEES)": "MID150BEES.NS",
    "Nifty Smallcap 250 ETF (HDFCSML250)": "HDFCSML250.NS",
    "Nifty Bank (^NSEBANK)": "^NSEBANK",
    "None": None,
}


@st.cache_data(ttl=86400, show_spinner=False)
def get_nse_stock_directory():
    """Returns {SYMBOL: Company Name} from nse_stock_master.csv for instant autocomplete search."""
    text = _fetch_repo_text_file("nse_stock_master.csv")
    directory = {}
    if text:
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            sym = (row.get("symbol") or "").strip().upper()
            comp = (row.get("company") or "").strip()
            if sym:
                directory[sym] = comp or sym
    return directory


def resolve_official_nse_symbol(raw_sym):
    """Maps any TV/NSE symbol (e.g. M_M, BAJAJ_AUTO, ZOMATO) to official NSE symbol (M&M, BAJAJ-AUTO, ETERNAL)."""
    official_lookup, norm_rename = _get_static_symbol_slug_maps()
    return get_screener_symbol(raw_sym, official_lookup=official_lookup, rename_map=norm_rename)


def _to_tv_nse_ticker(sym):
    """Converts official NSE symbol (M&M, BAJAJ-AUTO) to TradingView ticker (NSE:M_M, NSE:BAJAJ_AUTO)."""
    clean = str(sym).replace("🚨", "").split(":")[-1].strip().upper()
    tv_sym = re.sub(r"[^A-Z0-9.]+", "_", clean).strip("_")
    return f"NSE:{tv_sym}"


def _flatten_yf_df(df):
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    out = out[keep].dropna(subset=["Close"])
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _normalize_dl_period(period, interval):
    """Maps UI range strings (3M/6M/1Y -> 2y, 2Y/3Y -> 3y) so range toggles hit the same RAM cache."""
    p = str(period or "1Y").upper()
    if interval == "1wk":
        return "10y" if p == "5Y" else "5y"
    if p == "5Y":
        return "10y"
    if p in ("2Y", "3Y"):
        return "3y"
    return "2y"


def _fetch_yf_v8_ohlcv(yf_ticker, dl_period="2y", interval="1d"):
    """
    Fast direct Yahoo Finance v8 JSON chart fetcher with split/dividend auto-adjustment
    and IST calendar-date alignment. Falls back to yfinance.download() if unavailable.
    """
    sess = _get_yf_http_session()
    enc_t = quote(str(yf_ticker), safe="")

    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{enc_t}?range={dl_period}&interval={interval}&includePrePost=false"
        try:
            res = sess.get(url, timeout=6)
            if res.status_code != 200:
                continue
            payload = res.json()
            results = (payload.get("chart") or {}).get("result") or []
            if not results:
                continue
            r0 = results[0]
            timestamps = r0.get("timestamp") or []
            if not timestamps:
                continue
            ind = r0.get("indicators") or {}
            q_list = ind.get("quote") or []
            if not q_list:
                continue
            q0 = q_list[0]

            closes = np.asarray(q0.get("close") or [], dtype=np.float64)
            opens = np.asarray(q0.get("open") or [], dtype=np.float64)
            highs = np.asarray(q0.get("high") or [], dtype=np.float64)
            lows = np.asarray(q0.get("low") or [], dtype=np.float64)
            vols = np.asarray(q0.get("volume") or [], dtype=np.float64)

            n = len(timestamps)
            if len(closes) != n or n == 0:
                continue

            # Apply split/dividend adjustment ratio to match yf.download(..., auto_adjust=True)
            adj_list = (ind.get("adjclose") or [{}])[0].get("adjclose")
            if adj_list is not None and len(adj_list) == n:
                adj = np.asarray(adj_list, dtype=np.float64)
                valid_ratio = np.isfinite(closes) & (closes > 0) & np.isfinite(adj) & (adj > 0)
                ratio = np.where(valid_ratio, adj / np.where(valid_ratio, closes, 1.0), 1.0)
                opens = opens * ratio
                highs = highs * ratio
                lows = lows * ratio
                closes = np.where(valid_ratio, adj, closes)

            idx = (
                pd.to_datetime(timestamps, unit="s", utc=True)
                .tz_convert("Asia/Kolkata")
                .tz_localize(None)
                .normalize()
            )

            df = pd.DataFrame(
                {
                    "Open": opens,
                    "High": highs,
                    "Low": lows,
                    "Close": closes,
                    "Volume": np.where(np.isfinite(vols), vols, 0.0),
                },
                index=idx,
            )
            df = df.dropna(subset=["Close"])
            if df.empty:
                continue
            df["Open"] = df["Open"].fillna(df["Close"])
            df["High"] = np.maximum.reduce([df["High"].fillna(df["Close"]).to_numpy(), df["Open"].to_numpy(), df["Close"].to_numpy()])
            df["Low"] = np.minimum.reduce([df["Low"].fillna(df["Close"]).to_numpy(), df["Open"].to_numpy(), df["Close"].to_numpy()])
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if not df.empty:
                return df
        except Exception:
            continue

    # Reliable fallback to yfinance if direct v8 fails
    try:
        raw = yf.download(yf_ticker, period=dl_period, interval=interval, progress=False, auto_adjust=True)
        return _flatten_yf_df(raw)
    except Exception:
        return pd.DataFrame()


def _get_or_fetch_ohlcv_ram(cache_key, fetch_fn, ttl_sec):
    """
    Thread-safe per-symbol RAM cache lookup with in-flight Event deduplication.
    Never holds the lock during network I/O.
    """
    ram = _get_ohlcv_ram_cache()
    now = time.time()

    with ram["lock"]:
        hit = ram["store"].get(cache_key)
        if hit is not None and (now - hit[0]) < ttl_sec:
            return hit[1]
        wait_ev = ram["inflight"].get(cache_key)
        if wait_ev is None:
            my_ev = threading.Event()
            ram["inflight"][cache_key] = my_ev
        else:
            my_ev = None

    # Another thread (e.g., background prefetcher) is already fetching this exact symbol
    if wait_ev is not None:
        wait_ev.wait(timeout=12.0)
        with ram["lock"]:
            hit = ram["store"].get(cache_key)
            if hit is not None:
                return hit[1]
        # If the other thread failed, try once directly
        try:
            df_retry = fetch_fn()
        except Exception:
            df_retry = pd.DataFrame()
        if df_retry is not None and not df_retry.empty:
            with ram["lock"]:
                ram["store"][cache_key] = (time.time(), df_retry)
        return df_retry if df_retry is not None else pd.DataFrame()

    # We own the fetch for this key
    df_res = pd.DataFrame()
    try:
        df_res = fetch_fn()
        if df_res is None:
            df_res = pd.DataFrame()
    except Exception:
        df_res = pd.DataFrame()
    finally:
        with ram["lock"]:
            if not df_res.empty:
                ram["store"][cache_key] = (time.time(), df_res)
                if len(ram["store"]) > _OHLCV_MAX_ENTRIES:
                    oldest = sorted(ram["store"].items(), key=lambda kv: kv[1][0])[:300]
                    for old_k, _ in oldest:
                        ram["store"].pop(old_k, None)
            ram["inflight"].pop(cache_key, None)
            my_ev.set()

    return df_res


def _fetch_midsmallcap400_df(dl_period="5y", interval="1d"):
    """
    3-layer resolver for Nifty MidSmallcap 400 benchmark closes:
      1. Direct Yahoo Finance index candidates
      2. Official niftyindices.com historical closes API
      3. Guaranteed 66/34 Midcap 150 + Smallcap 250 ETF composite
    """
    for cand in ("NIFTYMIDSML400.NS", "^NIFTYMIDSML400", "NIFTY_MIDSML_400.NS"):
        df_c = _fetch_yf_v8_ohlcv(cand, dl_period=dl_period, interval=interval)
        if len(df_c) >= 40:
            return df_c

    try:
        years_back = 10 if dl_period == "10y" else 5
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=years_back * 366)
        cinfo = json.dumps({
            "name": "NIFTY MIDSMALLCAP 400",
            "startDate": start_dt.strftime("%d-%b-%Y"),
            "endDate": end_dt.strftime("%d-%b-%Y"),
            "indexName": "NIFTY MIDSMALLCAP 400",
        })
        r = _get_yf_http_session().post(
            "https://www.niftyindices.com/Backpage.aspx/getHistoricaldatatabletoString",
            json={"cinfo": cinfo},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "Referer": "https://www.niftyindices.com/reports/historical-data",
            },
            timeout=6,
        )
        if r.status_code == 200:
            raw_d = r.json().get("d")
            records = json.loads(raw_d) if isinstance(raw_d, str) else raw_d
            if isinstance(records, list) and len(records) >= 40:
                rows = []
                for rec in records:
                    dt_v = pd.to_datetime(rec.get("HistoricalDate"), errors="coerce")
                    cl_v = pd.to_numeric(rec.get("CLOSE"), errors="coerce")
                    if pd.notna(dt_v) and pd.notna(cl_v) and cl_v > 0:
                        rows.append((dt_v, float(cl_v)))
                if len(rows) >= 40:
                    df_ni = pd.DataFrame(rows, columns=["Date", "Close"]).set_index("Date").sort_index()
                    df_ni = df_ni[~df_ni.index.duplicated(keep="last")]
                    if interval == "1wk":
                        df_ni = df_ni.resample("W-MON").last().dropna()
                    return df_ni
    except Exception:
        pass

    try:
        df_mid = _fetch_yf_v8_ohlcv("MID150BEES.NS", dl_period=dl_period, interval=interval)
        df_sml = _fetch_yf_v8_ohlcv("HDFCSML250.NS", dl_period=dl_period, interval=interval)
        if not df_mid.empty and not df_sml.empty:
            mid_ret = df_mid["Close"].pct_change().fillna(0.0)
            sml_ret = df_sml["Close"].pct_change().reindex(mid_ret.index)
            blended_ret = mid_ret.where(sml_ret.isna(), 0.66 * mid_ret + 0.34 * sml_ret)
            comp_close = 100.0 * (1.0 + blended_ret).cumprod()
            return pd.DataFrame({"Close": comp_close})
        if not df_mid.empty:
            return df_mid[["Close"]]
    except Exception:
        pass

    return pd.DataFrame()


def _fetch_benchmark_ohlcv_raw(benchmark_ticker, dl_period, interval):
    """Thread-safe benchmark OHLCV fetcher backed by the shared per-symbol RAM cache."""
    if not benchmark_ticker:
        return pd.DataFrame()
    cache_key = (f"BENCH:{benchmark_ticker}", dl_period, interval)

    def _loader():
        if benchmark_ticker == "NIFTYMIDSML400_AUTO":
            return _fetch_midsmallcap400_df(dl_period=dl_period, interval=interval)
        return _fetch_yf_v8_ohlcv(benchmark_ticker, dl_period=dl_period, interval=interval)

    return _get_or_fetch_ohlcv_ram(cache_key, _loader, ttl_sec=_OHLCV_BENCH_TTL_SEC)


def _fetch_single_nse_stock_ram(official_sym, dl_period, interval):
    """Thread-safe single-stock OHLCV lookup backed by the shared per-symbol RAM cache."""
    if not official_sym:
        return pd.DataFrame()
    cache_key = (f"SYM:{official_sym}", dl_period, interval)

    def _loader():
        yf_primary = f"{official_sym}.NS"
        df_s = _fetch_yf_v8_ohlcv(yf_primary, dl_period=dl_period, interval=interval)
        if not df_s.empty:
            return df_s
        yf_fb = f"{_norm_sym(official_sym)}.NS"
        if yf_fb != yf_primary:
            return _fetch_yf_v8_ohlcv(yf_fb, dl_period=dl_period, interval=interval)
        return pd.DataFrame()

    return _get_or_fetch_ohlcv_ram(cache_key, _loader, ttl_sec=_OHLCV_STOCK_TTL_SEC)


def fetch_benchmark_ohlcv(benchmark_ticker="^CRSLDX", period="2y", interval="1d"):
    """Shared per-symbol RAM-cached benchmark fetcher for Chart View grids and Research charts."""
    if not benchmark_ticker:
        return pd.DataFrame()
    dl_period = _normalize_dl_period(period, interval)
    return _fetch_benchmark_ohlcv_raw(benchmark_ticker, dl_period, interval)


def fetch_batch_chart_ohlcv(symbols_tuple, period="2y", interval="1d"):
    """
    Fetches OHLCV for a page of NSE stocks using the shared per-symbol RAM cache.
    Only uncached tickers hit the network (concurrently via pooled Yahoo v8 JSON).
    """
    if not symbols_tuple:
        return {}

    dl_period = _normalize_dl_period(period, interval)
    official_syms = list(dict.fromkeys([
        resolve_official_nse_symbol(s) for s in symbols_tuple if s
    ]))
    official_syms = [s for s in official_syms if s]
    if not official_syms:
        return {}

    # Fast RAM pass first
    ram = _get_ohlcv_ram_cache()
    now = time.time()
    out = {}
    missing = []
    with ram["lock"]:
        for sym in official_syms:
            hit = ram["store"].get((f"SYM:{sym}", dl_period, interval))
            if hit is not None and (now - hit[0]) < _OHLCV_STOCK_TTL_SEC:
                out[sym] = hit[1]
            else:
                missing.append(sym)

    if not missing:
        return out

    workers = min(8, len(missing))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_fetch_single_nse_stock_ram, sym, dl_period, interval): sym
            for sym in missing
        }
        for fut, sym in futs.items():
            try:
                df_s = fut.result()
                if df_s is not None and not df_s.empty:
                    out[sym] = df_s
            except Exception:
                continue

    return out


def fetch_grid_page_data(
    symbols_tuple,
    period="6M",
    interval="1d",
    benchmark_ticker="^CRSLDX",
    include_benchmark=True,
):
    """
    Simultaneously retrieves page stocks AND the active RS benchmark from the shared
    per-symbol RAM cache, fetching any uncached symbols + benchmark concurrently in one pool.
    Returns (ohlcv_map, df_bench, cache_misses_count).
    """
    dl_period = _normalize_dl_period(period, interval)
    official_syms = list(dict.fromkeys([
        resolve_official_nse_symbol(s) for s in (symbols_tuple or ()) if s
    ]))
    official_syms = [s for s in official_syms if s]

    ram = _get_ohlcv_ram_cache()
    now = time.time()
    out = {}
    missing_syms = []
    bench_cached = None
    need_bench = bool(include_benchmark and benchmark_ticker)

    with ram["lock"]:
        for sym in official_syms:
            hit = ram["store"].get((f"SYM:{sym}", dl_period, interval))
            if hit is not None and (now - hit[0]) < _OHLCV_STOCK_TTL_SEC:
                out[sym] = hit[1]
            else:
                missing_syms.append(sym)

        if need_bench:
            b_hit = ram["store"].get((f"BENCH:{benchmark_ticker}", dl_period, interval))
            if b_hit is not None and (now - b_hit[0]) < _OHLCV_BENCH_TTL_SEC:
                bench_cached = b_hit[1]
                need_bench = False

    total_misses = len(missing_syms) + (1 if need_bench else 0)
    if total_misses == 0:
        return out, (bench_cached if bench_cached is not None else pd.DataFrame()), 0

    workers = min(8, total_misses)
    df_bench = bench_cached if bench_cached is not None else pd.DataFrame()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        stock_futs = {
            pool.submit(_fetch_single_nse_stock_ram, sym, dl_period, interval): sym
            for sym in missing_syms
        }
        bench_fut = (
            pool.submit(_fetch_benchmark_ohlcv_raw, benchmark_ticker, dl_period, interval)
            if need_bench
            else None
        )

        for fut, sym in stock_futs.items():
            try:
                df_s = fut.result()
                if df_s is not None and not df_s.empty:
                    out[sym] = df_s
            except Exception:
                continue

        if bench_fut is not None:
            try:
                df_bench = bench_fut.result()
            except Exception:
                df_bench = pd.DataFrame()

    return out, df_bench, total_misses


def prefetch_chart_ohlcv_async(
    symbols,
    period="6M",
    interval="1d",
    benchmark_ticker="^CRSLDX",
    include_benchmark=True,
    max_symbols=16,
):
    """
    Non-blocking silent background prefetcher that warms the shared per-symbol OHLCV RAM cache
    while the user is reading Table View (Page 1) or Chart View (Next Page).
    Skips symbols already fresh in cache or already in-flight.
    """
    if not symbols:
        return

    dl_period = _normalize_dl_period(period, interval)
    official_syms = []
    for raw_s in list(symbols)[:max_symbols]:
        if not raw_s:
            continue
        off = resolve_official_nse_symbol(raw_s)
        if off and off not in official_syms:
            official_syms.append(off)

    if not official_syms and not (include_benchmark and benchmark_ticker):
        return

    ram = _get_ohlcv_ram_cache()
    now = time.time()
    to_warm = []
    warm_bench = False

    with ram["lock"]:
        for sym in official_syms:
            k = (f"SYM:{sym}", dl_period, interval)
            hit = ram["store"].get(k)
            if (hit is None or (now - hit[0]) >= _OHLCV_STOCK_TTL_SEC) and k not in ram["inflight"]:
                to_warm.append(sym)
        if include_benchmark and benchmark_ticker:
            bk = (f"BENCH:{benchmark_ticker}", dl_period, interval)
            bh = ram["store"].get(bk)
            if (bh is None or (now - bh[0]) >= _OHLCV_BENCH_TTL_SEC) and bk not in ram["inflight"]:
                warm_bench = True

    if not to_warm and not warm_bench:
        return

    def _bg_worker():
        try:
            workers = min(6, len(to_warm) + (1 if warm_bench else 0))
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                if warm_bench:
                    pool.submit(_fetch_benchmark_ohlcv_raw, benchmark_ticker, dl_period, interval)
                for sym in to_warm:
                    pool.submit(_fetch_single_nse_stock_ram, sym, dl_period, interval)
        except Exception:
            pass

    t = threading.Thread(target=_bg_worker, daemon=True)
    t.start()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_stock_chart_data(
    symbol,
    period="5y",
    interval="1d",
    benchmark_ticker="^CRSLDX",
    include_earnings=True,
):
    """
    Concurrently fetches multi-year OHLCV (5Y Daily / 10Y Weekly), benchmark closes,
    and optional earnings dates via ThreadPoolExecutor for fast Stock Research loads.
    """
    official_sym = resolve_official_nse_symbol(symbol)
    yf_sym = f"{official_sym}.NS"
    dl_period = "10y" if interval == "1wk" else ("10y" if period == "5Y" else "5y")

    def _job_stock():
        return _fetch_single_nse_stock_ram(official_sym, dl_period, interval)

    def _job_earnings():
        if not include_earnings:
            return []
        try:
            tk = yf.Ticker(yf_sym)
            ed = tk.get_earnings_dates(limit=16)
            if ed is not None and not ed.empty:
                idx = ed.index
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                return [pd.Timestamp(d).normalize() for d in idx]
        except Exception:
            pass
        return []

    def _job_bench():
        if not benchmark_ticker:
            return pd.DataFrame()
        return _fetch_benchmark_ohlcv_raw(benchmark_ticker, dl_period, interval)

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_stock = pool.submit(_job_stock)
        fut_bench = pool.submit(_job_bench)
        fut_earn = pool.submit(_job_earnings)

        df_stock = fut_stock.result()
        df_bench = fut_bench.result() if not df_stock.empty else pd.DataFrame()
        earnings_dates = fut_earn.result() if not df_stock.empty else []

    return df_stock, df_bench, earnings_dates


def _parse_screener_data_table(section):
    """Parses a Screener.in <table class='data-table'> into (periods_list, {row_label_lower: [floats]})."""
    if not section:
        return [], {}
    table = section.find("table", class_="data-table")
    if not table:
        return [], {}

    headers = [th.get_text(" ", strip=True) for th in table.find_all("th")]
    if len(headers) < 2:
        return [], {}
    periods = headers[1:]

    rows_map = {}
    tbody = table.find("tbody") or table
    for tr in tbody.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        raw_label = tds[0].get_text(" ", strip=True)
        label = re.sub(r"\s*\+\s*$", "", raw_label).strip().lower()
        vals = []
        for td in tds[1 : 1 + len(periods)]:
            txt = td.get_text(" ", strip=True).replace(",", "").replace("%", "")
            try:
                vals.append(float(txt))
            except ValueError:
                vals.append(None)
        if label:
            rows_map[label] = vals
    return periods, rows_map


def _pick_row(rows_map, candidates):
    for key in candidates:
        if key in rows_map:
            return rows_map[key]
    for key in candidates:
        for k, v in rows_map.items():
            if k.startswith(key):
                return v
    return []


def _pct_growth(curr, prev):
    if curr is None or prev is None or pd.isna(curr) or pd.isna(prev) or prev == 0:
        return None
    return round(((curr - prev) / abs(prev)) * 100.0, 2)


def _fmt_period_short(p_str):
    m = re.match(r"^([A-Za-z]{3})\s+(\d{4})$", str(p_str).strip())
    if m:
        return f"{m.group(1)}-{m.group(2)[-2:]}"
    return str(p_str).strip()


def _format_share_count(shares):
    if not shares or pd.isna(shares) or shares <= 0:
        return "N/A"
    shares = float(shares)
    if shares >= 1e7:
        return f"{shares / 1e7:.2f} Cr sh"
    if shares >= 1e6:
        return f"{shares / 1e6:.2f}M sh"
    return f"{shares:,.0f} sh"


def _parse_numeric_str(text):
    if not text:
        return None
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(text))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _clean_screener_prose(text):
    """Strips Screener footnote brackets like [1], [2] and normalizes whitespace."""
    if not text:
        return ""
    cleaned = re.sub(r"\[\s*\d+\s*\]", "", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_yf_bs_yoy_map(bs_df, lag):
    """Computes Inventory YoY% and Receivables YoY% keyed by 'Mon-YY' from a yfinance balance sheet."""
    inv_map, rec_map = {}, {}
    if bs_df is None or bs_df.empty:
        return inv_map, rec_map

    cols_sorted = sorted(bs_df.columns)
    row_lookup = {str(idx).strip().lower(): idx for idx in bs_df.index}

    def _find_series(names):
        for n in names:
            if n in row_lookup:
                return bs_df.loc[row_lookup[n], cols_sorted]
        return None

    inv_s = _find_series(["inventory", "inventories"])
    rec_s = _find_series(["accounts receivable", "receivables", "gross accounts receivable"])

    for i, dt_col in enumerate(cols_sorted):
        if i < lag:
            continue
        lbl = pd.Timestamp(dt_col).strftime("%b-%y")
        if inv_s is not None:
            inv_map[lbl] = _pct_growth(inv_s.iloc[i], inv_s.iloc[i - lag])
        if rec_s is not None:
            rec_map[lbl] = _pct_growth(rec_s.iloc[i], rec_s.iloc[i - lag])

    return inv_map, rec_map


def _parse_screener_growth_matrix(soup):
    """Parses Screener.in's 4 Compounded Growth / ROE ranges tables into a compact DataFrame."""
    tables = soup.select("table.ranges-table")
    if not tables:
        return pd.DataFrame()

    rows = []
    for tbl in tables:
        th = tbl.find("th")
        if not th:
            continue
        title = th.get_text(" ", strip=True)
        entry = {"Metric": title}
        for tr in tbl.find_all("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) >= 2:
                k = tds[0].get_text(" ", strip=True).rstrip(":")
                v = tds[1].get_text(" ", strip=True)
                if "10" in k:
                    entry["10Y"] = v
                elif "5" in k:
                    entry["5Y"] = v
                elif "3" in k:
                    entry["3Y"] = v
                else:
                    entry["TTM / 1Y"] = v
        if len(entry) > 1:
            rows.append(entry)

    if not rows:
        return pd.DataFrame()
    df_m = pd.DataFrame(rows)
    cols = [c for c in ["Metric", "10Y", "5Y", "3Y", "TTM / 1Y"] if c in df_m.columns]
    return df_m[cols].fillna("—")


def _parse_screener_documents(soup):
    """Extracts direct clickable Annual Report and Concall (PPT / Transcript) links from Screener #documents."""
    docs = {"annual_reports": [], "concalls": []}
    doc_sec = soup.find(id="documents")
    if not doc_sec:
        return docs

    def _abs_url(href):
        if not href:
            return ""
        href = href.strip()
        if href.startswith("/"):
            return f"https://www.screener.in{href}"
        return href

    ar_container = doc_sec.select_one(".annual-reports")
    if ar_container:
        for a in ar_container.find_all("a", href=True)[:4]:
            label = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
            url = _abs_url(a["href"])
            if label and url.startswith("http"):
                docs["annual_reports"].append((label, url))

    cc_container = doc_sec.select_one(".concalls")
    if cc_container:
        for li in cc_container.find_all("li")[:5]:
            date_el = li.find("div", class_="nowrap")
            period_txt = date_el.get_text(" ", strip=True) if date_el else ""
            links = []
            for a in li.find_all("a", href=True):
                ltxt = a.get_text(" ", strip=True)
                lurl = _abs_url(a["href"])
                if ltxt.lower() in ("transcript", "ppt", "notes", "rec") and lurl.startswith("http"):
                    links.append((ltxt, lurl))
            if period_txt and links:
                docs["concalls"].append((period_txt, links))

    return docs


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_company_and_fundamentals(symbol):
    """
    Concurrently fetches TradingView metadata (Free Float), Yahoo Finance profile/balance sheets,
    and Screener.in financials/filings via ThreadPoolExecutor for ~50% faster Research loads.
    """
    official_sym = resolve_official_nse_symbol(symbol)
    yf_sym = f"{official_sym}.NS"
    tv_ticker = _to_tv_nse_ticker(official_sym)
    encoded_sym = quote(official_sym, safe="&-")

    result = {
        "company_name": official_sym,
        "about": "",
        "key_points": [],
        "pros": [],
        "cons": [],
        "website": "",
        "free_float_str": "N/A",
        "opm_basis": "OPM %",
        "ratios": {},
        "growth_matrix_df": pd.DataFrame(),
        "documents": {"annual_reports": [], "concalls": []},
        "quarterly_df": pd.DataFrame(),
        "annual_df": pd.DataFrame(),
        "shareholding_df": pd.DataFrame(),
    }

    def _job_tv():
        try:
            df_tv = fetch_tv_scanner(
                columns=["description", "float_shares_outstanding", "total_shares_outstanding_fundamental"],
                tickers=[tv_ticker],
                limit=5,
                market="india",
            )
            if not df_tv.empty:
                r = df_tv.iloc[0]
                desc = str(r.get("description") or "").strip()
                fl = pd.to_numeric(r.get("float_shares_outstanding"), errors="coerce")
                return desc, fl
        except Exception:
            pass
        return "", np.nan

    def _job_yf():
        out = {"name": "", "about": "", "website": "", "float_sh": None, "inv_a": {}, "rec_a": {}, "inv_q": {}, "rec_q": {}}
        try:
            tk = yf.Ticker(yf_sym)
            info = tk.info or {}
            out["name"] = info.get("longName") or info.get("shortName") or ""
            out["about"] = (info.get("longBusinessSummary") or "").strip()
            out["website"] = info.get("website") or ""
            out["float_sh"] = info.get("floatShares")
            try:
                out["inv_a"], out["rec_a"] = _extract_yf_bs_yoy_map(tk.balance_sheet, lag=1)
            except Exception:
                pass
            try:
                out["inv_q"], out["rec_q"] = _extract_yf_bs_yoy_map(tk.quarterly_balance_sheet, lag=4)
            except Exception:
                pass
        except Exception:
            pass
        return out

    def _job_screener():
        session = _make_screener_session()
        for path in (f"/company/{encoded_sym}/consolidated/", f"/company/{encoded_sym}/"):
            html, status = _fetch_screener_page(f"https://www.screener.in{path}", session=session)
            if status == 200 and html:
                cand = BeautifulSoup(html, "html.parser")
                if cand.find(id="quarters") or cand.find(id="profit-loss"):
                    return cand
        return None

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_tv = pool.submit(_job_tv)
        fut_yf = pool.submit(_job_yf)
        fut_sc = pool.submit(_job_screener)

        tv_desc, tv_fl = fut_tv.result()
        yf_res = fut_yf.result()
        soup = fut_sc.result()

    if tv_desc:
        result["company_name"] = tv_desc
    if pd.notna(tv_fl) and tv_fl > 0:
        result["free_float_str"] = _format_share_count(tv_fl)

    if result["company_name"] == official_sym and yf_res["name"]:
        result["company_name"] = yf_res["name"]
    if yf_res["about"]:
        result["about"] = yf_res["about"]
    if yf_res["website"]:
        result["website"] = yf_res["website"]
    if result["free_float_str"] == "N/A" and yf_res["float_sh"] and yf_res["float_sh"] > 0:
        result["free_float_str"] = _format_share_count(yf_res["float_sh"])

    inv_q_map, rec_q_map = yf_res["inv_q"], yf_res["rec_q"]
    inv_a_map, rec_a_map = yf_res["inv_a"], yf_res["rec_a"]

    if soup:
        about_div = soup.select_one(".company-profile .about p") or soup.select_one(".about p")
        sc_about = _clean_screener_prose(about_div.get_text(" ", strip=True)) if about_div else ""
        if not result["about"] and sc_about:
            result["about"] = sc_about

        comm_div = soup.select_one(".company-profile .commentary")
        if comm_div:
            raw_pts = []
            for el in comm_div.find_all(["p", "li"]):
                pt = _clean_screener_prose(el.get_text(" ", strip=True))
                if pt and len(pt) > 15 and pt not in raw_pts:
                    raw_pts.append(pt)
            if not raw_pts:
                pt = _clean_screener_prose(comm_div.get_text(" ", strip=True))
                if pt:
                    raw_pts.append(pt)
            result["key_points"] = raw_pts[:6]

        if not result["website"]:
            for a in soup.select(".company-links a[href]"):
                href = a.get("href", "").strip()
                if href.startswith("http") and "bseindia" not in href and "nseindia" not in href:
                    result["website"] = href
                    break

        result["pros"] = [_clean_screener_prose(li.get_text(" ", strip=True)) for li in soup.select("#analysis .pros li")]
        result["cons"] = [_clean_screener_prose(li.get_text(" ", strip=True)) for li in soup.select("#analysis .cons li")]
        result["growth_matrix_df"] = _parse_screener_growth_matrix(soup)
        result["documents"] = _parse_screener_documents(soup)

        top_ratios = soup.find(id="top-ratios")
        if top_ratios:
            for li in top_ratios.find_all("li"):
                k_el = li.find("span", class_="name")
                v_el = li.find("span", class_="nowrap")
                if k_el and v_el:
                    k_txt = k_el.get_text(" ", strip=True)
                    v_txt = re.sub(r"\s+", " ", v_el.get_text(" ", strip=True))
                    if k_txt and v_txt:
                        result["ratios"][k_txt] = v_txt

        q_periods, q_rows = _parse_screener_data_table(soup.find(id="quarters"))
        used_ebit = False
        if q_periods:
            sales_q = _pick_row(q_rows, ["sales", "revenue"])
            op_q = _pick_row(q_rows, ["operating profit"])
            dep_q = _pick_row(q_rows, ["depreciation"])
            opm_q = _pick_row(q_rows, ["opm %", "financing margin %"])
            np_q = _pick_row(q_rows, ["net profit"])
            eps_q = _pick_row(q_rows, ["eps in rs"])

            q_records = []
            valid_indices = [i for i, p in enumerate(q_periods) if re.match(r"^[A-Za-z]{3}\s+\d{4}$", p)]
            for i in reversed(valid_indices[-6:]):
                p_lbl = _fmt_period_short(q_periods[i])
                s_curr = sales_q[i] if i < len(sales_q) else None
                s_prev_y = sales_q[i - 4] if i >= 4 and (i - 4) < len(sales_q) else None
                s_prev_q = sales_q[i - 1] if i >= 1 and (i - 1) < len(sales_q) else None

                e_curr = eps_q[i] if i < len(eps_q) else None
                e_prev_y = eps_q[i - 4] if i >= 4 and (i - 4) < len(eps_q) else None
                e_prev_q = eps_q[i - 1] if i >= 1 and (i - 1) < len(eps_q) else None

                op_val = op_q[i] if i < len(op_q) else None
                dep_val = dep_q[i] if i < len(dep_q) else None
                if op_val is not None and dep_val is not None and s_curr and s_curr != 0:
                    opm_val = round(((op_val - dep_val) / s_curr) * 100.0, 2)
                    used_ebit = True
                else:
                    opm_val = opm_q[i] if i < len(opm_q) else None

                np_val = np_q[i] if i < len(np_q) else None
                npm_val = round((np_val / s_curr) * 100.0, 2) if (np_val is not None and s_curr and s_curr != 0) else None

                q_records.append({
                    "Period": p_lbl,
                    "EPS YoY%": _pct_growth(e_curr, e_prev_y),
                    "EPS QoQ%": _pct_growth(e_curr, e_prev_q),
                    "Sale YoY%": _pct_growth(s_curr, s_prev_y),
                    "Sale QoQ%": _pct_growth(s_curr, s_prev_q),
                    "OPM %": opm_val,
                    "NPM %": npm_val,
                    "Inv YoY%": inv_q_map.get(p_lbl) if p_lbl in inv_q_map else inv_a_map.get(p_lbl),
                    "Rec YoY%": rec_q_map.get(p_lbl) if p_lbl in rec_q_map else rec_a_map.get(p_lbl),
                })
            result["quarterly_df"] = pd.DataFrame(q_records)

        if used_ebit:
            result["opm_basis"] = "EBIT %"

        a_periods, a_rows = _parse_screener_data_table(soup.find(id="profit-loss"))
        if a_periods:
            sales_a = _pick_row(a_rows, ["sales", "revenue"])
            op_a = _pick_row(a_rows, ["operating profit"])
            dep_a = _pick_row(a_rows, ["depreciation"])
            opm_a = _pick_row(a_rows, ["opm %", "financing margin %"])
            np_a = _pick_row(a_rows, ["net profit"])
            eps_a = _pick_row(a_rows, ["eps in rs"])

            a_records = []
            valid_indices = [i for i, p in enumerate(a_periods) if re.match(r"^[A-Za-z]{3}\s+\d{4}$", p)]
            for i in reversed(valid_indices[-5:]):
                p_lbl = _fmt_period_short(a_periods[i])
                s_curr = sales_a[i] if i < len(sales_a) else None
                s_prev = sales_a[i - 1] if i >= 1 and (i - 1) < len(sales_a) else None

                e_curr = eps_a[i] if i < len(eps_a) else None
                e_prev = eps_a[i - 1] if i >= 1 and (i - 1) < len(eps_a) else None

                op_val = op_a[i] if i < len(op_a) else None
                dep_val = dep_a[i] if i < len(dep_a) else None
                if op_val is not None and dep_val is not None and s_curr and s_curr != 0:
                    opm_val = round(((op_val - dep_val) / s_curr) * 100.0, 2)
                else:
                    opm_val = opm_a[i] if i < len(opm_a) else None

                np_val = np_a[i] if i < len(np_a) else None
                npm_val = round((np_val / s_curr) * 100.0, 2) if (np_val is not None and s_curr and s_curr != 0) else None

                a_records.append({
                    "Period": p_lbl,
                    "EPS YoY%": _pct_growth(e_curr, e_prev),
                    "Sale YoY%": _pct_growth(s_curr, s_prev),
                    "OPM %": opm_val,
                    "NPM %": npm_val,
                    "Inv YoY%": inv_a_map.get(p_lbl),
                    "Rec YoY%": rec_a_map.get(p_lbl),
                })
            result["annual_df"] = pd.DataFrame(a_records)

        latest_promoter_pct = None
        sh_periods, sh_rows = _parse_screener_data_table(soup.find(id="shareholding"))
        if sh_periods and sh_rows:
            last_p = sh_periods[-4:]
            sh_data = []
            for label_key, disp_name in [
                ("promoters", "Promoters %"),
                ("fiis", "FIIs %"),
                ("diis", "DIIs %"),
                ("public", "Public %"),
            ]:
                vals = _pick_row(sh_rows, [label_key])
                if vals:
                    if label_key == "promoters" and vals[-1] is not None:
                        latest_promoter_pct = vals[-1]
                    row_d = {"Holder": disp_name}
                    for p_lbl, v in zip(last_p, vals[-len(last_p):]):
                        row_d[_fmt_period_short(p_lbl)] = f"{v:.2f}%" if v is not None else "—"
                    sh_data.append(row_d)
            if sh_data:
                result["shareholding_df"] = pd.DataFrame(sh_data)

        if result["free_float_str"] == "N/A":
            mcap_cr = _parse_numeric_str(result["ratios"].get("Market Cap"))
            curr_p = _parse_numeric_str(result["ratios"].get("Current Price"))
            if mcap_cr and curr_p and curr_p > 0:
                total_shares = (mcap_cr * 1e7) / curr_p
                non_prom_frac = max(0.05, 1.0 - (latest_promoter_pct / 100.0)) if latest_promoter_pct is not None else 1.0
                result["free_float_str"] = _format_share_count(total_shares * non_prom_frac)

    return result


def fetch_peer_group_table(symbol, peer_level="Basic Industry", vol_period_days=60):
    """
    Slices peer group stocks directly from the unified cached NSE snapshot (~5 ms),
    sorted strictly by full-NSE RS Rating (tie-broken by Market Cap), with searched stock at Row 1.
    Returns (peer_df, target_classification_dict, group_name, total_peers).
    """
    bundle = _get_classification_bundle()
    merged_master = bundle["merged"]
    rename_map = bundle["rename_map"]
    norm_master = bundle["norm_master"]
    norm_rename = bundle["norm_rename"]

    target_entry = _lookup_symbol_entry(symbol, merged_master, rename_map, norm_master, norm_rename)
    if not target_entry:
        target_entry = {
            "Macro": "Unclassified",
            "Sector": "Unclassified",
            "Industry": "Unclassified",
            "Basic Industry": "Unclassified",
        }

    group_name = target_entry.get(peer_level, "Unclassified")
    peer_syms = []
    if group_name and group_name != "Unclassified":
        for s, entry in merged_master.items():
            if entry.get(peer_level) == group_name:
                peer_syms.append(s)

    target_official = resolve_official_nse_symbol(symbol)
    if target_official and target_official not in peer_syms:
        peer_syms.insert(0, target_official)

    peer_norm_set = {_norm_sym(s) for s in peer_syms}
    df_snap, rs_map = get_master_nse_snapshot()
    st.session_state.rs_rating_map = rs_map

    tv_vol_col = f"average_volume_{vol_period_days}d_calc"
    vol_display_label = f"{vol_period_days}D Close×AvgVol (₹ Cr)"

    if not df_snap.empty:
        df = df_snap[df_snap["_norm_name"].isin(peer_norm_set)].copy()
    else:
        df = pd.DataFrame()

    # Fallback ONLY if searched ticker itself (e.g., .RR REIT) isn't in the stock snapshot
    target_norm = _norm_sym(symbol)
    if df.empty or target_norm not in set(df["_norm_name"].tolist()):
        missing_tv = list(dict.fromkeys([_to_tv_nse_ticker(s) for s in peer_syms if _norm_sym(s) not in set(df.get("_norm_name", []))]))
        if missing_tv:
            select_cols = tuple(
                ["name", "close", "change", "high", "low", "open", "volume", "market_cap_basic",
                 tv_vol_col, "relative_volume_10d_calc", "ADR", "price_52_week_high", "price_52_week_low",
                 "SMA50", "exchange", "type", "industry", "sector",
                 "ipo_offer_date", "offer_date", "recent_ipo_date", "ipo_date", "listing_date",
                 "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y"]
                + EPS_Q_ALIASES + SALES_Q_ALIASES
            )
            df_ex = _fetch_tv_tickers_cached(tuple(sorted(missing_tv)), select_cols)
            if not df_ex.empty:
                df_ex = df_ex[df_ex["exchange"] == "NSE"].drop_duplicates(subset=["name"], keep="first").copy()
                for c in ["close", "change", "high", "low", "open", "market_cap_basic", tv_vol_col, "relative_volume_10d_calc", "ADR", "SMA50"]:
                    if c in df_ex.columns:
                        df_ex[c] = pd.to_numeric(df_ex[c], errors="coerce")
                df_ex["_norm_name"] = df_ex["name"].apply(_norm_sym)
                df_ex["RS Rating"] = (
                    df_ex["name"].astype(str).str.upper().map(rs_map)
                    .fillna(df_ex["_norm_name"].map(rs_map))
                    .astype("Int64")
                )
                df_ex["Close"] = df_ex["close"].round(2)
                df_ex["Change %"] = df_ex["change"].round(2)
                df_ex["ADR %"] = ((df_ex["ADR"] / df_ex["close"]) * 100).round(2)
                df_ex["Market Cap (₹ Cr)"] = (df_ex["market_cap_basic"] / 10_000_000).round(2)
                df_ex["Rel Vol"] = df_ex["relative_volume_10d_calc"].round(2) if "relative_volume_10d_calc" in df_ex.columns else None
                df_ex["EPS Q YoY %"] = coalesce_columns(df_ex, EPS_Q_ALIASES).round(2)
                df_ex["Sales Q YoY %"] = coalesce_columns(df_ex, SALES_Q_ALIASES).round(2)
                df_ex = add_clean_ipo_date_col(df_ex)
                for tv_c, disp_c in [
                    ("Perf.W", "Perf % 1W"), ("Perf.1M", "Perf % 1M"),
                    ("Perf.3M", "Perf % 3M"), ("Perf.6M", "Perf % 6M"),
                ]:
                    df_ex[disp_c] = pd.to_numeric(df_ex[tv_c], errors="coerce").round(2) if tv_c in df_ex.columns else None
                df_ex["TV_Symbol"] = df_ex["exchange"] + ":" + df_ex["name"]
                df_ex["TV_Link"] = "https://www.tradingview.com/chart/?symbol=" + df_ex["TV_Symbol"]
                df_ex["Screener_Link"] = build_screener_url_series(df_ex["name"])
                df = pd.concat([df, df_ex], ignore_index=True).drop_duplicates(subset=["name"], keep="first")

    if df.empty:
        return pd.DataFrame(), target_entry, group_name, 0

    df = apply_sector_industry_mapping(df)
    df[vol_display_label] = ((df["close"] * df[tv_vol_col]) / 10_000_000).round(2) if tv_vol_col in df.columns else None

    df["_is_target"] = df["_norm_name"] == target_norm
    df["_rs_sort"] = df["RS Rating"].fillna(-1).astype(float)
    df["_mcap_sort"] = df["Market Cap (₹ Cr)"].fillna(-1).astype(float)

    df = df.sort_values(
        by=["_is_target", "_rs_sort", "_mcap_sort"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    return df, target_entry, group_name, len(df)


# ==========================================
# SECTOR & INDUSTRY ANALYTICS ENGINE
# ==========================================

def get_full_nse_analytics_universe(overrides_sig=None):
    """
    Returns the full NSE analytics universe directly from the unified cached snapshot
    with official 4-tier NSE classification applied (~5 ms, zero duplicate HTTP calls).
    """
    df_snap, rs_map = get_master_nse_snapshot()
    if df_snap.empty:
        return pd.DataFrame()
    st.session_state.rs_rating_map = rs_map
    df = df_snap.copy()
    df = apply_sector_industry_mapping(df)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_group_synthetic_chart_data(symbols_tuple, period="2y", interval="1d", benchmark_ticker="^CRSLDX"):
    """
    Constructs an Equal-Weighted Synthetic OHLCV Index (rebased to 100) from up to 15 liquid
    constituents of any Sector / Industry / Basic Industry, plus benchmark closes for RS Line.
    Uses the shared per-symbol OHLCV RAM cache so constituent history is reused across Chart View!
    """
    if not symbols_tuple:
        return pd.DataFrame(), pd.DataFrame(), 0

    top_syms = tuple(list(symbols_tuple)[:15])
    ohlcv_map, df_bench, _ = fetch_grid_page_data(
        top_syms,
        period=period,
        interval=interval,
        benchmark_ticker=benchmark_ticker,
        include_benchmark=bool(benchmark_ticker),
    )

    valid_dfs = {sym: df for sym, df in ohlcv_map.items() if df is not None and len(df) >= 25}
    if not valid_dfs:
        return pd.DataFrame(), df_bench, 0

    if len(valid_dfs) == 1:
        df_one = next(iter(valid_dfs.values()))
        base_c = float(df_one["Close"].iloc[0])
        scale = 100.0 / base_c if base_c > 0 else 1.0
        df_synth = pd.DataFrame(index=df_one.index)
        df_synth["Open"] = df_one["Open"] * scale
        df_synth["High"] = df_one["High"] * scale
        df_synth["Low"] = df_one["Low"] * scale
        df_synth["Close"] = df_one["Close"] * scale
        df_synth["Volume"] = (df_one["Close"] * df_one["Volume"].fillna(0.0)) / 1e7
        return df_synth, df_bench, 1

    closes = pd.concat({k: v["Close"] for k, v in valid_dfs.items()}, axis=1).sort_index()
    opens = pd.concat({k: v["Open"] for k, v in valid_dfs.items()}, axis=1).reindex(closes.index)
    highs = pd.concat({k: v["High"] for k, v in valid_dfs.items()}, axis=1).reindex(closes.index)
    lows = pd.concat({k: v["Low"] for k, v in valid_dfs.items()}, axis=1).reindex(closes.index)
    vols = pd.concat({k: v["Volume"] for k, v in valid_dfs.items()}, axis=1).reindex(closes.index)

    closes = closes.ffill(limit=3)
    opens = opens.fillna(closes)
    highs = highs.fillna(closes)
    lows = lows.fillna(closes)
    vols = vols.fillna(0.0)

    prev_c = closes.shift(1)
    ret_c = ((closes / prev_c) - 1.0).clip(-0.22, 0.22)
    ret_o = ((opens / prev_c) - 1.0).clip(-0.22, 0.22)
    ret_h = ((highs / prev_c) - 1.0).clip(-0.22, 0.25)
    ret_l = ((lows / prev_c) - 1.0).clip(-0.25, 0.22)

    mean_c = ret_c.mean(axis=1).fillna(0.0)
    mean_o = ret_o.mean(axis=1).fillna(0.0)
    mean_h = ret_h.mean(axis=1).fillna(mean_c)
    mean_l = ret_l.mean(axis=1).fillna(mean_c)

    idx_close = 100.0 * (1.0 + mean_c).cumprod()
    idx_prev = idx_close.shift(1).fillna(100.0)
    idx_open = idx_prev * (1.0 + mean_o)
    idx_high = np.maximum.reduce([idx_prev * (1.0 + mean_h), idx_open, idx_close])
    idx_low = np.minimum.reduce([idx_prev * (1.0 + mean_l), idx_open, idx_close])

    agg_turnover_cr = (closes * vols).sum(axis=1) / 1e7

    df_synth = pd.DataFrame({
        "Open": idx_open,
        "High": idx_high,
        "Low": idx_low,
        "Close": idx_close,
        "Volume": agg_turnover_cr,
    }, index=closes.index).dropna(subset=["Close"])

    return df_synth, df_bench, len(valid_dfs)
