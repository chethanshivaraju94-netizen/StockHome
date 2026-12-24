import csv
import io
import os
import random
import re
import time
from datetime import datetime, timedelta
from urllib.parse import quote
import requests
import pandas as pd
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from modules.state import load_sector_overrides, save_sector_overrides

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

REIT_CLASSIFICATION = {
    "Macro": "Consumer Discretionary",
    "Sector": "Realty",
    "Industry": "Realty",
    "Basic Industry": "Real Estate Investment Trusts (REITs)",
}

_TV_SERIES_SUFFIX_RE = re.compile(r"\.(RR|E\d+|IV|SM|ST|BE|BZ|IT|W\d+)$", re.IGNORECASE)


def _norm_sym(sym):
    """Normalizes NSE/TV ticker punctuation so M_M matches M&M and BAJAJ_AUTO matches BAJAJ-AUTO."""
    clean = str(sym).replace("🚨", "").split(":")[-1].strip().upper()
    return re.sub(r"[^A-Z0-9]+", "_", clean).strip("_")


def _norm_label(text):
    """Normalizes NSE taxonomy names for resilient parent-tier reverse lookup."""
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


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
# OFFICIAL 4-TIER NSE CLASSIFICATION ENGINE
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


def get_merged_classification_master(overrides_dict=None):
    """
    Combines Layer 1 (nse_stock_master.csv), Layer 2 (nse_symbol_changes.csv),
    and Layer 3 (Firestore sector_master_overrides).
    """
    base_master = load_nse_master_csv()
    rename_map = load_symbol_changes_csv()

    merged = dict(base_master)

    if overrides_dict is None:
        overrides_dict = st.session_state.get("sector_overrides")
        if overrides_dict is None:
            overrides_dict = load_sector_overrides()

    if isinstance(overrides_dict, dict):
        for sym, entry in overrides_dict.items():
            if not isinstance(entry, dict):
                continue
            sec = str(entry.get("Sector", "")).strip()
            ind = str(entry.get("Industry", "")).strip()
            basic = str(entry.get("Basic Industry", "")).strip()
            macro = str(entry.get("Macro", "")).strip() or "Unclassified"
            if sec and sec != "Unclassified":
                merged[sym.strip().upper()] = {
                    "Macro": macro,
                    "Sector": sec,
                    "Industry": ind or "Unclassified",
                    "Basic Industry": basic or "Unclassified",
                }

    return merged, rename_map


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
    """
    Resolves:
      1. .RR series tickers -> local official NSE REIT classification.
      2. Exact symbol, renamed symbol, and TradingView underscore-normalized symbol (M_M -> M&M, BAJAJ_AUTO -> BAJAJ-AUTO).
      3. Everything else (e.g. .E1 partly paid-up shares, unmapped listings) -> None (Unclassified).
    """
    sym = str(raw_sym).replace("🚨", "").split(":")[-1].strip().upper()
    if not sym:
        return None

    # 1. Local auto-classification for NSE REIT series (.RR)
    if sym.endswith(".RR"):
        return REIT_CLASSIFICATION

    # 2. Direct exact hit
    if sym in merged_master:
        return merged_master[sym]

    # 3. Exact rename hit
    renamed = rename_map.get(sym)
    if renamed and renamed in merged_master:
        return merged_master[renamed]

    # 4. Normalized hit (e.g., M_M -> M&M, BAJAJ_AUTO -> BAJAJ-AUTO, GVT_D -> GVT&D)
    nsym = _norm_sym(sym)
    if nsym in norm_master:
        return norm_master[nsym]

    # 5. Normalized rename hit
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
      - Strips .RR / .E1 / .E2 / .IV series suffixes (EMBASSY.RR -> EMBASSY, CENTEXTPP.E1 -> CENTEXTPP)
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
    slug = get_screener_symbol(raw_sym, official_lookup=official_lookup, rename_map=rename_map)
    if not slug:
        return "https://www.screener.in/"
    return f"https://www.screener.in/company/{quote(slug, safe='&-')}/"


def build_screener_url_series(name_series):
    """Vectorized helper to generate 404-safe Screener.in URLs for Screener & Watchlist tables."""
    base_master = load_nse_master_csv()
    rename_map = load_symbol_changes_csv()
    official_lookup = {_norm_sym(sym): sym for sym in base_master}
    norm_rename = dict(rename_map)
    for old_s, new_s in rename_map.items():
        norm_rename.setdefault(_norm_sym(old_s), new_s)

    return name_series.apply(
        lambda x: build_screener_url(x, official_lookup=official_lookup, rename_map=norm_rename)
    )


def _build_taxonomy_parent_maps(merged_master):
    """
    Builds reverse lookup maps from official nse_stock_master.csv so Screener's compact
    2-link breadcrumb (Industry > Basic Industry) resolves cleanly to all 4 official NSE tiers.
    """
    pair_to_full = {}
    basic_to_full = {}
    ind_to_parent = {}
    sec_to_macro = {}

    all_entries = list(merged_master.values()) + [REIT_CLASSIFICATION]
    for entry in all_entries:
        macro = entry.get("Macro", "Unclassified")
        sec = entry.get("Sector", "Unclassified")
        ind = entry.get("Industry", "Unclassified")
        basic = entry.get("Basic Industry", "Unclassified")

        if sec == "Unclassified":
            continue

        sec_key = _norm_label(sec)
        if sec_key and macro != "Unclassified":
            sec_to_macro.setdefault(sec_key, (macro, sec))

        ind_key = _norm_label(ind)
        if ind_key and ind != "Unclassified":
            ind_to_parent.setdefault(ind_key, (macro, sec, ind))

        basic_key = _norm_label(basic)
        if basic_key and basic != "Unclassified":
            basic_to_full.setdefault(basic_key, (macro, sec, ind, basic))
            if ind_key and ind != "Unclassified":
                pair_to_full.setdefault((ind_key, basic_key), (macro, sec, ind, basic))

    return {
        "pair_to_full": pair_to_full,
        "basic_to_full": basic_to_full,
        "ind_to_parent": ind_to_parent,
        "sec_to_macro": sec_to_macro,
    }


def get_classification_hierarchy(overrides_dict=None):
    """
    Builds dynamic cascading hierarchy dictionaries directly from the merged official NSE master.
    Guarantees sidebar dropdowns match official NSE Sector (22) / Industry (59) / Basic Industry (197) 1-to-1.
    """
    merged, _ = get_merged_classification_master(overrides_dict)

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

    return {
        "sectors": sorted(sectors_set),
        "all_industries": sorted(industries_set),
        "all_basic_industries": sorted(basic_set),
        "sector_to_industries": {k: sorted(v) for k, v in sector_to_industries.items()},
        "sector_to_basic": {k: sorted(v) for k, v in sector_to_basic.items()},
        "industry_to_basic": {k: sorted(v) for k, v in industry_to_basic.items()},
    }


def apply_sector_industry_mapping(df):
    """
    Maps each ticker strictly to its official 4-tier NSE classification (Macro, Sector, Industry, Basic Industry).
    Auto-classifies .RR REITs locally, handles TradingView underscore normalization (M_M -> M&M, BAJAJ_AUTO -> BAJAJ-AUTO),
    resolves renamed symbols via nse_symbol_changes.csv, and overlays Firestore self-healed IPO entries.
    """
    if df.empty:
        return df

    merged_master, rename_map = get_merged_classification_master()
    norm_master, norm_rename, _ = _build_symbol_lookup_indexes(merged_master, rename_map)

    mapped_macros = []
    mapped_sectors = []
    mapped_industries = []
    mapped_basic = []

    for _, row in df.iterrows():
        entry = _lookup_symbol_entry(
            row.get("name", ""),
            merged_master,
            rename_map,
            norm_master,
            norm_rename,
        )
        if entry:
            mapped_macros.append(entry.get("Macro", "Unclassified"))
            mapped_sectors.append(entry.get("Sector", "Unclassified"))
            mapped_industries.append(entry.get("Industry", "Unclassified"))
            mapped_basic.append(entry.get("Basic Industry", "Unclassified"))
        else:
            mapped_macros.append("Unclassified")
            mapped_sectors.append("Unclassified")
            mapped_industries.append("Unclassified")
            mapped_basic.append("Unclassified")

    df["Macro"] = mapped_macros
    df["Sector"] = mapped_sectors
    df["Industry"] = mapped_industries
    df["Basic Industry"] = mapped_basic
    return df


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


def scrape_screener_classification(symbol, parent_maps=None, session=None, code_cache=None):
    """
    Extracts official 4-tier NSE classification from Screener.in Peer Comparison breadcrumbs.
    Checks standalone /company/{SYM}/ FIRST, and falls back to /consolidated/ only if links aren't found.
    Returns (result_dict, status_message, is_definitive_miss).
    """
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

    macro = by_depth.get(1, "").strip()
    sector = by_depth.get(2, "").strip()
    industry = by_depth.get(3, "").strip()
    basic_ind = by_depth.get(4, "").strip()

    if parent_maps:
        ind_key = _norm_label(industry)
        basic_key = _norm_label(basic_ind)
        sec_key = _norm_label(sector)

        if (not sector or not macro) and ind_key and basic_key:
            hit = parent_maps["pair_to_full"].get((ind_key, basic_key))
            if hit:
                macro = macro or hit[0]
                sector = sector or hit[1]
                industry = industry or hit[2]
                basic_ind = basic_ind or hit[3]

        if (not sector or not macro) and basic_key:
            hit = parent_maps["basic_to_full"].get(basic_key)
            if hit:
                macro = macro or hit[0]
                sector = sector or hit[1]
                industry = industry or hit[2]

        if (not sector or not macro) and ind_key:
            hit = parent_maps["ind_to_parent"].get(ind_key)
            if hit:
                macro = macro or hit[0]
                sector = sector or hit[1]

        if not macro and sec_key:
            hit = parent_maps["sec_to_macro"].get(sec_key)
            if hit:
                macro = hit[0]

    if not sector and 2 in code_paths:
        sector = _fetch_market_code_title(code_paths[2], session=session, code_cache=code_cache)
    if not macro and 1 in code_paths:
        macro = _fetch_market_code_title(code_paths[1], session=session, code_cache=code_cache)
    if not industry and 3 in code_paths:
        industry = _fetch_market_code_title(code_paths[3], session=session, code_cache=code_cache)

    if not sector and industry:
        sector = industry

    if not sector:
        return None, "Could not resolve Sector from Screener links", True

    return {
        "Macro": macro or "Unclassified",
        "Sector": sector,
        "Industry": industry or "Unclassified",
        "Basic Industry": basic_ind or "Unclassified",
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

    merged_master, _ = get_merged_classification_master(overrides_dict)
    parent_maps = _build_taxonomy_parent_maps(merged_master)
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
            parent_maps=parent_maps,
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


@st.cache_data(ttl=43200, show_spinner="⚡ Synchronizing Daily Circuit Price Bands...")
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


@st.cache_data(ttl=3600, show_spinner="⚡ Fetching latest Market Health & Sector tables...")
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


@st.cache_data(ttl=3600, show_spinner="⚡ Fetching Sector Rotation & Heatmap tables...")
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
    min_mcap_inr = min_mcap * 10_000_000
    tv_vol_col = f"average_volume_{vol_period_days}d_calc"
    select_cols = (
        ["name", "close", "change", "high", "low", "open", "volume", "market_cap_basic",
         tv_vol_col, "average_volume_10d_calc", "average_volume_30d_calc",
         "average_volume_60d_calc", "average_volume_90d_calc", "relative_volume_10d_calc",
         "ADR", "price_52_week_high", "price_52_week_low", "High.1M",
         "High.3M", "High.6M", "High.All", "exchange", "type",
         "industry", "sector", "index", "ipo_offer_date", "offer_date", "recent_ipo_date",
         "ipo_date", "listing_date", "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y"]
        + EPS_Q_ALIASES + SALES_Q_ALIASES
    )
    for c in ma_columns_to_fetch:
        if c not in select_cols:
            select_cols.append(c)

    try:
        df = fetch_tv_scanner(
            columns=select_cols,
            filters=[
                {"left": "exchange", "operation": "equal", "right": "NSE"},
                {"left": "market_cap_basic", "operation": "egreater", "right": min_mcap_inr},
            ],
            sort_by="volume",
            sort_order="desc",
            limit=limit_rows,
            market="india",
        )
        if not df.empty:
            df = apply_sector_industry_mapping(df)
        return df
    except Exception as e:
        st.error(f"Error fetching data from TradingView API: {e}")
        return pd.DataFrame()


def fetch_watchlist_enrichMENT(symbol_list):
    if not symbol_list:
        return pd.DataFrame()

    tv_tickers = []
    for s in symbol_list:
        s_clean = str(s).strip().upper()
        if ":" in s_clean:
            tv_tickers.append(s_clean)
        elif s_clean:
            tv_tickers.append(f"NSE:{s_clean}")

    select_cols = (
        ["name", "close", "change", "ADR", "market_cap_basic", "exchange", "industry", "sector",
         "index", "ipo_offer_date", "offer_date", "recent_ipo_date", "ipo_date", "listing_date",
         "Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y"]
        + EPS_Q_ALIASES + SALES_Q_ALIASES
    )
    try:
        df = fetch_tv_scanner(
            columns=select_cols,
            tickers=tv_tickers,
            limit=max(len(tv_tickers) * 2, 1500),
            market="india",
        )
        if not df.empty:
            df["ADR_pct"] = ((df["ADR"] / df["close"]) * 100).round(2)
            df["Close"] = df["close"].round(2)
            df["Change %"] = df["change"].round(2)
            df["Market Cap (₹ Cr)"] = (df["market_cap_basic"] / 10_000_000).round(2)
            df["EPS Q YoY %"] = coalesce_columns(df, EPS_Q_ALIASES).round(2)
            df["Sales Q YoY %"] = coalesce_columns(df, SALES_Q_ALIASES).round(2)
            df = add_clean_ipo_date_col(df)
            if "Perf.W" in df.columns: df["Perf % 1W"] = pd.to_numeric(df["Perf.W"], errors="coerce").round(2)
            if "Perf.1M" in df.columns: df["Perf % 1M"] = pd.to_numeric(df["Perf.1M"], errors="coerce").round(2)
            if "Perf.3M" in df.columns: df["Perf % 3M"] = pd.to_numeric(df["Perf.3M"], errors="coerce").round(2)
            if "Perf.6M" in df.columns: df["Perf % 6M"] = pd.to_numeric(df["Perf.6M"], errors="coerce").round(2)
            if "Perf.YTD" in df.columns: df["Perf % YTD"] = pd.to_numeric(df["Perf.YTD"], errors="coerce").round(2)
            if "Perf.Y" in df.columns: df["Perf % 1Y"] = pd.to_numeric(df["Perf.Y"], errors="coerce").round(2)

            df = df.drop_duplicates(subset=["name"], keep="first")
            df = apply_sector_industry_mapping(df)

        return df
    except Exception:
        return pd.DataFrame()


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
    try:
        dt_obj = pd.to_datetime(date_str)
        p_start = int(dt_obj.timestamp())
        p_end = p_start + 86400 * 4
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/^CRSLDX?period1={p_start}&period2={p_end}&interval=1d"
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        if res.status_code == 200:
            data = res.json()
            quotes = data["chart"]["result"][0]["indicators"]["quote"][0]["close"]
            for q in quotes:
                if q is not None and q > 0:
                    return float(q)
    except Exception:
        pass
    return 23700.0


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
