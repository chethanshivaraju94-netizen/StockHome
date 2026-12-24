import csv
import io
import os
import re
import time
from datetime import datetime, timedelta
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

    # Resolve multi-hop renames safely (A -> B -> C)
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

    for entry in merged.values():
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
    Resolves renamed symbols via nse_symbol_changes.csv and overlays Firestore self-healed IPO entries.
    Unmapped symbols are explicitly tagged as 'Unclassified' so official counts are never distorted.
    """
    if df.empty:
        return df

    merged_master, rename_map = get_merged_classification_master()

    mapped_macros = []
    mapped_sectors = []
    mapped_industries = []
    mapped_basic = []

    for _, row in df.iterrows():
        raw_sym = str(row.get("name", "")).replace("🚨", "").split(":")[-1].strip().upper()
        lookup_sym = raw_sym if raw_sym in merged_master else rename_map.get(raw_sym, raw_sym)

        entry = merged_master.get(lookup_sym)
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


def _fetch_screener_company_html(symbol):
    """Fetches Screener.in company page HTML with direct + proxy fallback."""
    screener_sid = st.secrets.get("SCREENER_SESSION_ID", "")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.screener.in/",
    }
    cookies = {"sessionid": screener_sid} if screener_sid else None

    urls = [
        f"https://www.screener.in/company/{symbol}/",
        f"https://www.screener.in/company/{symbol}/consolidated/",
    ]
    for url in urls:
        try:
            r = requests.get(url, headers=headers, cookies=cookies, timeout=8)
            if r.status_code == 200 and "/market/IN" in r.text:
                return r.text
        except Exception:
            pass

    for url in urls:
        try:
            proxy_url = f"https://api.allorigins.win/raw?url={url}"
            r = requests.get(proxy_url, timeout=10)
            if r.status_code == 200 and "/market/IN" in r.text:
                return r.text
        except Exception:
            pass

    return None


def scrape_screener_classification(symbol):
    """
    Extracts official 4-tier NSE/BSE classification from Screener.in Peer Comparison breadcrumbs.
    Screener links follow /market/INxx/ (Macro) -> /INxxxx/ (Sector) -> /INxxxxxx/ (Industry) -> /INxxxxxxxx/ (Basic Industry).
    """
    clean_sym = str(symbol).split(":")[-1].strip().upper()
    html = _fetch_screener_company_html(clean_sym)
    if not html:
        return None

    soup = BeautifulSoup(html, "html.parser")
    peers_section = soup.find(id="peers") or soup

    market_links = []
    for a in peers_section.find_all("a", href=True):
        href = a["href"].strip()
        if re.match(r"^/market/IN\d+", href, re.IGNORECASE):
            parts = [p for p in href.strip("/").split("/") if p]
            # parts looks like ['market', 'IN07', 'IN0702', ...]
            depth = len(parts) - 1
            label = a.get_text(" ", strip=True)
            if label and 1 <= depth <= 4:
                market_links.append((depth, label))

    if not market_links:
        return None

    by_depth = {}
    for depth, label in market_links:
        if depth not in by_depth:
            by_depth[depth] = label

    sector = by_depth.get(2, "").strip()
    if not sector:
        return None

    return {
        "Macro": by_depth.get(1, "Unclassified").strip() or "Unclassified",
        "Sector": sector,
        "Industry": by_depth.get(3, "Unclassified").strip() or "Unclassified",
        "Basic Industry": by_depth.get(4, "Unclassified").strip() or "Unclassified",
        "source": "screener",
        "updated_on": time.strftime("%Y-%m-%d"),
    }


def sync_missing_classifications(symbols, overrides_dict=None, max_batch=15, force=False, status_log=None):
    """
    Self-healing updater for newly listed / unmapped NSE tickers.
    Fetches up to `max_batch` symbols from Screener.in and persists them permanently to Firestore.
    Uses a 7-day cooldown for symbols Screener.in hasn't categorized yet.
    """
    if overrides_dict is None:
        overrides_dict = st.session_state.get("sector_overrides", {})
    if not isinstance(overrides_dict, dict):
        overrides_dict = {}

    today_dt = datetime.now()
    today_str = today_dt.strftime("%Y-%m-%d")

    eligible = []
    skipped_cooldown = 0
    for s in symbols:
        sym = str(s).replace("🚨", "").split(":")[-1].strip().upper()
        if not sym or sym in eligible:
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

    batch = eligible[:max_batch]
    resolved_cnt = 0
    missed_cnt = 0
    changed = False

    for idx, sym in enumerate(batch, 1):
        if status_log:
            status_log.write(f"🔎 [{idx}/{len(batch)}] Looking up **{sym}** on Screener.in...")
        result = scrape_screener_classification(sym)
        if result:
            overrides_dict[sym] = result
            resolved_cnt += 1
            changed = True
            if status_log:
                status_log.write(
                    f"  ✅ **{sym}** → {result['Sector']} › {result['Industry']} › {result['Basic Industry']}"
                )
        else:
            overrides_dict[sym] = {"not_found_on": today_str}
            missed_cnt += 1
            changed = True
            if status_log:
                status_log.write(f"  ⚪ **{sym}** — Not yet classified on Screener.in (recheck in 7d)")
        if idx < len(batch):
            time.sleep(0.6)

    if changed:
        st.session_state.sector_overrides = overrides_dict
        save_sector_overrides(overrides_dict)

    return {
        "attempted": len(batch),
        "resolved": resolved_cnt,
        "missed": missed_cnt,
        "remaining": max(0, len(eligible) - len(batch)),
        "skipped_cooldown": skipped_cooldown,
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
    if not exchanges:
        return pd.DataFrame()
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
            filters=[{"left": "market_cap_basic", "operation": "egreater", "right": min_mcap_inr}],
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
            tv_tickers.extend([f"NSE:{s_clean}", f"BSE:{s_clean}"])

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
