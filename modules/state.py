import json
import os
import requests
import streamlit as st
from google.cloud import firestore
from google.oauth2 import service_account

# Local & Gist Reference Filenames
WATCHLIST_FILE = "watchlists.json"
PRESETS_FILE = "filter_presets.json"
REPORTS_FILE = "fundamental_reports.json"
BRIEFINGS_FILE = "market_briefings.json"
TRADEBOOK_FILE = "tradebook.json"
CATALYSTS_FILE = "catalyst_reports.json"
SECTOR_OVERRIDES_FILE = "sector_master_overrides.json"
CHART_SETTINGS_FILE = "chart_settings.json"
BREADTH_HISTORY_FILE = "breadth_history.json"

DEFAULT_CHART_SETTINGS = {
    "interval": "1 Day",
    "date_range": "1Y",
    "scanner_markers": True,
    "multi_timeframe": False,
    "chart_layout": "1 x 1",
    "price_scale": "Logarithmic",
    "theme": "Light",
    "chart_type": "Candles",
    "ma1_en": True,  "ma1_type": "EMA", "ma1_len": 10,  "ma1_color": "#008000",
    "ma2_en": True,  "ma2_type": "EMA", "ma2_len": 21,  "ma2_color": "#FFA500",
    "ma3_en": True,  "ma3_type": "SMA", "ma3_len": 50,  "ma3_color": "#002B80",
    "ma4_en": True,  "ma4_type": "SMA", "ma4_len": 200, "ma4_color": "#E53935",
    "ma5_en": True,  "ma5_type": "SMA", "ma5_len": 150, "ma5_color": "#8E24AA",
    "rs_benchmark": "Nifty 500 (^CRSLDX)",
    "show_avwap": False,
    "show_vol_ma": True,
    "vol_ma_len": 30,
    "vol_plot_type": "Columns",
    "vol_up_color": "#26A69A",
    "vol_down_color": "#EF5350",
    "pp_color": "#2563EB",
    "body_up_color": "#089981",
    "body_down_color": "#F23645",
    "wick_up_color": "#089981",
    "wick_down_color": "#F23645",
    # Persistent Chart View Grid Toolbar Defaults (synced across all tabs)
    "grid_interval": "1 Day",
    "grid_range": "6M",
    "grid_cols": 2,
    "grid_per_page": 8,
    "grid_show_rs": True,
    "grid_wheel_zoom": False,
    "grid_target_wl": "",
}

GITHUB_TOKEN = st.secrets.get("GITHUB_TOKEN", None)
GIST_ID = st.secrets.get("GIST_ID", None)


@st.cache_resource
def get_db():
    if "firebase" in st.secrets:
        try:
            firebase_secrets = dict(st.secrets["firebase"])
            if "private_key" in firebase_secrets and isinstance(firebase_secrets["private_key"], str):
                firebase_secrets["private_key"] = firebase_secrets["private_key"].replace("\\n", "\n")

            creds = service_account.Credentials.from_service_account_info(firebase_secrets)

            return firestore.Client(
                credentials=creds,
                project=firebase_secrets.get("project_id"),
                database="(default)",
            )
        except Exception as e:
            st.warning(f"Firestore connection failed: {e}")
            return None
    return None


@st.cache_data(ttl=300, show_spinner=False)
def _preload_all_firestore_docs():
    """Fetches all StockHome documents from Firestore in one batch stream and caches in RAM for 5 min."""
    db = get_db()
    if not db:
        return None
    try:
        docs_map = {}
        for doc in db.collection("stockhome_data").stream():
            raw = doc.to_dict() or {}
            docs_map[doc.id] = raw.get("data", raw)
        return docs_map
    except Exception as e:
        st.warning(f"Batch Firestore read failed, falling back to per-document load: {e}")
        return None


def fetch_from_gist(filename):
    if GITHUB_TOKEN and GIST_ID:
        try:
            headers = {
                "Authorization": f"token {GITHUB_TOKEN}",
                "Accept": "application/vnd.github.v3+json",
            }
            res = requests.get(f"https://api.github.com/gists/{GIST_ID}", headers=headers, timeout=5)
            if res.status_code == 200:
                gist_data = res.json()
                if filename in gist_data.get("files", {}):
                    content = gist_data["files"][filename].get("content", "")
                    if content.strip():
                        return json.loads(content)
        except Exception:
            pass
    return None


def load_data_from_db(doc_name, filename, default_data, preloaded_docs=None):
    db = get_db()

    # Fast path: reuse single-stream cached snapshot on cold start / browser refresh
    if preloaded_docs is not None:
        if doc_name in preloaded_docs:
            return preloaded_docs[doc_name]
    elif db:
        try:
            doc_ref = db.collection("stockhome_data").document(doc_name)
            doc = doc_ref.get()
            if doc.exists:
                data = doc.to_dict()
                return data.get("data", data)
        except Exception as e:
            st.warning(f"Error reading {doc_name} from Firestore: {e}")

    gist_data = fetch_from_gist(filename)
    if gist_data is not None:
        if db:
            try:
                db.collection("stockhome_data").document(doc_name).set({"data": gist_data})
            except Exception:
                pass
        return gist_data

    if os.path.exists(filename):
        try:
            with open(filename, "r") as f:
                local_data = json.load(f)
                if db:
                    try:
                        db.collection("stockhome_data").document(doc_name).set({"data": local_data})
                    except Exception:
                        pass
                return local_data
        except Exception:
            pass

    return default_data


def save_data_to_db(doc_name, data_dict, filename):
    try:
        with open(filename, "w") as f:
            json.dump(data_dict, f, indent=2)
    except Exception:
        pass

    db = get_db()
    if db:
        try:
            db.collection("stockhome_data").document(doc_name).set({"data": data_dict})
        except Exception as e:
            st.error(f"Failed to persist {doc_name} to Firestore: {e}")

    # Bust RAM preload cache immediately so refreshes & other devices see the write
    _preload_all_firestore_docs.clear()


# ==========================================
# DATA GETTERS & SETTERS
# ==========================================

def load_watchlists(preloaded_docs=None):
    default_wl = {
        "Post Breakout Monitor": ["NSE:ETERNAL", "NSE:CDSL", "NSE:TITAGARH"],
        "Focus List": ["NSE:JINDWORLD", "NSE:TRENT", "NSE:HAL", "NSE:RECLTD"],
        "Weekly Focus": ["NSE:BHEL", "NSE:ABB", "NSE:SIEMENS", "NSE:CGPOWER"],
        "Scan Bulk": [],
        "Sold Stocks": [],
    }
    return load_data_from_db("watchlists", WATCHLIST_FILE, default_wl, preloaded_docs=preloaded_docs)


def save_watchlists(watchlists_dict):
    save_data_to_db("watchlists", watchlists_dict, WATCHLIST_FILE)


def load_filter_presets(preloaded_docs=None):
    default_ma_configs = [
        {"en": True, "type": "EMA", "len": 21},
        {"en": True, "type": "SMA", "len": 50},
        {"en": False, "type": "SMA", "len": 200},
        {"en": False, "type": "EMA", "len": 10},
        {"en": False, "type": "SMA", "len": 150},
    ]
    default_presets = {
        "🏆 CAN SLIM & Growth Breakout": {
            "exchanges": ["NSE"],
            "sectors": [],
            "industries": [],
            "basic_industries": [],
            "indices": [],
            "index_match_mode": "Match ANY (OR)",
            "min_mcap_cr": 1000,
            "vol_period_days": 60,
            "min_vol_cr": 5.0,
            "en_ipo": False,
            "ipo_filter": "All Stocks (No IPO Filter)",
            "en_eps_q": True,
            "min_eps_q": 15.0,
            "en_sales_q": True,
            "min_sales_q": 10.0,
            "allow_na_growth": True,
            "en_rs_rating": True,
            "min_rs_rating": 80,
            "en_adr": True,
            "min_adr": 2.5,
            "en_above_52l": True,
            "min_above_52l": 20,
            "en_below_52h": True,
            "max_below_52h": 25,
            "en_circuit": True,
            "circuit_val": ["2%", "5%", "10%"],
            "selected_perf_labels": ["1 Week", "1 Month", "3 Months", "6 Months"],
            "max_results": 4000,
            "ma_configs": default_ma_configs,
            "perf_configs": {
                c: {"en": False, "val": 0.0}
                for c in ["Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y"]
            },
            # --- PATTERN & TRIGGER PRESETS ---
            "en_patterns": False,
            "pat_flat": True,
            "pat_flag": True,
            "pat_asc_tri": True,
            "pat_desc_tri": True,
            "pat_sym_tri": True,
            "pat_inside": False,
            "pat_ema21": False,
            "pat_ema10": False,
            "pat_gap_rev": False,
            # --- CUSTOM TV FILTERS ---
            "f_en_price_chk": True,
            "f_min_price_val": 30.0,
            "f_en_chg_chk": True,
            "f_min_chg_val": 3.0,
            "f_en_avg_vol_chk": True,
            "f_vol_period_days_tv": 30,
            "f_min_avg_vol_k_val": 200.0,
            "f_en_rel_vol_chk": True,
            "f_min_rel_vol_val": 3.0,
            "f_en_new_high_chk": False,
            "f_new_high_period_val": "1 month",
        },
    }
    return load_data_from_db("filter_presets", PRESETS_FILE, default_presets, preloaded_docs=preloaded_docs)


def save_filter_presets(presets_dict):
    save_data_to_db("filter_presets", presets_dict, PRESETS_FILE)


def load_fundamental_reports(preloaded_docs=None):
    return load_data_from_db("fundamental_reports", REPORTS_FILE, {}, preloaded_docs=preloaded_docs)


def save_fundamental_reports(reports_dict):
    save_data_to_db("fundamental_reports", reports_dict, REPORTS_FILE)


def load_market_briefings(preloaded_docs=None):
    return load_data_from_db("market_briefings", BRIEFINGS_FILE, {}, preloaded_docs=preloaded_docs)


def save_market_briefings(briefings_dict):
    save_data_to_db("market_briefings", briefings_dict, BRIEFINGS_FILE)


def load_tradebook(preloaded_docs=None):
    default_tb = {"config": {"starting_capital": 500000.0}, "trades": []}
    return load_data_from_db("tradebook", TRADEBOOK_FILE, default_tb, preloaded_docs=preloaded_docs)


def save_tradebook(tb_dict):
    save_data_to_db("tradebook", tb_dict, TRADEBOOK_FILE)


def load_catalyst_reports(preloaded_docs=None):
    return load_data_from_db("catalyst_reports", CATALYSTS_FILE, {}, preloaded_docs=preloaded_docs)


def save_catalyst_reports(catalysts_dict):
    save_data_to_db("catalyst_reports", catalysts_dict, CATALYSTS_FILE)


def load_sector_overrides(preloaded_docs=None):
    return load_data_from_db("sector_master_overrides", SECTOR_OVERRIDES_FILE, {}, preloaded_docs=preloaded_docs)


def save_sector_overrides(overrides_dict):
    save_data_to_db("sector_master_overrides", overrides_dict, SECTOR_OVERRIDES_FILE)
    st.session_state["_sector_overrides_ver"] = st.session_state.get("_sector_overrides_ver", 0) + 1


def get_overrides_signature(overrides_dict=None):
    """Fast deterministic cache key for NSE sector overrides."""
    if overrides_dict is None:
        overrides_dict = st.session_state.get("sector_overrides") or {}
    ver = st.session_state.get("_sector_overrides_ver", 0)
    if not isinstance(overrides_dict, dict):
        return (ver, 0, 0)
    resolved_cnt = sum(
        1 for v in overrides_dict.values()
        if isinstance(v, dict) and v.get("Sector") and v.get("Sector") != "Unclassified"
    )
    return (ver, len(overrides_dict), resolved_cnt)


def load_chart_settings(preloaded_docs=None):
    saved = load_data_from_db("chart_settings", CHART_SETTINGS_FILE, {}, preloaded_docs=preloaded_docs)
    merged = dict(DEFAULT_CHART_SETTINGS)
    if isinstance(saved, dict):
        merged.update(saved)
    return merged


def save_chart_settings(settings_dict):
    save_data_to_db("chart_settings", settings_dict, CHART_SETTINGS_FILE)


def load_breadth_history(preloaded_docs=None):
    """Loads persisted daily NSE Market Breadth snapshots keyed by YYYY-MM-DD."""
    data = load_data_from_db("breadth_history", BREADTH_HISTORY_FILE, {}, preloaded_docs=preloaded_docs)
    return data if isinstance(data, dict) else {}


def save_breadth_history(breadth_dict):
    """Persists daily NSE Market Breadth snapshots to Firestore + local backup."""
    save_data_to_db("breadth_history", breadth_dict, BREADTH_HISTORY_FILE)


# ==========================================
# SESSION STATE INITIALIZATION & SYNC
# ==========================================

def reload_session_state_from_db():
    """Clears the Firestore RAM cache and reloads all persisted user state (for Desktop/iPhone sync)."""
    _preload_all_firestore_docs.clear()
    preloaded_docs = _preload_all_firestore_docs()
    if preloaded_docs is None:
        _preload_all_firestore_docs.clear()

    st.session_state.watchlists = load_watchlists(preloaded_docs=preloaded_docs)
    wl_keys = list(st.session_state.watchlists.keys())
    if wl_keys and st.session_state.get("active_watchlist_name") not in st.session_state.watchlists:
        st.session_state.active_watchlist_name = wl_keys[0]
    st.session_state.filter_presets = load_filter_presets(preloaded_docs=preloaded_docs)
    st.session_state.fundamental_reports = load_fundamental_reports(preloaded_docs=preloaded_docs)
    st.session_state.market_briefings = load_market_briefings(preloaded_docs=preloaded_docs)
    st.session_state.tradebook = load_tradebook(preloaded_docs=preloaded_docs)
    st.session_state.catalyst_reports = load_catalyst_reports(preloaded_docs=preloaded_docs)
    st.session_state.sector_overrides = load_sector_overrides(preloaded_docs=preloaded_docs)
    st.session_state.chart_settings = load_chart_settings(preloaded_docs=preloaded_docs)
    st.session_state.breadth_history = load_breadth_history(preloaded_docs=preloaded_docs)
    st.session_state._sector_overrides_ver = st.session_state.get("_sector_overrides_ver", 0) + 1
    st.session_state.pop("_cls_bundle_cache", None)


def init_session_state():
    core_keys = (
        "watchlists",
        "filter_presets",
        "fundamental_reports",
        "market_briefings",
        "tradebook",
        "catalyst_reports",
        "sector_overrides",
        "chart_settings",
        "breadth_history",
    )

    # Single cached Firestore batch query on cold start / browser refresh
    preloaded_docs = None
    if any(k not in st.session_state for k in core_keys):
        preloaded_docs = _preload_all_firestore_docs()
        if preloaded_docs is None:
            _preload_all_firestore_docs.clear()

    if "watchlists" not in st.session_state:
        st.session_state.watchlists = load_watchlists(preloaded_docs=preloaded_docs)
    if "active_watchlist_name" not in st.session_state:
        st.session_state.active_watchlist_name = list(st.session_state.watchlists.keys())[0]
    if "filter_presets" not in st.session_state:
        st.session_state.filter_presets = load_filter_presets(preloaded_docs=preloaded_docs)
    if "fundamental_reports" not in st.session_state:
        st.session_state.fundamental_reports = load_fundamental_reports(preloaded_docs=preloaded_docs)
    if "market_briefings" not in st.session_state:
        st.session_state.market_briefings = load_market_briefings(preloaded_docs=preloaded_docs)
    if "tradebook" not in st.session_state:
        st.session_state.tradebook = load_tradebook(preloaded_docs=preloaded_docs)
    if "catalyst_reports" not in st.session_state:
        st.session_state.catalyst_reports = load_catalyst_reports(preloaded_docs=preloaded_docs)
    if "sector_overrides" not in st.session_state:
        st.session_state.sector_overrides = load_sector_overrides(preloaded_docs=preloaded_docs)
    if "chart_settings" not in st.session_state:
        st.session_state.chart_settings = load_chart_settings(preloaded_docs=preloaded_docs)
    if "breadth_history" not in st.session_state:
        st.session_state.breadth_history = load_breadth_history(preloaded_docs=preloaded_docs)

    if "_sector_overrides_ver" not in st.session_state:
        st.session_state._sector_overrides_ver = 0
    if "active_scan_summary" not in st.session_state:
        st.session_state.active_scan_summary = {}
    if "rs_rating_map" not in st.session_state:
        st.session_state.rs_rating_map = {}
    if "pattern_overlays" not in st.session_state:
        st.session_state.pattern_overlays = {}
    if "reset_counter" not in st.session_state:
        st.session_state.reset_counter = 0
    if "scan_sel_counter" not in st.session_state:
        st.session_state.scan_sel_counter = 0
    if "wl_sel_counter" not in st.session_state:
        st.session_state.wl_sel_counter = 0
