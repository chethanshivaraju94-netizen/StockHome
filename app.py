import inspect
import streamlit as st
import streamlit.components.v1 as components
from modules.config import TABLE_CUSTOM_CSS, EXHAUSTIVE_INDICES
from modules.state import init_session_state, save_filter_presets
from modules.data import get_classification_hierarchy, clear_live_market_caches

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="StockHome",
    page_icon="🏡",
    layout="wide",
)

# Streamlit v1.35+ native logo placement
try:
    st.logo("StockHome Logo.png")
except AttributeError:
    pass

st.markdown(TABLE_CUSTOM_CSS, unsafe_allow_html=True)

# Initialize all Session State variables via single-batch Firestore read
init_session_state()

# Use session-memoized official NSE 4-tier hierarchy (O(1) on reruns)
nse_hierarchy = get_classification_hierarchy()

st.title("🏡 StockHome")
st.markdown(
    "Professional **Screener**, **Sector & Industry Analysis**, **Market Breadth**, "
    "**Stock Research & Peers**, **Watchlists**, and **Tradebook**."
)

# ==========================================
# SIDEBAR CONTROLS & STRATEGY PRESETS
# ==========================================

try:
    st.sidebar.image("StockHome Logo.png", use_container_width=True)
except Exception:
    pass

if st.sidebar.button(
    "🔄 Refresh Live Market Data",
    use_container_width=True,
    help="Clears cached NSE scanner & chart OHLCV snapshots to pull fresh live prices.",
):
    clear_live_market_caches()
    st.session_state.rs_rating_map = {}
    st.toast("🔄 Live market caches refreshed!", icon="⚡")
    st.rerun()

st.sidebar.markdown("### 💾 Saved Filter Presets")
preset_names = list(st.session_state.filter_presets.keys())
selected_preset_name = st.sidebar.selectbox(
    "Load or Update Strategy Preset:",
    options=preset_names,
    index=0 if preset_names else None,
    key="sb_preset_selector",
)

col_load, col_update, col_del = st.sidebar.columns([1.2, 1.2, 0.9])
with col_load:
    if st.sidebar.button("⚡ Load", use_container_width=True, type="primary"):
        if selected_preset_name in st.session_state.filter_presets:
            p = st.session_state.filter_presets[selected_preset_name]
            st.session_state["f_exchanges"] = ["NSE"]
            st.session_state["f_sectors"] = p.get("sectors", [])
            st.session_state["f_industries"] = p.get("industries", [])
            st.session_state["f_basic_industries"] = p.get("basic_industries", [])
            st.session_state["f_indices"] = [x for x in p.get("indices", []) if x in EXHAUSTIVE_INDICES]
            st.session_state["f_index_match_mode"] = p.get("index_match_mode", "Match ANY (OR)")
            st.session_state["f_en_mcap"] = p.get("en_mcap", True)
            st.session_state["f_min_mcap"] = p.get("min_mcap_cr", 1000)
            st.session_state["f_vol_period"] = p.get("vol_period_days", 60)
            st.session_state["f_en_vol"] = p.get("en_vol", True)
            st.session_state["f_min_vol"] = p.get("min_vol_cr", 5.0)
            st.session_state["f_en_ipo"] = p.get("en_ipo", False)
            st.session_state["f_ipo"] = p.get("ipo_filter", "All Stocks (No IPO Filter)")
            st.session_state["f_en_eps_q"] = p.get("en_eps_q", False)
            st.session_state["f_min_eps_q"] = p.get("min_eps_q", 10.0)
            st.session_state["f_en_sales_q"] = p.get("en_sales_q", False)
            st.session_state["f_min_sales_q"] = p.get("min_sales_q", 10.0)
            st.session_state["f_allow_na_growth"] = p.get("allow_na_growth", True)
            st.session_state["f_en_rs_rating"] = p.get("en_rs_rating", True)
            st.session_state["f_min_rs_rating"] = p.get("min_rs_rating", 80)
            st.session_state["f_en_adr"] = p.get("en_adr", True)
            st.session_state["f_min_adr"] = p.get("min_adr", 2.25)
            st.session_state["f_en_52l"] = p.get("en_above_52l", True)
            st.session_state["f_min_52l"] = p.get("min_above_52l", 20)
            st.session_state["f_en_52h"] = p.get("en_below_52h", True)
            st.session_state["f_max_52h"] = p.get("max_below_52h", 30)
            st.session_state["f_en_circuit"] = p.get("en_circuit", True)

            c_val = p.get("circuit_val", ["2%", "5%", "10%"])
            st.session_state["f_circuit_val"] = c_val if isinstance(c_val, list) else ["2%", "5%", "10%"]

            st.session_state["f_perf_labels"] = p.get("selected_perf_labels", ["1 Week", "1 Month", "3 Months", "6 Months"])
            st.session_state["f_max_res"] = p.get("max_results", 4000)

            # Load Custom TV Filters
            st.session_state["f_en_price_chk"] = p.get("f_en_price_chk", True)
            st.session_state["f_min_price_val"] = p.get("f_min_price_val", 30.0)
            st.session_state["f_en_chg_chk"] = p.get("f_en_chg_chk", True)
            st.session_state["f_min_chg_val"] = p.get("f_min_chg_val", 3.0)
            st.session_state["f_en_avg_vol_chk"] = p.get("f_en_avg_vol_chk", True)
            st.session_state["f_vol_period_days_tv"] = p.get("f_vol_period_days_tv", 30)
            st.session_state["f_min_avg_vol_k_val"] = p.get("f_min_avg_vol_k_val", 200.0)
            st.session_state["f_en_rel_vol_chk"] = p.get("f_en_rel_vol_chk", True)
            st.session_state["f_min_rel_vol_val"] = p.get("f_min_rel_vol_val", 3.0)
            st.session_state["f_en_new_high_chk"] = p.get("f_en_new_high_chk", False)
            st.session_state["f_new_high_period_val"] = p.get("f_new_high_period_val", "1 month")

            ma_cfgs = p.get("ma_configs", [])
            for i, cfg in enumerate(ma_cfgs, 1):
                st.session_state[f"ma_{i}_en"] = cfg.get("en", False)
                st.session_state[f"ma_{i}_type"] = cfg.get("type", "SMA")
                st.session_state[f"ma_{i}_len"] = cfg.get("len", 50)

            perf_cfgs = p.get("perf_configs", {})
            for c_key, p_val in perf_cfgs.items():
                st.session_state[f"en_perf_{c_key}"] = p_val.get("en", False)
                st.session_state[f"val_perf_{c_key}"] = p_val.get("val", 0.0)

            st.success(f"Loaded '{selected_preset_name}'!")
            st.rerun()


def _build_current_preset_payload():
    return {
        "exchanges": ["NSE"],
        "sectors": st.session_state.get("f_sectors", []),
        "industries": st.session_state.get("f_industries", []),
        "basic_industries": st.session_state.get("f_basic_industries", []),
        "indices": st.session_state.get("f_indices", []),
        "index_match_mode": st.session_state.get("f_index_match_mode", "Match ANY (OR)"),
        "en_mcap": st.session_state.get("f_en_mcap", True),
        "min_mcap_cr": st.session_state.get("f_min_mcap", 1000),
        "vol_period_days": st.session_state.get("f_vol_period", 60),
        "en_vol": st.session_state.get("f_en_vol", True),
        "min_vol_cr": st.session_state.get("f_min_vol", 5.0),
        "en_ipo": st.session_state.get("f_en_ipo", False),
        "ipo_filter": st.session_state.get("f_ipo", "All Stocks (No IPO Filter)"),
        "en_eps_q": st.session_state.get("f_en_eps_q", False),
        "min_eps_q": st.session_state.get("f_min_eps_q", 10.0),
        "en_sales_q": st.session_state.get("f_en_sales_q", False),
        "min_sales_q": st.session_state.get("f_min_sales_q", 10.0),
        "allow_na_growth": st.session_state.get("f_allow_na_growth", True),
        "en_rs_rating": st.session_state.get("f_en_rs_rating", True),
        "min_rs_rating": st.session_state.get("f_min_rs_rating", 80),
        "en_adr": st.session_state.get("f_en_adr", True),
        "min_adr": st.session_state.get("f_min_adr", 2.25),
        "en_above_52l": st.session_state.get("f_en_52l", True),
        "min_above_52l": st.session_state.get("f_min_52l", 20),
        "en_below_52h": st.session_state.get("f_en_52h", True),
        "max_below_52h": st.session_state.get("f_max_52h", 30),
        "en_circuit": st.session_state.get("f_en_circuit", True),
        "circuit_val": st.session_state.get("f_circuit_val", ["2%", "5%", "10%"]),
        "selected_perf_labels": st.session_state.get("f_perf_labels", ["1 Week", "1 Month", "3 Months", "6 Months"]),
        "max_results": st.session_state.get("f_max_res", 4000),
        "f_en_price_chk": st.session_state.get("f_en_price_chk", True),
        "f_min_price_val": st.session_state.get("f_min_price_val", 30.0),
        "f_en_chg_chk": st.session_state.get("f_en_chg_chk", True),
        "f_min_chg_val": st.session_state.get("f_min_chg_val", 3.0),
        "f_en_avg_vol_chk": st.session_state.get("f_en_avg_vol_chk", True),
        "f_vol_period_days_tv": st.session_state.get("f_vol_period_days_tv", 30),
        "f_min_avg_vol_k_val": st.session_state.get("f_min_avg_vol_k_val", 200.0),
        "f_en_rel_vol_chk": st.session_state.get("f_en_rel_vol_chk", True),
        "f_min_rel_vol_val": st.session_state.get("f_min_rel_vol_val", 3.0),
        "f_en_new_high_chk": st.session_state.get("f_en_new_high_chk", False),
        "f_new_high_period_val": st.session_state.get("f_new_high_period_val", "1 month"),
        "ma_configs": [
            {
                "en": st.session_state.get(f"ma_{i}_en", False),
                "type": st.session_state.get(f"ma_{i}_type", "SMA"),
                "len": st.session_state.get(f"ma_{i}_len", 50),
            }
            for i in range(1, 6)
        ],
        "perf_configs": {
            col: {
                "en": st.session_state.get(f"en_perf_{col}", False),
                "val": st.session_state.get(f"val_perf_{col}", 0.0),
            }
            for col in ["Perf.W", "Perf.1M", "Perf.3M", "Perf.6M", "Perf.YTD", "Perf.Y"]
        },
    }


with col_update:
    if st.sidebar.button("🔄 Update", use_container_width=True):
        if selected_preset_name in st.session_state.filter_presets:
            st.session_state.filter_presets[selected_preset_name] = _build_current_preset_payload()
            save_filter_presets(st.session_state.filter_presets)
            st.success(f"Updated '{selected_preset_name}'!")
            st.rerun()

with col_del:
    if st.sidebar.button("🗑️ Del", use_container_width=True):
        if len(preset_names) > 1 and selected_preset_name in st.session_state.filter_presets:
            del st.session_state.filter_presets[selected_preset_name]
            save_filter_presets(st.session_state.filter_presets)
            st.rerun()

with st.sidebar.expander("➕ Save Current Filters as New Preset"):
    with st.form("save_preset_form", clear_on_submit=True):
        new_preset_name = st.text_input("Preset Name:", placeholder="e.g., Breakout Momentum")
        if st.form_submit_button("💾 Save Preset", use_container_width=True):
            if new_preset_name:
                st.session_state.filter_presets[new_preset_name] = _build_current_preset_payload()
                save_filter_presets(st.session_state.filter_presets)
                st.success(f"Saved preset '{new_preset_name}'!")
                st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("⚡ **Auto-Update Enabled:** Adjusting any filter below updates results instantly.")

# ----------------------------------------------------
# 0. CUSTOM TV FILTERS
# ----------------------------------------------------
st.sidebar.header("0. Custom TV Filters")
c_p1, c_p2 = st.sidebar.columns([1.1, 0.9])
with c_p1:
    en_price = st.checkbox("Min Price (₹)", value=st.session_state.get("f_en_price_chk", True), key="f_en_price_chk")
with c_p2:
    st.number_input("Price >=", value=st.session_state.get("f_min_price_val", 30.0), disabled=not en_price, key="f_min_price_val", label_visibility="collapsed")

c_c1, c_c2 = st.sidebar.columns([1.1, 0.9])
with c_c1:
    en_chg = st.checkbox("Min Chg %", value=st.session_state.get("f_en_chg_chk", True), key="f_en_chg_chk")
with c_c2:
    st.number_input("Chg % >", value=st.session_state.get("f_min_chg_val", 3.0), disabled=not en_chg, key="f_min_chg_val", label_visibility="collapsed")

st.sidebar.markdown("<div style='height: 5px;'></div>", unsafe_allow_html=True)
en_avg_vol = st.sidebar.checkbox("Avg Vol", value=st.session_state.get("f_en_avg_vol_chk", True), key="f_en_avg_vol_chk")
c_v1, c_v2 = st.sidebar.columns([1, 1])
with c_v1:
    st.selectbox("Days", options=[10, 30, 60, 90], index=[10, 30, 60, 90].index(st.session_state.get("f_vol_period_days_tv", 30)), disabled=not en_avg_vol, key="f_vol_period_days_tv")
with c_v2:
    st.number_input("Vol >", value=st.session_state.get("f_min_avg_vol_k_val", 200000.0), disabled=not en_avg_vol, key="f_min_avg_vol_k_val", label_visibility="collapsed")

c_r1, c_r2 = st.sidebar.columns([1.1, 0.9])
with c_r1:
    en_rel_vol = st.checkbox("Rel Vol", value=st.session_state.get("f_en_rel_vol_chk", True), key="f_en_rel_vol_chk")
with c_r2:
    st.number_input("Rel Vol >", value=st.session_state.get("f_min_rel_vol_val", 3.0), disabled=not en_rel_vol, key="f_min_rel_vol_val", label_visibility="collapsed")

st.sidebar.markdown("<div style='height: 5px;'></div>", unsafe_allow_html=True)
c_nh1, c_nh2 = st.sidebar.columns([1.1, 0.9])
with c_nh1:
    en_new_high = st.checkbox("New High", value=st.session_state.get("f_en_new_high_chk", False), key="f_en_new_high_chk")
with c_nh2:
    st.selectbox(
        "Period",
        options=["1 month", "3 months", "6 months", "52 weeks", "All Time"],
        index=["1 month", "3 months", "6 months", "52 weeks", "All Time"].index(st.session_state.get("f_new_high_period_val", "1 month")),
        disabled=not en_new_high,
        key="f_new_high_period_val",
        label_visibility="collapsed",
    )

# ----------------------------------------------------
# 1. EXCHANGE & UNIVERSE (NSE LOCKED)
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("1. Exchange & Universe")
st.session_state["f_exchanges"] = ["NSE"]
st.sidebar.caption("🏛️ **Active Exchange:** NSE (Locked)")

# ----------------------------------------------------
# 1B. OFFICIAL NSE 3-TIER FILTERS & INDICES (DYNAMIC)
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("🏛️ Official NSE Filters & Indices")

sector_options = nse_hierarchy["sectors"]
if "f_sectors" in st.session_state:
    st.session_state["f_sectors"] = [x for x in st.session_state["f_sectors"] if x in sector_options]

sector_choice = st.sidebar.multiselect(
    f"NSE Sector ({len(sector_options)} Official Sectors):",
    options=sector_options,
    default=st.session_state.get("f_sectors", []),
    key="f_sectors",
)

if sector_choice:
    industry_options = sorted({
        ind
        for sec in sector_choice
        for ind in nse_hierarchy["sector_to_industries"].get(sec, [])
    })
else:
    industry_options = nse_hierarchy["all_industries"]

if "f_industries" in st.session_state:
    st.session_state["f_industries"] = [x for x in st.session_state["f_industries"] if x in industry_options]

industry_choice = st.sidebar.multiselect(
    f"NSE Industry ({len(industry_options)} Official Industries):",
    options=industry_options,
    default=st.session_state.get("f_industries", []),
    key="f_industries",
)

if industry_choice:
    basic_industry_options = sorted({
        bi
        for ind in industry_choice
        for bi in nse_hierarchy["industry_to_basic"].get(ind, [])
    })
elif sector_choice:
    basic_industry_options = sorted({
        bi
        for sec in sector_choice
        for bi in nse_hierarchy["sector_to_basic"].get(sec, [])
    })
else:
    basic_industry_options = nse_hierarchy["all_basic_industries"]

if "f_basic_industries" in st.session_state:
    st.session_state["f_basic_industries"] = [
        x for x in st.session_state["f_basic_industries"] if x in basic_industry_options
    ]

st.sidebar.multiselect(
    f"NSE Basic Industry ({len(basic_industry_options)} Basic Industries):",
    options=basic_industry_options,
    default=st.session_state.get("f_basic_industries", []),
    key="f_basic_industries",
)

if "f_indices" in st.session_state:
    st.session_state["f_indices"] = [x for x in st.session_state["f_indices"] if x in EXHAUSTIVE_INDICES]

selected_indices = st.sidebar.multiselect(
    f"NSE Index Membership ({len(EXHAUSTIVE_INDICES)} Available):",
    options=EXHAUSTIVE_INDICES,
    default=st.session_state.get("f_indices", []),
    key="f_indices",
)

match_mode_options = ["Match ANY (OR)", "Match ALL (AND)"]
curr_match_mode = st.session_state.get("f_index_match_mode", "Match ANY (OR)")
if curr_match_mode not in match_mode_options:
    curr_match_mode = "Match ANY (OR)"
st.sidebar.radio(
    "Multi-Index Match Logic:",
    options=match_mode_options,
    index=match_mode_options.index(curr_match_mode),
    horizontal=True,
    key="f_index_match_mode",
    disabled=(len(selected_indices) < 2),
    help="OR combines stocks from any selected index; AND keeps only stocks present in every selected index.",
)

# ----------------------------------------------------
# 2. FUNDAMENTAL, LIQUIDITY & IPO DATE
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("2. Fundamental, Liquidity & IPO Date")

en_mcap = st.sidebar.checkbox("Filter by Min Market Cap", value=st.session_state.get("f_en_mcap", True), key="f_en_mcap")
st.sidebar.number_input("Min Market Cap (₹ Crores):", min_value=0, value=st.session_state.get("f_min_mcap", 1000), step=100, key="f_min_mcap", disabled=not en_mcap)

st.sidebar.selectbox("Average Volume Period (Total Value):", options=[10, 30, 60, 90], index=[10, 30, 60, 90].index(st.session_state.get("f_vol_period", 60)), format_func=lambda x: f"{x} Days", key="f_vol_period")

en_vol = st.sidebar.checkbox("Filter by Min Avg Rupee Volume", value=st.session_state.get("f_en_vol", True), key="f_en_vol")
st.sidebar.number_input("Min Avg Rupee Volume (₹ Cr):", min_value=0.0, value=st.session_state.get("f_min_vol", 5.0), step=0.5, key="f_min_vol", disabled=not en_vol)

en_ipo = st.sidebar.checkbox("Filter by IPO Listing Age", value=st.session_state.get("f_en_ipo", False), key="f_en_ipo")
ipo_filter_options = [
    "All Stocks (No IPO Filter)", "Recent IPO: Past 1 Month", "Recent IPO: Past 3 Months",
    "Recent IPO: Past 6 Months", "Recent IPO: Past 1 Year", "Recent IPO: Past 2 Years",
    "Seasoned: Listed > 1 Year Ago", "Seasoned: Listed > 3 Years Ago", "Seasoned: Listed > 5 Years Ago",
]
st.sidebar.selectbox("IPO Date / Listing Age Filter:", options=ipo_filter_options, index=ipo_filter_options.index(st.session_state.get("f_ipo", "All Stocks (No IPO Filter)")), key="f_ipo", disabled=not en_ipo)

# ----------------------------------------------------
# 2B. QUARTERLY YOY FUNDAMENTAL GROWTH
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("2B. Quarterly YoY Fundamental Growth")
en_eps_q = st.sidebar.checkbox("Filter by Min Quarterly YoY EPS Growth %", value=st.session_state.get("f_en_eps_q", False), key="f_en_eps_q")
st.sidebar.slider("Min Quarterly YoY EPS Growth %:", min_value=-50.0, max_value=200.0, value=float(st.session_state.get("f_min_eps_q", 10.0)), step=5.0, key="f_min_eps_q", disabled=not en_eps_q)
en_sales_q = st.sidebar.checkbox("Filter by Min Quarterly YoY Sales Growth %", value=st.session_state.get("f_en_sales_q", False), key="f_en_sales_q")
st.sidebar.slider("Min Quarterly YoY Sales Growth %:", min_value=-50.0, max_value=200.0, value=float(st.session_state.get("f_min_sales_q", 10.0)), step=5.0, key="f_min_sales_q", disabled=not en_sales_q)
st.sidebar.checkbox("Pass stocks with missing (N/A) TradingView growth data", value=st.session_state.get("f_allow_na_growth", True), key="f_allow_na_growth", help="TradingView sometimes lags on quarterly data for Indian small-caps. Checking this ensures great technical setups aren't dropped.")

# ----------------------------------------------------
# 3. TREND & MOVING AVERAGES (5 MAs)
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("3. Trend & Moving Averages (5 MAs)")
default_ma_configs = [
    {"en": True, "type": "EMA", "len": 21},
    {"en": True, "type": "SMA", "len": 50},
    {"en": False, "type": "SMA", "len": 200},
    {"en": False, "type": "EMA", "len": 10},
    {"en": False, "type": "SMA", "len": 150},
]
for i, cfg in enumerate(default_ma_configs, 1):
    c1, c2, c3 = st.sidebar.columns([1.8, 1.6, 1.6])
    with c1: st.checkbox(f"MA {i} >", value=st.session_state.get(f"ma_{i}_en", cfg["en"]), key=f"ma_{i}_en")
    with c2: st.selectbox("Type", ["EMA", "SMA"], index=0 if st.session_state.get(f"ma_{i}_type", cfg["type"]) == "EMA" else 1, key=f"ma_{i}_type", label_visibility="collapsed")
    with c3: st.number_input("Len", min_value=1, max_value=500, value=st.session_state.get(f"ma_{i}_len", cfg["len"]), step=1, key=f"ma_{i}_len", label_visibility="collapsed")

# ----------------------------------------------------
# 4. VOLATILITY & 52-WEEK RANGE
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("4. Volatility & 52-Week Range")
en_adr = st.sidebar.checkbox("Filter by Min ADR %", value=st.session_state.get("f_en_adr", True), key="f_en_adr")
st.sidebar.slider("Min ADR % (TradingView Standard):", min_value=0.0, max_value=10.0, value=st.session_state.get("f_min_adr", 2.25), step=0.25, key="f_min_adr", disabled=not en_adr)
en_52l = st.sidebar.checkbox("Filter by Min % Above 52-Week Low", value=st.session_state.get("f_en_52l", True), key="f_en_52l")
st.sidebar.slider("Min % Above 52-Week Low:", min_value=0, max_value=100, value=st.session_state.get("f_min_52l", 20), step=5, key="f_min_52l", disabled=not en_52l)
en_52h = st.sidebar.checkbox("Filter by Max % Below 52-Week High", value=st.session_state.get("f_en_52h", True), key="f_en_52h")
st.sidebar.slider("Max % Below 52-Week High:", min_value=0, max_value=50, value=st.session_state.get("f_max_52h", 30), step=5, key="f_max_52h", disabled=not en_52h)

# ----------------------------------------------------
# 4B. CIRCUIT LIMIT PROTECTION
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("4B. Circuit Limit Protection")
c_cb, c_sb = st.sidebar.columns([1.1, 1.4])
with c_cb:
    en_circuit = st.checkbox("Exclude Circuit:", value=st.session_state.get("f_en_circuit", True), key="f_en_circuit")
with c_sb:
    default_circuits = st.session_state.get("f_circuit_val", ["2%", "5%", "10%"])
    if isinstance(default_circuits, str): default_circuits = ["2%", "5%", "10%"]
    st.multiselect("Circuit Bands to Exclude:", options=["2%", "5%", "10%"], default=default_circuits, key="f_circuit_val", disabled=not en_circuit, label_visibility="collapsed")

# ----------------------------------------------------
# 5. PERFORMANCE % & IBD RS RATING
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("5. Performance % & IBD RS Rating")
en_rs_rating = st.sidebar.checkbox("Filter by Min IBD RS Rating (1-99)", value=st.session_state.get("f_en_rs_rating", True), key="f_en_rs_rating")
st.sidebar.slider("Min IBD RS Rating (1-99 Market Percentile):", min_value=1, max_value=99, value=st.session_state.get("f_min_rs_rating", 80), step=1, key="f_min_rs_rating", disabled=not en_rs_rating)

perf_options = {
    "1 Week": ("Perf.W", "Perf % 1W"), "1 Month": ("Perf.1M", "Perf % 1M"),
    "3 Months": ("Perf.3M", "Perf % 3M"), "6 Months": ("Perf.6M", "Perf % 6M"),
    "YTD": ("Perf.YTD", "Perf % YTD"), "1 Year": ("Perf.Y", "Perf % 1Y"),
}
st.sidebar.multiselect("Display Perf % Columns in Table:", options=list(perf_options.keys()), default=st.session_state.get("f_perf_labels", ["1 Week", "1 Month", "3 Months", "6 Months"]), key="f_perf_labels")

st.sidebar.caption("Optional Minimum Performance % Thresholds:")
p_cols = st.sidebar.columns(2)
for idx, (label, (tv_col, disp_label)) in enumerate(perf_options.items()):
    with p_cols[idx % 2]:
        st.checkbox(f"Min {label} >", value=st.session_state.get(f"en_perf_{tv_col}", False), key=f"en_perf_{tv_col}")
        st.number_input(f"Min % ({label})", min_value=-100.0, max_value=10000.0, value=st.session_state.get(f"val_perf_{tv_col}", 0.0), step=5.0, key=f"val_perf_{tv_col}", label_visibility="collapsed")

# ----------------------------------------------------
# 6. DISPLAY SETTINGS
# ----------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("6. Display Settings")
st.sidebar.slider("Max Results to Fetch:", min_value=1000, max_value=5000, value=st.session_state.get("f_max_res", 4000), step=250, key="f_max_res")

# ==========================================
# RENDER MAIN TABS (LAZY EXECUTION WHEN SUPPORTED)
# ==========================================
_TAB_LABELS = [
    "🔎 Screener",
    "🔥 Sector & Industry Analysis",
    "🌐 Market Breadth",
    "🔍 Stock Research & Peers",
    "⭐ Watchlists",
    "📓 Tradebook",
]
_RESEARCH_TAB_LABEL = _TAB_LABELS[3]

_tabs_params = inspect.signature(st.tabs).parameters
_supports_lazy_tabs = "on_change" in _tabs_params and "key" in _tabs_params

_pending_tab_switch = st.session_state.pop("_switch_to_research_tab", False)
if _supports_lazy_tabs:
    if _pending_tab_switch:
        st.session_state["main_nav_tab"] = _RESEARCH_TAB_LABEL
        st.session_state["_research_scroll_top"] = True
    tab_screener, tab_industry, tab_breadth, tab_search, tab_watchlists, tab_tradebook = st.tabs(
        _TAB_LABELS,
        on_change="rerun",
        key="main_nav_tab",
    )
else:
    tab_screener, tab_industry, tab_breadth, tab_search, tab_watchlists, tab_tradebook = st.tabs(_TAB_LABELS)


def _is_tab_active(tab_container):
    """Returns True if the tab is selected (or if running on older Streamlit without .open)."""
    return getattr(tab_container, "open", None) is not False


if _is_tab_active(tab_screener):
    with tab_screener:
        from tabs.screener_tab import render_screener_tab
        render_screener_tab()

if _is_tab_active(tab_industry):
    with tab_industry:
        from tabs.industry_analytics_tab import render_industry_analytics_tab
        render_industry_analytics_tab()

if _is_tab_active(tab_breadth):
    with tab_breadth:
        from tabs.breadth_tab import render_breadth_tab
        render_breadth_tab()

if _is_tab_active(tab_search):
    with tab_search:
        from tabs.search_tab import render_search_tab
        render_search_tab()

if _is_tab_active(tab_watchlists):
    with tab_watchlists:
        from tabs.watchlist_tab import render_watchlist_tab
        render_watchlist_tab()

if _is_tab_active(tab_tradebook):
    with tab_tradebook:
        from tabs.tradebook_tab import render_tradebook_tab
        render_tradebook_tab()

# Fallback JS tab switcher ONLY for older Streamlit versions without stateful st.tabs
if _pending_tab_switch and not _supports_lazy_tabs:
    components.html(
        """
        <script>
          setTimeout(() => {
            try {
              const tabs = window.parent.document.querySelectorAll('button[data-baseweb="tab"]');
              for (const t of tabs) {
                if (t.innerText && t.innerText.includes("Stock Research")) {
                  t.click();
                  break;
                }
              }
              const mainSec = window.parent.document.querySelector('section.main')
                           || window.parent.document.querySelector('[data-testid="stAppViewContainer"]');
              if (mainSec) mainSec.scrollTo({ top: 0, behavior: 'smooth' });
              window.parent.scrollTo({ top: 0, behavior: 'smooth' });
            } catch (e) {}
          }, 120);
        </script>
        """,
        height=0,
    )
