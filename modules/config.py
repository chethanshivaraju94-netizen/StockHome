import re

# Custom Table CSS for Zero-Truncation Display
TABLE_CUSTOM_CSS = """
<style>
div[data-testid="stTable"] {
    overflow-x: auto !important;
}
div[data-testid="stTable"] table {
    width: 100% !important;
    border-collapse: collapse !important;
    font-size: 13px !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
div[data-testid="stTable"] th {
    padding: 8px 12px !important;
    text-align: center !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    background-color: #1E222D !important;
    color: #E0E2EC !important;
    border-bottom: 2px solid #2B2F3E !important;
    min-width: 85px !important;
}
div[data-testid="stTable"] td {
    padding: 7px 12px !important;
    text-align: center !important;
    white-space: nowrap !important;
    border-bottom: 1px solid #2B2F3E !important;
    min-width: 85px !important;
}
div[data-testid="stTable"] th:nth-child(1),
div[data-testid="stTable"] td:nth-child(1) {
    text-align: left !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    min-width: 115px !important;
    max-width: 150px !important;
}
</style>
"""

# 37 Official NSE Broad Benchmarks, Sectoral & Thematic Indices
NSE_INDEX_REGISTRY = {
    # --- Broad Market & Benchmarks (7) ---
    "NIFTY 50": {
        "tv": "NIFTY",
        "csvs": ["ind_nifty50list.csv"],
        "page": "broad-based-indices/nifty-50",
    },
    "NIFTY 100": {
        "tv": "CNX100",
        "csvs": ["ind_nifty100list.csv"],
        "page": "broad-based-indices/nifty-100",
    },
    "NIFTY 500": {
        "tv": "CNX500",
        "csvs": ["ind_nifty500list.csv"],
        "page": "broad-based-indices/nifty-500",
    },
    "NIFTY MIDSMALLCAP 400": {
        "tv": "NIFTYMIDSML400",
        "csvs": ["ind_niftymidsmallcap400list.csv"],
        "page": "broad-based-indices/nifty-midsmallcap-400",
    },
    "NIFTY SMALLCAP 250": {
        "tv": "NIFTYSMLCAP250",
        "csvs": ["ind_niftysmallcap250list.csv"],
        "page": "broad-based-indices/nifty-smallcap-250",
    },
    "NIFTY MICROCAP 250": {
        "tv": "NIFTY_MICROCAP250",
        "csvs": ["ind_niftymicrocap250_list.csv"],
        "page": "broad-based-indices/nifty-microcap-250",
    },
    "NIFTY TOTAL MARKET": {
        "tv": "NIFTY_TOTAL_MKT",
        "csvs": ["ind_niftytotalmarket_list.csv"],
        "page": "broad-based-indices/nifty-total-market",
    },
    # --- Banking, Financial & Capital Markets (5) ---
    "NIFTY BANK": {
        "tv": "BANKNIFTY",
        "csvs": ["ind_niftybanklist.csv"],
        "page": "sectoral-indices/nifty-bank",
    },
    "NIFTY PRIVATE BANK": {
        "tv": "NIFTYPVTBANK",
        "csvs": ["ind_nifty_privatebanklist.csv", "ind_niftyprivatebanklist.csv"],
        "page": "sectoral-indices/nifty-private-bank",
    },
    "NIFTY PSU BANK": {
        "tv": "CNXPSUBANK",
        "csvs": ["ind_niftypsubanklist.csv"],
        "page": "sectoral-indices/nifty-psu-bank",
    },
    "NIFTY FINANCIAL SERVICES": {
        "tv": "CNXFINANCE",
        "csvs": ["ind_niftyfinancelist.csv"],
        "page": "sectoral-indices/nifty-financial-services",
    },
    "NIFTY CAPITAL MARKETS": {
        "tv": "NIFTY_CAPITAL_MKT",
        "csvs": ["ind_niftyCapitalMarkets_list.csv", "ind_niftycapitalmarkets_list.csv"],
        "page": "thematic-indices/nifty-capital-markets",
    },
    # --- Healthcare & Pharma (2) ---
    "NIFTY PHARMA": {
        "tv": "CNXPHARMA",
        "csvs": ["ind_niftypharmalist.csv"],
        "page": "sectoral-indices/nifty-pharma",
    },
    "NIFTY HEALTHCARE": {
        "tv": "NIFTY_HEALTHCARE",
        "csvs": ["ind_niftyhealthcarelist.csv"],
        "page": "sectoral-indices/nifty-healthcare-index",
    },
    # --- Auto, EV & Mobility (3) ---
    "NIFTY AUTO": {
        "tv": "CNXAUTO",
        "csvs": ["ind_niftyautolist.csv"],
        "page": "sectoral-indices/nifty-auto",
    },
    "NIFTY EV & NEW AGE AUTOMOTIVE": {
        "tv": "NIFTY_EV",
        "csvs": ["ind_niftyEv_NewAgeAutomotive_list.csv", "ind_niftyev_newageautomotive_list.csv"],
        "page": "thematic-indices/nifty-ev-new-age-automotive",
    },
    "NIFTY MOBILITY": {
        "tv": "NIFTY_MOBILITY",
        "csvs": ["ind_niftymobility_list.csv", "ind_niftyMobility_list.csv"],
        "page": "thematic-indices/nifty-mobility",
    },
    # --- IT & Digital (2) ---
    "NIFTY IT": {
        "tv": "CNXIT",
        "csvs": ["ind_niftyitlist.csv"],
        "page": "sectoral-indices/nifty-it",
    },
    "NIFTY INDIA DIGITAL": {
        "tv": "NIFTY_IND_DIGITAL",
        "csvs": ["ind_niftyindiadigital_list.csv", "ind_niftyIndiaDigital_list.csv"],
        "page": "thematic-indices/nifty-india-digital",
    },
    # --- Consumer, FMCG, Durables & Tourism (4) ---
    "NIFTY FMCG": {
        "tv": "CNXFMCG",
        "csvs": ["ind_niftyfmcglist.csv"],
        "page": "sectoral-indices/nifty-fmcg",
    },
    "NIFTY INDIA CONSUMPTION": {
        "tv": "CNXCONSUMPTION",
        "csvs": ["ind_niftyconsumptionlist.csv"],
        "page": "thematic-indices/nifty-india-consumption",
    },
    "NIFTY CONSUMER DURABLES": {
        "tv": "NIFTY_CONSR_DURBL",
        "csvs": ["ind_niftyconsumerdurableslist.csv"],
        "page": "sectoral-indices/nifty-consumer-durables",
    },
    "NIFTY INDIA TOURISM": {
        "tv": "NIFTY_IND_TOURISM",
        "csvs": ["ind_niftyindiatourism_list.csv", "ind_niftyIndiaTourism_list.csv"],
        "page": "thematic-indices/nifty-india-tourism",
    },
    # --- Industrials, Defence, Infra, Realty & Services (6) ---
    "NIFTY INDIA DEFENCE": {
        "tv": "NIFTY_IND_DEFENCE",
        "csvs": ["ind_niftyindiadefence_list.csv", "ind_niftyIndiaDefence_list.csv"],
        "page": "thematic-indices/nifty-india-defence",
    },
    "NIFTY INDIA MANUFACTURING": {
        "tv": "NIFTY_INDIA_MFG",
        "csvs": ["ind_niftyindiamanufacturing_list.csv", "ind_niftyIndiaManufacturing_list.csv"],
        "page": "thematic-indices/nifty-india-manufacturing",
    },
    "NIFTY INFRASTRUCTURE": {
        "tv": "CNXINFRA",
        "csvs": ["ind_niftyinfralist.csv"],
        "page": "thematic-indices/nifty-infrastructure",
    },
    "NIFTY REALTY": {
        "tv": "CNXREALTY",
        "csvs": ["ind_niftyrealtylist.csv"],
        "page": "sectoral-indices/nifty-realty",
    },
    "NIFTY SERVICES SECTOR": {
        "tv": "CNXSERVICE",
        "csvs": ["ind_niftyservicelist.csv"],
        "page": "thematic-indices/nifty-services-sector",
    },
    "NIFTY MEDIA": {
        "tv": "CNXMEDIA",
        "csvs": ["ind_niftymedialist.csv"],
        "page": "sectoral-indices/nifty-media",
    },
    # --- Metals, Chemicals, Oil & Gas, Energy & Commodities (5) ---
    "NIFTY METAL": {
        "tv": "CNXMETAL",
        "csvs": ["ind_niftymetallist.csv"],
        "page": "sectoral-indices/nifty-metal",
    },
    "NIFTY CHEMICALS": {
        "tv": "NIFTY_CHEMICALS",
        "csvs": ["ind_niftyChemicals_list.csv", "ind_niftychemicals_list.csv"],
        "page": "sectoral-indices/nifty-chemicals",
    },
    "NIFTY OIL & GAS": {
        "tv": "NIFTY_OIL_AND_GAS",
        "csvs": ["ind_niftyoilgaslist.csv"],
        "page": "sectoral-indices/nifty-oil-and-gas",
    },
    "NIFTY ENERGY": {
        "tv": "CNXENERGY",
        "csvs": ["ind_niftyenergylist.csv"],
        "page": "thematic-indices/nifty-energy",
    },
    "NIFTY COMMODITIES": {
        "tv": "CNXCOMMODITIES",
        "csvs": ["ind_niftycommoditieslist.csv"],
        "page": "thematic-indices/nifty-commodities",
    },
    # --- Thematic Ownership Groups (3) ---
    "NIFTY CPSE": {
        "tv": "CPSE",
        "csvs": ["ind_niftycpselist.csv", "ind_niftycpse_list.csv"],
        "page": "thematic-indices/nifty-cpse",
    },
    "NIFTY PSE": {
        "tv": "CNXPSE",
        "csvs": ["ind_niftypselist.csv"],
        "page": "thematic-indices/nifty-pse",
    },
    "NIFTY MNC": {
        "tv": "CNXMNC",
        "csvs": ["ind_niftymnclist.csv"],
        "page": "thematic-indices/nifty-mnc",
    },
}

EXHAUSTIVE_INDICES = list(NSE_INDEX_REGISTRY.keys())


def parse_chart_selection_multi(event):
    if event and isinstance(event, dict):
        sel = event.get("selection", {})
        points = sel.get("points", [])
        if points:
            return [p.get("label") for p in points if p.get("label")]
    return []


def parse_table_selection_multi(event, df_source, col_name):
    if event and isinstance(event, dict):
        sel = event.get("selection", {})
        rows = sel.get("rows", [])
        if rows:
            selected_vals = []
            for idx in rows:
                if idx < len(df_source):
                    selected_vals.append(df_source.iloc[idx][col_name])
            return selected_vals
    return []


def parse_pasted_tickers(raw_text):
    if not raw_text:
        return []
    # Splits on commas, spaces, tabs, newlines, and semicolons
    tokens = re.split(r"[\s,;]+", raw_text)
    cleaned = []
    for t in tokens:
        t = t.strip().upper()
        # Preserves letters, numbers, colons, underscores, hyphens, and ampersands
        t = re.sub(r"[^A-Z0-9:_\-&]", "", t)
        if not t:
            continue
        if ":" not in t:
            t = f"NSE:{t}"
        if t not in cleaned:
            cleaned.append(t)
    return cleaned
