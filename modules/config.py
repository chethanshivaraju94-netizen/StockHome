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

EXHAUSTIVE_INDICES = [
    "NIFTY 50",
    "NIFTY NEXT 50",
    "NIFTY 100",
    "NIFTY 200",
    "NIFTY 500",
    "NIFTY MIDCAP 50",
    "NIFTY MIDCAP 100",
    "NIFTY MIDCAP 150",
    "NIFTY SMALLCAP 50",
    "NIFTY SMALLCAP 100",
    "NIFTY SMALLCAP 250",
    "NIFTY MICROCAP 250",
    "NIFTY TOTAL MARKET",
    "NIFTY LARGEMIDCAP 250",
    "NIFTY BANK",
    "NIFTY AUTO",
    "NIFTY FINANCIAL SERVICES",
    "NIFTY FMCG",
    "NIFTY IT",
    "NIFTY MEDIA",
    "NIFTY METAL",
    "NIFTY PHARMA",
    "NIFTY PSU BANK",
    "NIFTY PRIVATE BANK",
    "NIFTY REALTY",
    "NIFTY HEALTHCARE",
    "NIFTY CONSUMER DURABLES",
    "NIFTY OIL & GAS",
    "NIFTY COMMODITIES",
    "NIFTY INDIA CONSUMPTION",
    "NIFTY CPSE",
    "NIFTY INFRASTRUCTURE",
    "NIFTY MNC",
    "NIFTY PSE",
    "NIFTY SERVICES SECTOR",
    "NIFTY ENERGY",
    "NIFTY HOUSING",
    "NIFTY INDIA DEFENCE",
    "NIFTY INDIA DIGITAL",
    "NIFTY INDIA MANUFACTURING",
    "NIFTY MOBILITY",
    "BSE SENSEX",
    "BSE 100",
    "BSE 200",
    "BSE 500",
]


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
