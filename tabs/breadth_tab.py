import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import html as _html
import json
import os
import random
import re
import socket
import ssl
import string
import struct
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
from modules.config import EXHAUSTIVE_INDICES
from modules.data import (
    BENCHMARK_TICKER_MAP,
    fetch_screener_data,
    fetch_stock_chart_data,
    resolve_index_filter_symbols,
    resolve_official_nse_symbol,
    normalize_ticker_key,
)
from modules.state import save_breadth_history
from tabs.search_tab import _render_lightweight_chart


_fragment = getattr(st, "fragment", lambda fn: fn)

_YAHOO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

_REGIME_PLAYBOOK = {
    "🚀 Early Turnaround (Stage 1→2 Thrust)": {
        "color": "#0891B2",
        "bg": "rgba(8, 145, 178, 0.12)",
        "exposure": "25% → 75% (Pilot → Scale on Traction)",
        "focus": "First-base breakouts (VCP / Flat Base / Asc Triangle) in RS 90+ leaders & Episodic Pivots.",
        "avoid": "Waiting for deep 50 SMA pullbacks — true thrust leaders rarely look back.",
    },
    "🟢 Confirmed Uptrend (Calm Stage 2)": {
        "color": "#059669",
        "bg": "rgba(5, 150, 105, 0.12)",
        "exposure": "75% – 100% (Full Offense)",
        "focus": "Both Base Breakouts (Flat Base / Bull Flags) and shallow 10/21 EMA pullbacks.",
        "avoid": "Selling winners too early — trail core shares along 21 EMA / 50 SMA.",
    },
    "🟡 Choppy / Rotational Grind": {
        "color": "#D97706",
        "bg": "rgba(217, 119, 6, 0.13)",
        "exposure": "25% – 50% (Selective Defense)",
        "focus": "21 EMA / 50 SMA pullbacks, shakeouts, and inside-day anticipation inside tight bases.",
        "avoid": "Chasing extended overhead breakouts — sell into strength at 2R–3R.",
    },
    "🟠 High-Volatility Transition": {
        "color": "#EA580C",
        "bg": "rgba(234, 88, 12, 0.13)",
        "exposure": "0% – 20% (Capital Preservation)",
        "focus": "Isolated Episodic Pivots on blowout earnings with tight stops, or Cash.",
        "avoid": "Standard breakouts and dip-buying before breadth stabilizes.",
    },
    "🔴 Confirmed Downtrend (Bear)": {
        "color": "#DC2626",
        "bg": "rgba(220, 38, 38, 0.11)",
        "exposure": "0% (100% Cash)",
        "focus": "Build an RS Divergence Watchlist of stocks holding above 50 SMA / refusing lower lows.",
        "avoid": "All long momentum swings — bases become distribution tops.",
    },
}

_BREADTH_BENCHMARK_OPTIONS = [
    "Nifty MidSmallcap 400",
    "Nifty 500",
    "Nifty 50",
]

# Classic Excel / Google Sheets 3-Color Scale RGB endpoints
_XL_RED = (248, 105, 107)    # #F8696B
_XL_WHITE = (255, 255, 255)  # #FFFFFF
_XL_GREEN = (99, 190, 123)   # #63BE7B

# In-RAM TTL cache for non-empty TradingView / Benchmark OHLCV results (15 min; never caches failures)
_BENCH_MEM_CACHE = {}
_BENCH_CACHE_TTL = 900.0


def _norm_label(s):
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def _resolve_registered_index_name(target_name):
    """Matches a friendly index label to its exact registered key in EXHAUSTIVE_INDICES."""
    t_norm = _norm_label(target_name)
    for idx_name in (EXHAUSTIVE_INDICES or []):
        if _norm_label(idx_name) == t_norm:
            return idx_name
    for idx_name in (EXHAUSTIVE_INDICES or []):
        n = _norm_label(idx_name)
        if t_norm == "niftymidsmallcap400" and ("midsm" in n and "400" in n):
            return idx_name
        if t_norm == "nifty500" and n == "nifty500":
            return idx_name
    return target_name


def _lerp_rgb(c1, c2, t):
    t = max(0.0, min(1.0, float(t)))
    r = int(round(c1[0] + (c2[0] - c1[0]) * t))
    g = int(round(c1[1] + (c2[1] - c1[1]) * t))
    b = int(round(c1[2] + (c2[2] - c1[2]) * t))
    return f"rgb({r}, {g}, {b})"


def _excel_scale_css(val, mode, lo, mid, hi):
    """
    Pure-Python Excel 3-Color Scale cell CSS generator:
    - 'diverging':   lo -> Red (#F8696B), mid -> White (#FFFFFF), hi -> Green (#63BE7B)
    - 'white_green': lo -> White (#FFFFFF), hi -> Green (#63BE7B)
    - 'white_red':   lo -> White (#FFFFFF), hi -> Red (#F8696B)
    """
    if pd.isna(val):
        return ""
    try:
        v = float(val)
    except Exception:
        return ""

    if mode == "white_green":
        span = max(hi - lo, 1e-9)
        bg = _lerp_rgb(_XL_WHITE, _XL_GREEN, (v - lo) / span)
    elif mode == "white_red":
        span = max(hi - lo, 1e-9)
        bg = _lerp_rgb(_XL_WHITE, _XL_RED, (v - lo) / span)
    else:
        if v <= mid:
            span = max(mid - lo, 1e-9)
            bg = _lerp_rgb(_XL_RED, _XL_WHITE, (v - lo) / span)
        else:
            span = max(hi - mid, 1e-9)
            bg = _lerp_rgb(_XL_WHITE, _XL_GREEN, (v - mid) / span)

    return f"background-color: {bg}; color: #111827;"


# ============================================================
# ZERO-DEPENDENCY TRADINGVIEW DIRECT WEBSOCKET OHLCV CLIENT
# ============================================================
def _ws_recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _ws_send_frame(sock, payload_bytes, opcode=0x1):
    n = len(payload_bytes)
    first_byte = 0x80 | (opcode & 0x0F)
    if n < 126:
        header = bytes([first_byte, 0x80 | n])
    elif n < 65536:
        header = struct.pack("!BBH", first_byte, 0x80 | 126, n)
    else:
        header = struct.pack("!BBQ", first_byte, 0x80 | 127, n)
    mask = os.urandom(4)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload_bytes))
    sock.sendall(header + mask + masked)


def _ws_recv_frame(sock):
    hdr = _ws_recv_exact(sock, 2)
    if not hdr:
        return None
    fin = (hdr[0] & 0x80) != 0
    opcode = hdr[0] & 0x0F
    masked = (hdr[1] & 0x80) != 0
    length = hdr[1] & 0x7F
    if length == 126:
        ext = _ws_recv_exact(sock, 2)
        if not ext:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = _ws_recv_exact(sock, 8)
        if not ext:
            return None
        length = struct.unpack("!Q", ext)[0]
    mask = _ws_recv_exact(sock, 4) if masked else None
    payload = _ws_recv_exact(sock, length) if length > 0 else b""
    if payload is None:
        return None
    if masked and mask:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload


def _tv_pack(msg_str):
    return f"~m~{len(msg_str)}~m~{msg_str}"


def _tv_send_json(sock, method, params):
    body = json.dumps({"m": method, "p": params}, separators=(",", ":"))
    _ws_send_frame(sock, _tv_pack(body).encode("utf-8"), opcode=0x1)


def _tv_unpack_packets(raw_text):
    packets = []
    i = 0
    n = len(raw_text)
    while i < n:
        if raw_text.startswith("~m~", i):
            j = raw_text.find("~m~", i + 3)
            if j == -1:
                break
            try:
                plen = int(raw_text[i + 3 : j])
            except ValueError:
                break
            start = j + 3
            end = start + plen
            packets.append(raw_text[start:end])
            i = end
        else:
            nxt = raw_text.find("~m~", i)
            if nxt == -1:
                break
            i = nxt
    return packets


def _fetch_tradingview_ohlcv(tv_symbol="NSE:NIFTYMIDSML400", yf_interval="1d", n_bars=600, timeout=10.0):
    """
    Fetches historical OHLCV bars directly from TradingView's public chart WebSocket
    (zero extra dependencies; handles TLS framing, continuations, pings, and heartbeats).
    """
    tv_tf = "1W" if yf_interval == "1wk" else "1D"
    ssl_ctx = ssl.create_default_context()

    for host in ("data.tradingview.com", "prodata.tradingview.com"):
        sock = None
        try:
            raw_sock = socket.create_connection((host, 443), timeout=timeout)
            sock = ssl_ctx.wrap_socket(raw_sock, server_hostname=host)
            sock.settimeout(timeout)

            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                "GET /socket.io/websocket HTTP/1.1\r\n"
                f"Host: {host}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "Origin: https://www.tradingview.com\r\n"
                "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36\r\n"
                "\r\n"
            )
            sock.sendall(req.encode("ascii"))

            resp_buf = bytearray()
            while not resp_buf.endswith(b"\r\n\r\n"):
                ch = sock.recv(1)
                if not ch or len(resp_buf) > 8192:
                    break
                resp_buf.extend(ch)
            if b" 101 " not in resp_buf.split(b"\r\n", 1)[0]:
                continue

            cs = "cs_" + "".join(random.choices(string.ascii_lowercase + string.digits, k=12))
            sym_spec = json.dumps(
                {"symbol": tv_symbol, "adjustment": "splits", "session": "regular"},
                separators=(",", ":"),
            )

            _tv_send_json(sock, "set_auth_token", ["unauthorized_user_token"])
            _tv_send_json(sock, "chart_create_session", [cs, ""])
            _tv_send_json(sock, "switch_timezone", [cs, "Asia/Kolkata"])
            _tv_send_json(sock, "resolve_symbol", [cs, "sds_sym_1", "=" + sym_spec])
            _tv_send_json(sock, "create_series", [cs, "sds_1", "s1", "sds_sym_1", tv_tf, int(n_bars), ""])

            bars_rows = []
            msg_fragments = bytearray()
            deadline = time.monotonic() + timeout
            completed = False

            while time.monotonic() < deadline and not completed:
                sock.settimeout(max(0.5, deadline - time.monotonic()))
                frame = _ws_recv_frame(sock)
                if frame is None:
                    break
                fin, opcode, payload = frame

                if opcode == 0x8:
                    break
                if opcode == 0x9:
                    _ws_send_frame(sock, payload, opcode=0xA)
                    continue
                if opcode == 0xA:
                    continue

                if opcode in (0x1, 0x0):
                    msg_fragments.extend(payload)
                    if not fin:
                        continue
                    text_msg = msg_fragments.decode("utf-8", errors="ignore")
                    msg_fragments.clear()
                else:
                    continue

                for pkt in _tv_unpack_packets(text_msg):
                    if pkt.startswith("~h~"):
                        _ws_send_frame(sock, _tv_pack(pkt).encode("utf-8"), opcode=0x1)
                        continue
                    if not pkt.startswith("{"):
                        continue
                    try:
                        obj = json.loads(pkt)
                    except Exception:
                        continue

                    m_name = obj.get("m")
                    if m_name in ("timescale_update", "du"):
                        params = obj.get("p") or []
                        if len(params) >= 2 and isinstance(params[1], dict):
                            sds = params[1].get("sds_1")
                            if isinstance(sds, dict) and isinstance(sds.get("s"), list):
                                for item in sds["s"]:
                                    v = item.get("v") if isinstance(item, dict) else None
                                    if isinstance(v, list) and len(v) >= 5:
                                        bars_rows.append(v)
                    elif m_name in ("series_completed", "symbol_error"):
                        completed = True
                        break

            if bars_rows:
                parsed = []
                for v in bars_rows:
                    ts_v = v[0]
                    o_v, h_v, l_v, c_v = v[1], v[2], v[3], v[4]
                    vol_v = v[5] if len(v) >= 6 and v[5] is not None else 0.0
                    if ts_v is None or c_v is None:
                        continue
                    parsed.append((float(ts_v), float(o_v), float(h_v), float(l_v), float(c_v), float(vol_v)))

                if parsed:
                    df = pd.DataFrame(parsed, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
                    dt_idx = (
                        pd.to_datetime(df["ts"], unit="s", utc=True)
                        .dt.tz_convert("Asia/Kolkata")
                        .dt.tz_localize(None)
                        .dt.normalize()
                    )
                    df = df.drop(columns=["ts"])
                    df.index = dt_idx
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                    df = df.dropna(subset=["Close"])
                    df = df[df["Close"] > 0]
                    if not df.empty:
                        df["High"] = np.maximum(df["High"], np.maximum(df["Open"], df["Close"]))
                        df["Low"] = np.minimum(df["Low"], np.minimum(df["Open"], df["Close"]))
                        df["Volume"] = df["Volume"].fillna(0.0)
                        return df
        except Exception:
            continue
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    return pd.DataFrame()


def _fetch_yahoo_chart_raw(ticker, range_str="2y", interval="1d", timeout=8):
    """Lightweight Yahoo Finance v8 OHLCV fetcher for indices & NSE equities."""
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{ticker}"
        try:
            r = requests.get(
                url,
                params={"range": range_str, "interval": interval, "includeAdjustedClose": "true"},
                headers=_YAHOO_HEADERS,
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            data = r.json()
            res_list = (data.get("chart") or {}).get("result") or []
            if not res_list:
                continue
            res = res_list[0]
            ts = res.get("timestamp") or []
            q_list = ((res.get("indicators") or {}).get("quote") or [])
            if not ts or not q_list:
                continue
            q = q_list[0]
            df = pd.DataFrame({
                "Open": q.get("open"),
                "High": q.get("high"),
                "Low": q.get("low"),
                "Close": q.get("close"),
                "Volume": q.get("volume"),
            }, index=pd.to_datetime(ts, unit="s"))
            df.index = df.index.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df.dropna(subset=["Close"])
            df = df[df["Close"] > 0]
            if not df.empty:
                for col in ("Open", "High", "Low"):
                    df[col] = df[col].where(df[col].notna() & (df[col] > 0), df["Close"])
                df["High"] = np.maximum(df["High"], np.maximum(df["Open"], df["Close"]))
                df["Low"] = np.minimum(df["Low"], np.minimum(df["Open"], df["Close"]))
                df["Volume"] = df["Volume"].fillna(0.0)
                return df
        except Exception:
            continue
    return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_benchmark_ohlcv_cached(ticker, range_str="2y", interval="1d"):
    """Cached benchmark index OHLCV loader (15-min TTL)."""
    return _fetch_yahoo_chart_raw(ticker, range_str=range_str, interval=interval, timeout=10)


def _fetch_nifty500_fresh_ohlcv(n_bars=120):
    """Fetches fresh Nifty 500 daily OHLCV from TradingView Direct first (zero 1-day Yahoo lag), falling back to Yahoo ^CRSLDX."""
    cache_key = ("nifty500_fresh", int(n_bars))
    cached = _BENCH_MEM_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0] < _BENCH_CACHE_TTL):
        return cached[1]

    df_tv = _fetch_tradingview_ohlcv("NSE:CNX500", yf_interval="1d", n_bars=n_bars, timeout=8.0)
    if not df_tv.empty:
        _BENCH_MEM_CACHE[cache_key] = (time.monotonic(), df_tv)
        return df_tv

    df_yh = _fetch_benchmark_ohlcv_cached("^CRSLDX", range_str="6mo", interval="1d")
    if not df_yh.empty:
        _BENCH_MEM_CACHE[cache_key] = (time.monotonic(), df_yh)
        return df_yh

    return pd.DataFrame()


def _fetch_midsmall400_ohlcv(yf_interval="1d"):
    """
    Loads full multi-year OHLCV for Nifty MidSmallcap 400 (never caches empty results):
    1. Primary: Direct TradingView WebSocket (`NSE:NIFTYMIDSML400`) — exact official OHLC candles.
    2. Fallback 1: Cap-weighted 68% MID150BEES + 32% HDFCSML250 Yahoo composite.
    3. Fallback 2: StockHome native `NIFTYMIDSML400_AUTO` benchmark loader.
    Returns (df_ohlcv, source_note).
    """
    cache_key = ("midsmall400", yf_interval)
    cached = _BENCH_MEM_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0] < _BENCH_CACHE_TTL):
        return cached[1], cached[2]

    n_bars = 260 if yf_interval == "1wk" else 620

    # Tier 1: Direct TradingView WebSocket (exact NSE:NIFTYMIDSML400 candlesticks)
    for tv_sym in ("NSE:NIFTYMIDSML400", "NSE:CNXMIDSMALL400"):
        df_tv = _fetch_tradingview_ohlcv(tv_symbol=tv_sym, yf_interval=yf_interval, n_bars=n_bars, timeout=10.0)
        if not df_tv.empty and len(df_tv) >= 30:
            note = f"TradingView Direct ({tv_sym} · {len(df_tv)} bars)"
            _BENCH_MEM_CACHE[cache_key] = (time.monotonic(), df_tv, note)
            return df_tv, note

    # Tier 2: Yahoo Finance 68% Midcap 150 + 32% Smallcap 250 ETF composite
    range_str = "5y" if yf_interval == "1wk" else "2y"
    df_mid = _fetch_yahoo_chart_raw("MID150BEES.NS", range_str=range_str, interval=yf_interval, timeout=10)
    df_sml = pd.DataFrame()
    sml_used = ""
    for sml_cand in ("HDFCSML250.NS", "SMALLCAP.NS", "GROWWSC250.NS"):
        df_try = _fetch_yahoo_chart_raw(sml_cand, range_str=range_str, interval=yf_interval, timeout=10)
        if not df_try.empty and len(df_try) >= 40:
            df_sml = df_try
            sml_used = sml_cand.replace(".NS", "")
            break

    if not df_mid.empty and not df_sml.empty:
        common = df_mid.index.intersection(df_sml.index)
        if len(common) >= 40:
            m_b = df_mid.loc[common]
            s_b = df_sml.loc[common]
            m0 = float(m_b["Close"].iloc[0])
            s0 = float(s_b["Close"].iloc[0])
            if m0 > 0 and s0 > 0:
                o_b = 68.0 * (m_b["Open"] / m0) + 32.0 * (s_b["Open"] / s0)
                h_b = 68.0 * (m_b["High"] / m0) + 32.0 * (s_b["High"] / s0)
                l_b = 68.0 * (m_b["Low"] / m0) + 32.0 * (s_b["Low"] / s0)
                c_b = 68.0 * (m_b["Close"] / m0) + 32.0 * (s_b["Close"] / s0)
                df_blend = pd.DataFrame({
                    "Open": o_b,
                    "High": np.maximum(h_b, np.maximum(o_b, c_b)),
                    "Low": np.minimum(l_b, np.minimum(o_b, c_b)),
                    "Close": c_b,
                    "Volume": m_b["Volume"].fillna(0.0) + s_b["Volume"].fillna(0.0),
                }, index=common).sort_index()
                note = f"ETF Composite (68% MID150BEES + 32% {sml_used} · Rebased 100)"
                _BENCH_MEM_CACHE[cache_key] = (time.monotonic(), df_blend, note)
                return df_blend, note

    # Tier 3: StockHome native fallback
    try:
        bm_val = "NIFTYMIDSML400_AUTO"
        for k, v in BENCHMARK_TICKER_MAP.items():
            if "midsm" in _norm_label(k):
                bm_val = v
                break
        _, df_b, _ = fetch_stock_chart_data(
            "RELIANCE",
            period="5Y" if yf_interval == "1wk" else "2Y",
            interval=yf_interval,
            benchmark_ticker=bm_val,
            include_earnings=False,
        )
        if df_b is not None and not df_b.empty and "Close" in df_b.columns:
            out = df_b.dropna(subset=["Close"]).copy()
            for col in ("Open", "High", "Low"):
                out[col] = out[col].fillna(out["Close"]) if col in out.columns else out["Close"]
            out["Volume"] = out["Volume"].fillna(0.0) if "Volume" in out.columns else 0.0
            note = "StockHome Benchmark Fallback (NIFTYMIDSML400_AUTO)"
            _BENCH_MEM_CACHE[cache_key] = (time.monotonic(), out.sort_index(), note)
            return out.sort_index(), note
    except Exception:
        pass

    return pd.DataFrame(), ""


def _classify_market_regime(pct_50s, pct_20e, pct_200s, ratio_5d=None, ratio_10d=None, bench_above_50=None):
    """Maps broad-universe breadth + 5D/10D thrust ratios into the 5 Tradebook Market Regimes."""
    p50 = float(pct_50s) if pd.notna(pct_50s) else 50.0
    p20 = float(pct_20e) if pd.notna(pct_20e) else 50.0
    r5 = float(ratio_5d) if (ratio_5d is not None and pd.notna(ratio_5d)) else None

    if p50 < 25.0 and p20 < 25.0:
        return "🔴 Confirmed Downtrend (Bear)"
    if p50 >= 58.0 and p20 >= 50.0 and (bench_above_50 is not False):
        return "🟢 Confirmed Uptrend (Calm Stage 2)"
    if p20 >= 55.0 and p50 < 58.0 and (r5 is None or r5 >= 1.4):
        return "🚀 Early Turnaround (Stage 1→2 Thrust)"
    if p20 < 30.0 and p50 >= 25.0:
        return "🟠 High-Volatility Transition"
    return "🟡 Choppy / Rotational Grind"


def _compute_live_universe_breadth(df_univ, nifty500_close=None):
    """Computes institutional breadth telemetry directly from the active NSE DataFrame."""
    if df_univ is None or df_univ.empty:
        return None

    df = df_univ.copy()
    close = pd.to_numeric(df["close"] if "close" in df.columns else df.get("Close"), errors="coerce")
    chg = pd.to_numeric(df["change"] if "change" in df.columns else df.get("Change %"), errors="coerce")
    vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else pd.Series(0.0, index=df.index)
    high = pd.to_numeric(df["high"], errors="coerce") if "high" in df.columns else close
    low = pd.to_numeric(df["low"], errors="coerce") if "low" in df.columns else close

    valid = close.notna() & (close > 0)
    n_tot = int(valid.sum())
    if n_tot == 0:
        return None

    close = close[valid]
    chg = chg[valid]
    vol = vol[valid]
    high = high[valid]
    low = low[valid]
    df_v = df.loc[valid]

    adv = int((chg > 0).sum())
    dec = int((chg < 0).sum())
    unch = max(0, n_tot - adv - dec)
    ad_ratio = round(adv / max(dec, 1), 2)

    up_4 = int((chg >= 4.0).sum())
    dn_4 = int((chg <= -4.0).sum())
    net_4 = up_4 - dn_4

    rupee_vol = (close * vol).fillna(0.0)
    tot_rvol = float(rupee_vol.sum())
    up_rvol = float(rupee_vol[chg > 0].sum())
    vol_breadth_pct = round((up_rvol / tot_rvol) * 100.0, 2) if tot_rvol > 0 else 50.0

    def _pct_above_ma(col_name, bool_fallback=None):
        if col_name in df_v.columns:
            ma_s = pd.to_numeric(df_v[col_name], errors="coerce")
            ok = ma_s.notna() & (ma_s > 0)
            if ok.any():
                return round(float((close[ok] > ma_s[ok]).mean() * 100.0), 2)
        if bool_fallback and bool_fallback in df_v.columns:
            b = df_v[bool_fallback].dropna()
            if not b.empty:
                return round(float(b.astype(bool).mean() * 100.0), 2)
        return np.nan

    pct_10e = _pct_above_ma("EMA10")
    pct_20e = _pct_above_ma("EMA20", "Above_20SMA")
    pct_21e = _pct_above_ma("EMA21", "Above_21EMA")
    pct_50s = _pct_above_ma("SMA50", "Above_50SMA")
    pct_200s = _pct_above_ma("SMA200", "Above_200SMA")

    near_52wh_pct = np.nan
    new_52wh = 0
    new_52wl = 0
    if "price_52_week_high" in df_v.columns:
        h52 = pd.to_numeric(df_v["price_52_week_high"], errors="coerce")
        ok_h = h52.notna() & (h52 > 0)
        if ok_h.any():
            pct_off_h = ((h52[ok_h] - close[ok_h]) / h52[ok_h]) * 100.0
            near_52wh_pct = round(float((pct_off_h <= 15.0).mean() * 100.0), 2)
            new_52wh = int((high[ok_h] >= h52[ok_h] * 0.998).sum())

    if "price_52_week_low" in df_v.columns:
        l52 = pd.to_numeric(df_v["price_52_week_low"], errors="coerce")
        ok_l = l52.notna() & (l52 > 0)
        if ok_l.any():
            new_52wl = int((low[ok_l] <= l52[ok_l] * 1.002).sum())

    p3m_col = "Perf.3M" if "Perf.3M" in df_v.columns else ("Perf % 3M" if "Perf % 3M" in df_v.columns else None)
    up_25_3m = 0
    dn_25_3m = 0
    if p3m_col:
        p3m = pd.to_numeric(df_v[p3m_col], errors="coerce")
        up_25_3m = int((p3m >= 25.0).sum())
        dn_25_3m = int((p3m <= -25.0).sum())

    p1m_col = "Perf.1M" if "Perf.1M" in df_v.columns else ("Perf % 1M" if "Perf % 1M" in df_v.columns else None)
    up_25_1m = 0
    dn_25_1m = 0
    if p1m_col:
        p1m = pd.to_numeric(df_v[p1m_col], errors="coerce")
        up_25_1m = int((p1m >= 25.0).sum())
        dn_25_1m = int((p1m <= -25.0).sum())

    return {
        "Universe": n_tot,
        "Advances": adv,
        "Declines": dec,
        "Unchanged": unch,
        "A/D Ratio": ad_ratio,
        "Up 4%": up_4,
        "Down 4%": dn_4,
        "Net 4%": net_4,
        "Vol Breadth %": vol_breadth_pct,
        "> 10E %": pct_10e,
        "> 20E %": pct_20e,
        "> 21E %": pct_21e,
        "> 50S %": pct_50s,
        "> 200S %": pct_200s,
        "Near 52WH %": near_52wh_pct,
        "New 52WH": new_52wh,
        "New 52WL": new_52wl,
        "Up 25% (3M)": up_25_3m,
        "Down 25% (3M)": dn_25_3m,
        "Up 25% (1M)": up_25_1m,
        "Down 25% (1M)": dn_25_1m,
        "Nifty 500 Close": round(float(nifty500_close), 2) if (nifty500_close is not None and pd.notna(nifty500_close)) else None,
    }


def _build_history_df(breadth_history_dict):
    """Converts persisted YYYY-MM-DD snapshot dict into a sorted DataFrame with 5D/10D Ratios & Nifty 500 Chg %."""
    if not isinstance(breadth_history_dict, dict) or not breadth_history_dict:
        return pd.DataFrame()

    rows = []
    for d_str, payload in breadth_history_dict.items():
        if not isinstance(payload, dict):
            continue
        r = dict(payload)
        r["Date"] = str(d_str).strip()
        rows.append(r)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["_dt"]).sort_values("_dt", ascending=True).reset_index(drop=True)

    # Always recompute 5D & 10D Ratios and Nifty 500 daily % change cleanly in chronological order
    up4 = pd.to_numeric(df.get("Up 4%", 0), errors="coerce").fillna(0.0)
    dn4 = pd.to_numeric(df.get("Down 4%", 0), errors="coerce").fillna(0.0)
    sum_up5 = up4.rolling(5, min_periods=1).sum()
    sum_dn5 = dn4.rolling(5, min_periods=1).sum().clip(lower=1.0)
    sum_up10 = up4.rolling(10, min_periods=1).sum()
    sum_dn10 = dn4.rolling(10, min_periods=1).sum().clip(lower=1.0)

    df["5D Ratio"] = (sum_up5 / sum_dn5).round(2)
    df["10D Ratio"] = (sum_up10 / sum_dn10).round(2)
    df["Net 4%"] = (up4 - dn4).astype(int)

    n500_s = pd.to_numeric(df.get("Nifty 500 Close"), errors="coerce")
    df["Nifty 500 Chg %"] = (n500_s.pct_change() * 100.0).round(2)

    # Assign Regime label per historical row
    regimes = []
    for p50, p20, p200, r5, r10 in zip(
        pd.to_numeric(df.get("> 50S %"), errors="coerce").tolist(),
        pd.to_numeric(df.get("> 20E %"), errors="coerce").tolist(),
        pd.to_numeric(df.get("> 200S %"), errors="coerce").tolist(),
        df["5D Ratio"].tolist(),
        df["10D Ratio"].tolist(),
    ):
        regimes.append(_classify_market_regime(p50, p20, p200, ratio_5d=r5, ratio_10d=r10))
    df["Regime"] = regimes
    return df


def _run_historical_breadth_backfill(symbols_list, lookback_days=60, existing_history=None, overwrite_existing=False):
    """
    Hybrid Historical Breadth Backfill:
    1. Fast concurrent Yahoo Finance v8 pass with official NSE symbol resolution (- / & variants)
       and recent-IPO inclusion (>= 2 bars).
    2. Gentle 2-worker TradingView WebSocket rescue pass for remaining missed symbols (up to 45)
       to maximize universe parity without triggering TradingView connection limits.
    Returns (updated_history_dict, added_days_count, fetched_stocks_count, tv_rescued_count).
    """
    clean_syms = list(dict.fromkeys([
        str(s).split(":")[-1].strip().upper()
        for s in symbols_list
        if s and str(s).strip()
    ]))
    if not clean_syms:
        return dict(existing_history or {}), 0, 0, 0

    progress_bar = st.progress(0.0, text=f"📡 Fetching 2Y daily OHLCV for {len(clean_syms)} NSE stocks...")
    close_map = {}
    high_map = {}
    low_map = {}
    vol_map = {}
    missed_syms = []

    def _fetch_one_yahoo(tv_sym):
        # Resolve TV underscore symbols (e.g. M_M, BAJAJ_AUTO) into Yahoo NSE tickers
        off_s = resolve_official_nse_symbol(tv_sym) or tv_sym
        cands = [off_s]
        if tv_sym not in cands:
            cands.append(tv_sym)
        if "_" in tv_sym:
            cands.append(tv_sym.replace("_", "-"))
            cands.append(tv_sym.replace("_", "&"))
        for c in dict.fromkeys(cands):
            df_s = _fetch_yahoo_chart_raw(f"{c}.NS", range_str="2y", interval="1d", timeout=7)
            if df_s is not None and len(df_s) >= 2:
                return tv_sym, df_s
        return tv_sym, pd.DataFrame()

    total = len(clean_syms)
    done = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_fetch_one_yahoo, s) for s in clean_syms]
        for fut in as_completed(futs):
            done += 1
            try:
                sym, df_s = fut.result()
                if df_s is not None and len(df_s) >= 2:
                    close_map[sym] = df_s["Close"]
                    high_map[sym] = df_s["High"]
                    low_map[sym] = df_s["Low"]
                    vol_map[sym] = df_s["Volume"]
                else:
                    missed_syms.append(sym)
            except Exception:
                pass
            if done % 20 == 0 or done == total:
                progress_bar.progress(
                    min(0.75, (done / total) * 0.75),
                    text=f"📡 Yahoo pass: {done}/{total} NSE stocks ({len(close_map)} matched)...",
                )

    # Gentle TradingView WebSocket rescue pass for missed symbols (capped at 45, 2 workers to respect TV limits)
    tv_rescued = 0
    rescue_batch = missed_syms[:45]
    if rescue_batch:
        progress_bar.progress(
            0.78,
            text=f"🛟 TradingView rescue pass for {len(rescue_batch)} unmatched NSE symbols...",
        )
        n_tv_bars = max(260, int(lookback_days) + 210)

        def _rescue_one_tv(tv_sym):
            df_tv = _fetch_tradingview_ohlcv(f"NSE:{tv_sym}", yf_interval="1d", n_bars=n_tv_bars, timeout=6.0)
            return tv_sym, df_tv

        r_done = 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs_r = [pool.submit(_rescue_one_tv, s) for s in rescue_batch]
            for fut in as_completed(futs_r):
                r_done += 1
                try:
                    sym, df_tv = fut.result()
                    if df_tv is not None and len(df_tv) >= 2:
                        close_map[sym] = df_tv["Close"]
                        high_map[sym] = df_tv["High"]
                        low_map[sym] = df_tv["Low"]
                        vol_map[sym] = df_tv["Volume"]
                        tv_rescued += 1
                except Exception:
                    pass
                if r_done % 5 == 0 or r_done == len(rescue_batch):
                    progress_bar.progress(
                        0.78 + (r_done / len(rescue_batch)) * 0.12,
                        text=f"🛟 TradingView rescue: {r_done}/{len(rescue_batch)} ({tv_rescued} recovered)...",
                    )

    if len(close_map) < 15:
        progress_bar.empty()
        return dict(existing_history or {}), 0, len(close_map), tv_rescued

    progress_bar.progress(0.92, text="📐 Computing vectorized daily breadth matrix & Nifty 500 series...")

    df_n500 = _fetch_yahoo_chart_raw("^CRSLDX", range_str="2y", interval="1d", timeout=10)
    n500_close = df_n500["Close"] if not df_n500.empty else pd.Series(dtype=float)

    close_df = pd.DataFrame(close_map).sort_index()
    high_df = pd.DataFrame(high_map).reindex(close_df.index)
    low_df = pd.DataFrame(low_map).reindex(close_df.index)
    vol_df = pd.DataFrame(vol_map).reindex(close_df.index).fillna(0.0)

    # Keep only real full NSE trading days (at least 50% of fetched universe has a close)
    min_valid_day = max(10, int(len(close_map) * 0.50))
    valid_day_mask = close_df.notna().sum(axis=1) >= min_valid_day
    close_df = close_df.loc[valid_day_mask]
    high_df = high_df.loc[valid_day_mask]
    low_df = low_df.loc[valid_day_mask]
    vol_df = vol_df.loc[valid_day_mask]

    if close_df.empty:
        progress_bar.empty()
        return dict(existing_history or {}), 0, len(close_map), tv_rescued

    # Vectorized indicators across entire matrix
    pct_1d = close_df.pct_change(1) * 100.0
    pct_21d = close_df.pct_change(21) * 100.0
    pct_63d = close_df.pct_change(63) * 100.0

    ema10 = close_df.ewm(span=10, adjust=False).mean()
    ema20 = close_df.ewm(span=20, adjust=False).mean()
    ema21 = close_df.ewm(span=21, adjust=False).mean()
    sma50 = close_df.rolling(50, min_periods=35).mean()
    sma200 = close_df.rolling(200, min_periods=140).mean()

    hi_252 = high_df.rolling(252, min_periods=120).max()
    lo_252 = low_df.rolling(252, min_periods=120).min()

    target_dates = close_df.index[-int(lookback_days):]
    out_hist = dict(existing_history or {})
    added_cnt = 0

    for dt in target_dates:
        d_str = dt.strftime("%Y-%m-%d")
        if (not overwrite_existing) and (d_str in out_hist):
            continue

        c_row = close_df.loc[dt]
        valid_m = c_row.notna() & (c_row > 0)
        n_tot = int(valid_m.sum())
        if n_tot < 10:
            continue

        p1 = pct_1d.loc[dt, valid_m]
        c_v = c_row[valid_m]
        h_v = high_df.loc[dt, valid_m]
        l_v = low_df.loc[dt, valid_m]
        v_v = vol_df.loc[dt, valid_m]

        adv = int((p1 > 0).sum())
        dec = int((p1 < 0).sum())
        unch = max(0, n_tot - adv - dec)
        up_4 = int((p1 >= 4.0).sum())
        dn_4 = int((p1 <= -4.0).sum())

        rvol = (c_v * v_v).fillna(0.0)
        tot_rvol = float(rvol.sum())
        up_rvol = float(rvol[p1 > 0].sum())
        vol_b = round((up_rvol / tot_rvol) * 100.0, 2) if tot_rvol > 0 else 50.0

        def _ma_pct(ma_df):
            m_row = ma_df.loc[dt, valid_m]
            ok = m_row.notna() & (m_row > 0)
            return round(float((c_v[ok] > m_row[ok]).mean() * 100.0), 2) if ok.any() else None

        h52_row = hi_252.loc[dt, valid_m]
        ok_h52 = h52_row.notna() & (h52_row > 0)
        near_52wh = (
            round(float((((h52_row[ok_h52] - c_v[ok_h52]) / h52_row[ok_h52]) <= 0.15).mean() * 100.0), 2)
            if ok_h52.any()
            else None
        )
        new_52wh = int((h_v[ok_h52] >= h52_row[ok_h52] * 0.998).sum()) if ok_h52.any() else 0

        l52_row = lo_252.loc[dt, valid_m]
        ok_l52 = l52_row.notna() & (l52_row > 0)
        new_52wl = int((l_v[ok_l52] <= l52_row[ok_l52] * 1.002).sum()) if ok_l52.any() else 0

        p63 = pct_63d.loc[dt, valid_m]
        p21 = pct_21d.loc[dt, valid_m]

        n500_val = None
        if not n500_close.empty:
            if dt in n500_close.index and pd.notna(n500_close.loc[dt]):
                n500_val = round(float(n500_close.loc[dt]), 2)
            else:
                prior = n500_close.loc[:dt]
                if not prior.empty and pd.notna(prior.iloc[-1]):
                    n500_val = round(float(prior.iloc[-1]), 2)

        out_hist[d_str] = {
            "Universe": n_tot,
            "Advances": adv,
            "Declines": dec,
            "Unchanged": unch,
            "A/D Ratio": round(adv / max(dec, 1), 2),
            "Up 4%": up_4,
            "Down 4%": dn_4,
            "Net 4%": up_4 - dn_4,
            "Vol Breadth %": vol_b,
            "> 10E %": _ma_pct(ema10),
            "> 20E %": _ma_pct(ema20),
            "> 21E %": _ma_pct(ema21),
            "> 50S %": _ma_pct(sma50),
            "> 200S %": _ma_pct(sma200),
            "Near 52WH %": near_52wh,
            "New 52WH": new_52wh,
            "New 52WL": new_52wl,
            "Up 25% (3M)": int((p63 >= 25.0).sum()),
            "Down 25% (3M)": int((p63 <= -25.0).sum()),
            "Up 25% (1M)": int((p21 >= 25.0).sum()),
            "Down 25% (1M)": int((p21 <= -25.0).sum()),
            "Nifty 500 Close": n500_val,
        }
        added_cnt += 1

    progress_bar.progress(1.0, text=f"✅ Backfill complete ({added_cnt} days across {len(close_map)} stocks)!")
    progress_bar.empty()
    return out_hist, added_cnt, len(close_map), tv_rescued


@_fragment
def _render_benchmark_chart_fragment():
    """Isolated @st.fragment for the interactive Benchmark Index Lightweight Chart (3 core NSE benchmarks)."""
    if st.session_state.get("br_bench_sel_v2") not in _BREADTH_BENCHMARK_OPTIONS:
        st.session_state["br_bench_sel_v2"] = _BREADTH_BENCHMARK_OPTIONS[0]

    bc1, bc2, bc3 = st.columns([2.2, 1.4, 0.9])
    with bc1:
        st.markdown("#### 📈 Broad Index Trend & Moving Averages")
    with bc2:
        sel_bench_lbl = st.selectbox(
            "Benchmark Index",
            options=_BREADTH_BENCHMARK_OPTIONS,
            key="br_bench_sel_v2",
            label_visibility="collapsed",
        )
    with bc3:
        bench_tf = st.radio(
            "Interval",
            options=["1 Day", "1 Week"],
            horizontal=True,
            key="br_bench_tf",
            label_visibility="collapsed",
        )

    yf_interval = "1wk" if bench_tf == "1 Week" else "1d"
    range_str = "5y" if yf_interval == "1wk" else "2y"
    n_tv_bars = 260 if yf_interval == "1wk" else 620
    source_note = ""

    if sel_bench_lbl == "Nifty MidSmallcap 400":
        with st.spinner("📡 Loading Nifty MidSmallcap 400 from TradingView..."):
            df_idx, source_note = _fetch_midsmall400_ohlcv(yf_interval=yf_interval)
    elif sel_bench_lbl == "Nifty 500":
        df_idx = _fetch_benchmark_ohlcv_cached("^CRSLDX", range_str=range_str, interval=yf_interval)
        source_note = "Nifty 500 (^CRSLDX)"
        if df_idx.empty:
            df_idx = _fetch_tradingview_ohlcv("NSE:CNX500", yf_interval=yf_interval, n_bars=n_tv_bars)
            source_note = "TradingView Direct (NSE:CNX500)"
    else:
        df_idx = _fetch_benchmark_ohlcv_cached("^NSEI", range_str=range_str, interval=yf_interval)
        source_note = "Nifty 50 (^NSEI)"
        if df_idx.empty:
            df_idx = _fetch_tradingview_ohlcv("NSE:NIFTY", yf_interval=yf_interval, n_bars=n_tv_bars)
            source_note = "TradingView Direct (NSE:NIFTY)"

    if df_idx.empty:
        st.warning(f"Unable to fetch chart data for **{sel_bench_lbl}** right now.")
        return

    c_s = df_idx["Close"].astype(float)
    last_c = float(c_s.iloc[-1])
    prev_c = float(c_s.iloc[-2]) if len(c_s) >= 2 else last_c
    chg_1 = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
    ema21 = float(c_s.ewm(span=21, adjust=False).mean().iloc[-1]) if len(c_s) >= 21 else np.nan
    sma50 = float(c_s.rolling(50).mean().iloc[-1]) if len(c_s) >= 50 else np.nan
    sma200 = float(c_s.rolling(200).mean().iloc[-1]) if len(c_s) >= 200 else np.nan

    bm1, bm2, bm3, bm4 = st.columns(4)
    bm1.metric(sel_bench_lbl, f"{last_c:,.2f}", f"{chg_1:+.2f}%")
    if pd.notna(ema21):
        d21 = ((last_c - ema21) / ema21) * 100.0
        bm2.metric("vs 21 EMA", f"{d21:+.2f}%", "🟢 Above" if last_c > ema21 else "🔴 Below")
    else:
        bm2.metric("vs 21 EMA", "N/A")

    if pd.notna(sma50):
        d50 = ((last_c - sma50) / sma50) * 100.0
        bm3.metric("vs 50 SMA", f"{d50:+.2f}%", "🟢 Above" if last_c > sma50 else "🔴 Below")
    else:
        bm3.metric("vs 50 SMA", "N/A")

    if pd.notna(sma200):
        d200 = ((last_c - sma200) / sma200) * 100.0
        bm4.metric("vs 200 SMA", f"{d200:+.2f}%", "🟢 Above" if last_c > sma200 else "🔴 Below")
    else:
        bm4.metric("vs 200 SMA", "N/A")

    cfg_idx = dict(st.session_state.chart_settings)
    cfg_idx["interval"] = bench_tf
    cfg_idx["rs_benchmark"] = "None"
    has_real_ohlc = bool((df_idx["High"] > df_idx["Low"]).any())
    if not has_real_ohlc:
        cfg_idx["chart_type"] = "Line"

    uid = f"br_idx_{_norm_label(sel_bench_lbl)}_{yf_interval}"
    _render_lightweight_chart(
        symbol=sel_bench_lbl,
        df_full=df_idx,
        df_bench=pd.DataFrame(),
        earnings_dates=[],
        cfg=cfg_idx,
        rs_rating=None,
        interval_override=bench_tf,
        height=440,
        chart_uid=uid,
    )
    if source_note:
        st.caption(f"📡 **Benchmark Feed:** {source_note}")


@_fragment
def _render_historical_breadth_fragment(df_hist):
    """Isolated @st.fragment for Historical Breadth Trend Charts + Excel-Styled Market Monitor Table."""
    if df_hist is None or df_hist.empty:
        st.info(
            "📭 No historical breadth snapshots saved yet. Click **⚡ Backfill Historical Breadth** above "
            "(takes ~15–25s once) to populate the last 60–90 trading days from your NSE universe into Firestore."
        )
        return

    hc1, hc2 = st.columns([2.6, 1.4])
    with hc1:
        st.markdown(f"#### 📉 Historical Market Breadth Trends & Thrust Monitor ({len(df_hist)} Sessions)")
    with hc2:
        win_choice = st.radio(
            "Window",
            options=["30D", "60D", "90D", "6M", "All"],
            index=1,
            horizontal=True,
            key="br_hist_window",
            label_visibility="collapsed",
        )

    win_map = {"30D": 30, "60D": 60, "90D": 90, "6M": 126, "All": len(df_hist)}
    n_keep = win_map.get(win_choice, 60)
    df_w = df_hist.tail(n_keep).copy()

    # Chart 1: Moving Average Participation Breadth (% > 10E, 20E, 50S, 200S)
    fig_ma = go.Figure()
    fig_ma.add_hrect(y0=75, y1=100, fillcolor="rgba(239, 68, 68, 0.08)", line_width=0)
    fig_ma.add_hrect(y0=0, y1=25, fillcolor="rgba(16, 185, 129, 0.08)", line_width=0)

    ma_traces = [
        ("> 10E %", "#94A3B8", 1.3, "dot"),
        ("> 20E %", "#F59E0B", 2.0, "solid"),
        ("> 50S %", "#38BDF8", 2.5, "solid"),
        ("> 200S %", "#A855F7", 2.0, "dash"),
    ]
    for col, col_hex, lw, ldash in ma_traces:
        if col in df_w.columns:
            fig_ma.add_trace(
                go.Scatter(
                    x=df_w["Date"],
                    y=pd.to_numeric(df_w[col], errors="coerce"),
                    mode="lines",
                    name=col,
                    line=dict(color=col_hex, width=lw, dash=ldash),
                    hovertemplate=f"<b>%{{x}}</b><br>{col}: %{{y:.1f}}%<extra></extra>",
                )
            )

    fig_ma.add_hline(y=50, line_dash="dot", line_color="#475569", opacity=0.7)
    fig_ma.add_hline(y=75, line_dash="dash", line_color="#EF4444", opacity=0.5, annotation_text="Overbought (75%)", annotation_position="top left")
    fig_ma.add_hline(y=25, line_dash="dash", line_color="#10B981", opacity=0.5, annotation_text="Oversold (25%)", annotation_position="bottom left")
    fig_ma.update_layout(
        title="<b>% of Liquid NSE Stocks Above Key Moving Averages</b>",
        template="plotly_dark",
        height=320,
        margin=dict(l=20, r=20, t=42, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        xaxis=dict(showgrid=True, gridcolor="#1E293B", type="category", nticks=10),
        yaxis=dict(showgrid=True, gridcolor="#1E293B", range=[0, 100], ticksuffix="%"),
    )
    st.plotly_chart(fig_ma, use_container_width=True)

    # Chart 2: Momentum Bursts (Up 4% vs Down 4%) + 5D / 10D Breadth Ratios
    fig_thrust = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.54, 0.46],
        subplot_titles=("Daily Momentum Bursts: Up ≥ 4% vs Down ≤ -4%", "5-Day & 10-Day Breadth Thrust Ratios"),
    )

    up4_vals = pd.to_numeric(df_w.get("Up 4%", 0), errors="coerce").fillna(0)
    dn4_vals = pd.to_numeric(df_w.get("Down 4%", 0), errors="coerce").fillna(0)

    fig_thrust.add_trace(
        go.Bar(x=df_w["Date"], y=up4_vals, name="Up ≥ 4%", marker_color="#10B981", opacity=0.88),
        row=1, col=1,
    )
    fig_thrust.add_trace(
        go.Bar(x=df_w["Date"], y=-dn4_vals, name="Down ≤ -4%", marker_color="#EF4444", opacity=0.88),
        row=1, col=1,
    )

    r5_vals = pd.to_numeric(df_w.get("5D Ratio", 0), errors="coerce").clip(upper=6.0)
    r10_vals = pd.to_numeric(df_w.get("10D Ratio", 0), errors="coerce").clip(upper=6.0)
    fig_thrust.add_trace(
        go.Scatter(x=df_w["Date"], y=r5_vals, mode="lines+markers", name="5D Ratio", line=dict(color="#38BDF8", width=2.2), marker=dict(size=4)),
        row=2, col=1,
    )
    fig_thrust.add_trace(
        go.Scatter(x=df_w["Date"], y=r10_vals, mode="lines", name="10D Ratio", line=dict(color="#F59E0B", width=1.8, dash="dash")),
        row=2, col=1,
    )
    fig_thrust.add_hline(y=2.0, line_dash="dash", line_color="#10B981", opacity=0.6, row=2, col=1)
    fig_thrust.add_hline(y=1.0, line_dash="dot", line_color="#64748B", opacity=0.6, row=2, col=1)
    fig_thrust.add_hline(y=0.5, line_dash="dash", line_color="#EF4444", opacity=0.6, row=2, col=1)

    fig_thrust.update_layout(
        template="plotly_dark",
        barmode="overlay",
        height=400,
        margin=dict(l=20, r=20, t=38, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    fig_thrust.update_xaxes(showgrid=True, gridcolor="#1E293B", type="category", nticks=10)
    fig_thrust.update_yaxes(showgrid=True, gridcolor="#1E293B")
    st.plotly_chart(fig_thrust, use_container_width=True)

    # Historical Market Monitor Table (Excel 3-Color Heatmap + 2-Decimal Precision)
    st.markdown("#### 📋 Daily Market Monitor Log (Firestore)")
    df_tbl = df_w.iloc[::-1].reset_index(drop=True)
    disp_cols = [
        "Date", "Regime", "Universe",
        "Up 4%", "Down 4%", "Net 4%", "5D Ratio", "10D Ratio",
        "Advances", "Declines", "A/D Ratio",
        "New 52WH", "New 52WL", "Vol Breadth %",
        "> 200S %", "> 50S %", "> 20E %", "> 10E %",
        "Near 52WH %", "Up 25% (3M)", "Down 25% (3M)",
        "Nifty 500 Close", "Nifty 500 Chg %",
    ]
    disp_cols = [c for c in disp_cols if c in df_tbl.columns]

    int_cols = {
        "Universe", "Up 4%", "Down 4%", "Net 4%",
        "Advances", "Declines", "New 52WH", "New 52WL",
        "Up 25% (3M)", "Down 25% (3M)",
    }
    float_cols = {
        "5D Ratio", "10D Ratio", "A/D Ratio", "Vol Breadth %",
        "> 200S %", "> 50S %", "> 20E %", "> 10E %",
        "Near 52WH %", "Nifty 500 Close", "Nifty 500 Chg %",
    }

    df_show = df_tbl[disp_cols].copy()
    for c in disp_cols:
        if c in int_cols or c in float_cols:
            df_show[c] = pd.to_numeric(df_show[c], errors="coerce")

    def _q_hi(col_name, fallback):
        s = df_show[col_name].dropna()
        if s.empty:
            return fallback
        return max(float(s.quantile(0.95)), float(fallback))

    def _q_lo_hi(col_name, def_lo, def_hi):
        s = df_show[col_name].dropna()
        if len(s) < 2:
            return def_lo, def_hi
        lo_v, hi_v = float(s.quantile(0.05)), float(s.quantile(0.95))
        return (lo_v, hi_v) if hi_v > lo_v else (def_lo, def_hi)

    n500_lo, n500_hi = _q_lo_hi("Nifty 500 Close", 20000.0, 26000.0) if "Nifty 500 Close" in df_show.columns else (20000.0, 26000.0)
    adv_lo, adv_hi = _q_lo_hi("Advances", 200.0, 750.0) if "Advances" in df_show.columns else (200.0, 750.0)
    dec_lo, dec_hi = _q_lo_hi("Declines", 200.0, 750.0) if "Declines" in df_show.columns else (200.0, 750.0)

    scale_specs = {
        "Up 4%": ("white_green", 10.0, 10.0, _q_hi("Up 4%", 75.0)),
        "Down 4%": ("white_red", 10.0, 10.0, _q_hi("Down 4%", 75.0)),
        "Net 4%": ("diverging", -60.0, 0.0, 60.0),
        "5D Ratio": ("diverging", 0.40, 1.00, 2.50),
        "10D Ratio": ("diverging", 0.50, 1.00, 2.50),
        "Advances": ("white_green", adv_lo, adv_lo, adv_hi),
        "Declines": ("white_red", dec_lo, dec_lo, dec_hi),
        "A/D Ratio": ("diverging", 0.35, 1.00, 2.00),
        "New 52WH": ("white_green", 5.0, 5.0, _q_hi("New 52WH", 50.0)),
        "New 52WL": ("white_red", 5.0, 5.0, _q_hi("New 52WL", 60.0)),
        "Vol Breadth %": ("diverging", 25.0, 50.0, 75.0),
        "> 200S %": ("diverging", 20.0, 50.0, 75.0),
        "> 50S %": ("diverging", 20.0, 50.0, 75.0),
        "> 20E %": ("diverging", 20.0, 50.0, 75.0),
        "> 10E %": ("diverging", 20.0, 50.0, 75.0),
        "Near 52WH %": ("diverging", 15.0, 35.0, 65.0),
        "Up 25% (3M)": ("white_green", 20.0, 20.0, _q_hi("Up 25% (3M)", 180.0)),
        "Down 25% (3M)": ("white_red", 20.0, 20.0, _q_hi("Down 25% (3M)", 180.0)),
        "Nifty 500 Close": ("white_green", n500_lo, n500_lo, n500_hi),
        "Nifty 500 Chg %": ("diverging", -1.50, 0.00, 1.50),
    }

    fmt_map = {}
    for c in disp_cols:
        if c == "Net 4%":
            fmt_map[c] = "{:+.0f}"
        elif c in int_cols:
            fmt_map[c] = "{:.0f}"
        elif c == "Nifty 500 Chg %":
            fmt_map[c] = "{:+.2f}"
        elif c in float_cols:
            fmt_map[c] = "{:.2f}"

    styled = df_show.style.format(fmt_map, na_rep="-")
    for col_n, (mode, lo, mid, hi) in scale_specs.items():
        if col_n in disp_cols:
            styled = styled.map(
                lambda x, m=mode, a=lo, b=mid, c_hi=hi: _excel_scale_css(x, m, a, b, c_hi),
                subset=[col_n],
            )

    col_cfg = {c: st.column_config.Column(c, alignment="left") for c in disp_cols}
    if "Regime" in col_cfg:
        col_cfg["Regime"] = st.column_config.Column("Regime", alignment="left", width=230)

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=440,
        column_config=col_cfg,
    )

    dl1, dl2 = st.columns([1.4, 3.6])
    with dl1:
        csv_bytes = df_show.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Market Monitor (.CSV)",
            data=csv_bytes,
            file_name=f"stockhome_breadth_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        with st.expander("🧹 Manage Stored History", expanded=False):
            m1, m2 = st.columns([2.2, 1.0])
            with m1:
                del_date = st.selectbox("Delete specific date row:", options=df_tbl["Date"].tolist(), key="br_del_date_sel")
            with m2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("🗑️ Delete Date", use_container_width=True, key="br_del_date_btn"):
                    if del_date in st.session_state.breadth_history:
                        del st.session_state.breadth_history[del_date]
                        save_breadth_history(st.session_state.breadth_history)
                        st.toast(f"Removed {del_date} from breadth history.", icon="🗑️")
                        st.rerun()


def render_breadth_tab():
    st.subheader("🌐 Broad Universe Breadth & Market Regime Monitor")
    st.caption(
        "Live NSE participation, Stockbee momentum bursts, moving-average breadth, and Firestore-persisted "
        "Market Monitor history — directly mapped to your 5 Tradebook Market Regimes."
    )

    # 1. Universe Scope Controls
    u1, u2, u3 = st.columns([2.2, 1.0, 1.0])
    with u1:
        univ_mode = st.radio(
            "Breadth Universe:",
            options=[
                "🏛️ Liquid Institutional NSE",
                "📊 Nifty 500",
                "🚀 Nifty MidSmallcap 400",
                "🌐 All Active NSE (≥ ₹0.5 Cr)",
            ],
            horizontal=True,
            key="br_univ_mode",
            help="Scopes all live breadth KPIs and the Active Regime verdict to this basket of NSE stocks.",
        )
    with u2:
        br_min_mcap = st.number_input(
            "Min MCap (₹ Cr):",
            min_value=0,
            max_value=50000,
            value=1000,
            step=100,
            disabled=(not univ_mode.startswith("🏛️")),
            key="br_min_mcap",
        )
    with u3:
        br_min_turn = st.number_input(
            "Min 30D Turn (₹ Cr):",
            min_value=0.0,
            max_value=200.0,
            value=5.0,
            step=0.5,
            disabled=(not univ_mode.startswith("🏛️")),
            key="br_min_turn",
        )

    # 2. Load full NSE snapshot with all required MAs in one cached TradingView call (~15ms on hit)
    ma_req = ["EMA10", "EMA20", "EMA21", "SMA50", "SMA200"]
    with st.spinner("⚡ Computing live NSE Broad Universe Breadth..."):
        df_raw = fetch_screener_data(["NSE"], 0, 30, ma_req, 4000)

    if df_raw is None or df_raw.empty:
        st.warning("Unable to load NSE universe from TradingView right now. Please refresh in a moment.")
        return

    df_base = df_raw.copy()
    if "_norm_name" not in df_base.columns:
        df_base["_norm_name"] = df_base["name"].apply(normalize_ticker_key)

    if "Market Cap (₹ Cr)" not in df_base.columns and "market_cap_basic" in df_base.columns:
        df_base["Market Cap (₹ Cr)"] = pd.to_numeric(df_base["market_cap_basic"], errors="coerce") / 10_000_000.0
    mcap_ser = pd.to_numeric(df_base.get("Market Cap (₹ Cr)", 0.0), errors="coerce").fillna(0.0)
    df_base["_mcap_num"] = mcap_ser

    close_s = pd.to_numeric(df_base["close"], errors="coerce")
    vol30_s = pd.to_numeric(df_base["average_volume_30d_calc"], errors="coerce") if "average_volume_30d_calc" in df_base.columns else pd.Series(np.nan, index=df_base.index)
    vol_today = pd.to_numeric(df_base["volume"], errors="coerce").fillna(0.0) if "volume" in df_base.columns else pd.Series(0.0, index=df_base.index)
    df_base["_turn30_cr"] = ((close_s * vol30_s.fillna(vol_today)) / 10_000_000.0).fillna(0.0)

    # Canonical Liquid Institutional NSE subset (used for consistent auto-saved Firestore history)
    df_canonical = df_base[(df_base["_mcap_num"] >= 1000.0) & (df_base["_turn30_cr"] >= 5.0)]

    # Filter active display universe based on selected Breadth Universe radio
    df_u = df_base
    univ_note = ""
    if univ_mode.startswith("🏛️"):
        if br_min_mcap > 0:
            df_u = df_u[df_u["_mcap_num"] >= float(br_min_mcap)]
        if br_min_turn > 0:
            df_u = df_u[df_u["_turn30_cr"] >= float(br_min_turn)]
    elif univ_mode.startswith("📊"):
        idx_key = _resolve_registered_index_name("Nifty 500")
        allowed, _, _ = resolve_index_filter_symbols([idx_key], "Match ANY (OR)")
        if allowed:
            df_u = df_u[df_u["_norm_name"].isin(allowed)]
        else:
            df_u = df_u.sort_values(by="_mcap_num", ascending=False).head(500)
            univ_note = "⚠️ Live Nifty 500 constituent list unavailable — showing Top 500 NSE by Market Cap."
    elif univ_mode.startswith("🚀"):
        idx_key = _resolve_registered_index_name("Nifty MidSmallcap 400")
        allowed, _, _ = resolve_index_filter_symbols([idx_key], "Match ANY (OR)")
        if allowed:
            df_u = df_u[df_u["_norm_name"].isin(allowed)]
        else:
            df_u = df_u.sort_values(by="_mcap_num", ascending=False).iloc[100:500]
            univ_note = "⚠️ Live Nifty MidSmallcap 400 constituent list unavailable — showing MCap Ranks 101–500."
    else:
        df_u = df_u[df_u["_turn30_cr"] >= 0.50]

    if univ_note:
        st.caption(univ_note)

    # Fetch latest Nifty 500 level, 50 SMA position & exact last NSE trading date directly from TradingView first
    df_n500 = _fetch_nifty500_fresh_ohlcv(n_bars=120)
    n500_last = float(df_n500["Close"].iloc[-1]) if not df_n500.empty else None
    n500_above_50 = None
    if len(df_n500) >= 50:
        n500_above_50 = bool(df_n500["Close"].iloc[-1] > df_n500["Close"].rolling(50).mean().iloc[-1])

    live_snap = _compute_live_universe_breadth(df_u, nifty500_close=n500_last)
    if not live_snap:
        st.warning("No stocks qualified under the selected breadth universe.")
        return

    # 3. Auto-save EOD snapshot using actual NSE trading date (immune to midnight rollover)
    ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    today_ist = ist_now.strftime("%Y-%m-%d")
    latest_nse_date = df_n500.index[-1].strftime("%Y-%m-%d") if not df_n500.empty else today_ist

    session_closed = (
        (today_ist > latest_nse_date)
        or (today_ist == latest_nse_date and (ist_now.hour > 15 or (ist_now.hour == 15 and ist_now.minute >= 35)))
    )

    hist_dict = st.session_state.get("breadth_history")
    if not isinstance(hist_dict, dict):
        hist_dict = {}
        st.session_state.breadth_history = hist_dict

    if session_closed and latest_nse_date not in hist_dict:
        canonical_snap = _compute_live_universe_breadth(df_canonical, nifty500_close=n500_last)
        if canonical_snap:
            hist_dict[latest_nse_date] = dict(canonical_snap)
            save_breadth_history(hist_dict)
            st.toast(f"💾 Auto-saved EOD Breadth snapshot for {latest_nse_date}!", icon="🌐")

    df_hist = _build_history_df(hist_dict)

    # Compute live 5D & 10D Ratios blending stored history with live session
    live_r5 = None
    live_r10 = None
    if not df_hist.empty:
        prior = df_hist[df_hist["Date"] != latest_nse_date]
        up_list = pd.to_numeric(prior["Up 4%"], errors="coerce").fillna(0).tolist() + [live_snap["Up 4%"]]
        dn_list = pd.to_numeric(prior["Down 4%"], errors="coerce").fillna(0).tolist() + [live_snap["Down 4%"]]
        live_r5 = round(sum(up_list[-5:]) / max(sum(dn_list[-5:]), 1), 2)
        live_r10 = round(sum(up_list[-10:]) / max(sum(dn_list[-10:]), 1), 2)
    else:
        live_r5 = round(live_snap["Up 4%"] / max(live_snap["Down 4%"], 1), 2)
        live_r10 = live_r5

    # 4. Automated Market Regime Verdict & Playbook Card (Theme-Adaptive for Light & Dark Mode)
    active_regime = _classify_market_regime(
        live_snap["> 50S %"],
        live_snap["> 20E %"],
        live_snap["> 200S %"],
        ratio_5d=live_r5,
        ratio_10d=live_r10,
        bench_above_50=n500_above_50,
    )
    pb = _REGIME_PLAYBOOK[active_regime]

    alerts = []
    if live_r5 is not None and live_r5 >= 2.0:
        alerts.append(f"⚡ <b>Breadth Thrust Active</b> (5D Ratio {live_r5:.2f} ≥ 2.0)")
    if live_snap["Up 4%"] >= max(25, int(live_snap["Universe"] * 0.04)):
        alerts.append(f"🚀 <b>Momentum Burst Day</b> ({live_snap['Up 4%']} stocks up ≥ 4%)")
    if pd.notna(live_snap["> 20E %"]) and live_snap["> 20E %"] >= 78.0:
        alerts.append(f"⚠️ <b>Short-Term Extended / Overbought</b> ({live_snap['> 20E %']:.1f}% > 20E — avoid chasing extended pivots)")
    if pd.notna(live_snap["> 20E %"]) and live_snap["> 20E %"] <= 18.0:
        alerts.append(f"🧲 <b>Extreme Oversold Washout</b> ({live_snap['> 20E %']:.1f}% > 20E — stalk Stage 1→2 thrust reversals)")

    alert_html = (
        f"<div style='margin-top:8px; padding-top:7px; border-top:1px solid {pb['color']}44; "
        f"font-size:12.5px; color:inherit; font-weight:500;'>"
        + " &nbsp;|&nbsp; ".join(alerts)
        + "</div>"
        if alerts
        else ""
    )

    st.markdown(
        f"""
        <div style="background:{pb['bg']}; border:1px solid {pb['color']}88; border-left:5px solid {pb['color']};
                    border-radius:8px; padding:13px 16px; margin:8px 0 6px 0;
                    color:inherit; line-height:1.6;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <span style="font-size:16px; font-weight:800; color:inherit;">
                    Active Regime: {_html.escape(active_regime)}
                </span>
                <span style="font-size:12.5px; font-weight:700; background:{pb['color']};
                             border-radius:5px; padding:4px 10px; color:#FFFFFF;">
                    Target Exposure: {_html.escape(pb['exposure'])}
                </span>
            </div>
            <div style="margin-top:7px; font-size:13.5px; color:inherit;">
                <b>🎯 Focus Setups:</b> {_html.escape(pb['focus'])}<br>
                <b>🚫 Avoid:</b> {_html.escape(pb['avoid'])}
            </div>
            {alert_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ Active Regime Classification Criteria & Rationale (Reference)", expanded=False):
        n500_lbl = "Above 50 SMA" if n500_above_50 is True else ("Below 50 SMA" if n500_above_50 is False else "N/A")
        st.markdown(
            f"""
            **Live Inputs ({univ_mode.split(' ', 1)[-1]}):** `> 20 EMA`: **{live_snap['> 20E %']:.1f}%** ·
            `> 50 SMA`: **{live_snap['> 50S %']:.1f}%** · `5D Ratio`: **{live_r5:.2f}** · `Nifty 500`: **{n500_lbl}**

            Rules are evaluated top-to-bottom in strict priority order:

            | Priority | Market Regime | Exact Trigger Criteria | Rationale |
            | :---: | :--- | :--- | :--- |
            | **1** | 🔴 **Confirmed Downtrend (Bear)** | `> 50 SMA % < 25%` **AND** `> 20 EMA % < 25%` | Broad liquidation across both short- and intermediate-term trends; long swings have negative expectancy. |
            | **2** | 🟢 **Confirmed Uptrend (Calm Stage 2)** | `> 50 SMA % ≥ 58%` **AND** `> 20 EMA % ≥ 50%` **AND** `Nifty 500 > 50 SMA` | `58%` buffer avoids choppy `50–55%` whipsaws; index + short-term breadth confirm broad institutional participation. |
            | **3** | 🚀 **Early Turnaround (Stage 1→2 Thrust)** | `> 20 EMA % ≥ 55%` **AND** `> 50 SMA % < 58%` **AND** `5D Ratio ≥ 1.4` | Catches bottom inflections before the lagging 50 SMA recovers; `5D Ratio ≥ 1.4` filters out weak dead-cat bounces. |
            | **4** | 🟠 **High-Volatility Transition** | `> 20 EMA % < 30%` **AND** `> 50 SMA % ≥ 25%` | Early-warning brake when short-term momentum cracks during topping/distribution before bear floor breaks. |
            | **5** | 🟡 **Choppy / Rotational Grind** | All other states (`> 20E` ~`30–55%`, `> 50S` ~`25–58%`) | Balanced/rotational tape where overhead breakouts squat; favor 21E/50S pullbacks and selling into strength. |
            """
        )

    # 5. Live Broad-Universe Breadth KPI Grid
    r1a, r1b, r1c, r1d, r1e, r1f = st.columns(6)
    r1a.metric("Active Universe", f"{live_snap['Universe']:,}", univ_mode.split(" ", 1)[-1])
    r1b.metric("Advances / Declines", f"{live_snap['Advances']} / {live_snap['Declines']}", f"A/D {live_snap['A/D Ratio']:.2f}")
    r1c.metric("Up ≥ 4% / Down ≤ -4%", f"{live_snap['Up 4%']} / {live_snap['Down 4%']}", f"Net {live_snap['Net 4%']:+d}")
    r1d.metric("5D / 10D Ratio", f"{live_r5:.2f} / {live_r10:.2f}", "🟢 Thrust" if live_r5 >= 2.0 else ("🔴 Weak" if live_r5 <= 0.5 else "⚪ Neutral"))
    r1e.metric("Volume Breadth", f"{live_snap['Vol Breadth %']:.1f}%", "🟢 Buying" if live_snap["Vol Breadth %"] >= 55 else ("🔴 Selling" if live_snap["Vol Breadth %"] <= 45 else "⚪ Balanced"))
    r1f.metric("3M Thrust (±25%)", f"{live_snap['Up 25% (3M)']} / {live_snap['Down 25% (3M)']}", f"1M: {live_snap['Up 25% (1M)']} / {live_snap['Down 25% (1M)']}")

    r2a, r2b, r2c, r2d, r2e, r2f = st.columns(6)
    r2a.metric("> 10 EMA", f"{live_snap['> 10E %']:.1f}%" if pd.notna(live_snap["> 10E %"]) else "N/A")
    r2b.metric("> 20 EMA", f"{live_snap['> 20E %']:.1f}%" if pd.notna(live_snap["> 20E %"]) else "N/A", f"21E: {live_snap['> 21E %']:.1f}%" if pd.notna(live_snap["> 21E %"]) else "")
    r2c.metric("> 50 SMA", f"{live_snap['> 50S %']:.1f}%" if pd.notna(live_snap["> 50S %"]) else "N/A")
    r2d.metric("> 200 SMA", f"{live_snap['> 200S %']:.1f}%" if pd.notna(live_snap["> 200S %"]) else "N/A")
    r2e.metric("Near 52WH (<15%)", f"{live_snap['Near 52WH %']:.1f}%" if pd.notna(live_snap["Near 52WH %"]) else "N/A")
    r2f.metric("New 52W High / Low", f"{live_snap['New 52WH']} / {live_snap['New 52WL']}", f"Net {live_snap['New 52WH'] - live_snap['New 52WL']:+d}")

    # 6. Auto-Save Status, Manual Override & 1-Click Historical Backfill Bar
    st.write("")
    s1, s2 = st.columns([1.45, 2.55])
    with s1:
        already_saved = latest_nse_date in hist_dict
        btn_lbl = f"💾 Update Session ({latest_nse_date})" if already_saved else f"💾 Save Session ({latest_nse_date})"
        if st.button(btn_lbl, type="secondary" if already_saved else "primary", use_container_width=True, key="br_save_today_btn"):
            save_snap = _compute_live_universe_breadth(df_canonical, nifty500_close=n500_last) or live_snap
            st.session_state.breadth_history[latest_nse_date] = dict(save_snap)
            save_breadth_history(st.session_state.breadth_history)
            st.toast(f"Saved {latest_nse_date} Liquid Institutional NSE breadth to Firestore!", icon="✅")
            st.rerun()
        st.caption(
            f"{'✅ Auto-saved' if already_saved else '⏳ Auto-saves after 15:35 IST'} for **{latest_nse_date}** "
            f"(100% TradingView · Liquid NSE: {len(df_canonical):,} stocks)."
        )
    with s2:
        with st.expander("⚡ Backfill Historical Breadth from NSE Universe (Populates Charts & Table)", expanded=(len(hist_dict) < 5)):
            st.caption(
                f"Computes historical daily breadth for your selected universe (**{univ_mode.split(' ', 1)[-1]}**: {len(df_u):,} stocks) "
                "using fast Yahoo Finance OHLCV + automatic TradingView WebSocket rescue for any unmatched NSE tickers."
            )
            bf1, bf2, bf3, bf4 = st.columns([1.0, 1.3, 1.0, 1.2])
            with bf1:
                bf_days = st.selectbox("Lookback Days:", options=[30, 60, 90, 120], index=1, key="br_bf_days")
            with bf2:
                bf_scope = st.selectbox(
                    "Stock Sample:",
                    options=["Top 500 Most Liquid (Fast ~12s)", "Full Active Universe (100% Exact)"],
                    index=0,
                    key="br_bf_scope",
                )
            with bf3:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                bf_overwrite = st.checkbox("Overwrite existing", value=False, key="br_bf_overwrite")
            with bf4:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                run_bf = st.button("⚡ Run Backfill", type="primary", use_container_width=True, key="br_run_bf_btn")

            if run_bf:
                df_bf_src = df_u.sort_values(by="_turn30_cr", ascending=False)
                if bf_scope.startswith("Top 500"):
                    df_bf_src = df_bf_src.head(500)
                bf_syms = df_bf_src["name"].astype(str).str.upper().tolist()

                updated_hist, added_days, valid_stocks, tv_rescued = _run_historical_breadth_backfill(
                    bf_syms,
                    lookback_days=int(bf_days),
                    existing_history=st.session_state.breadth_history,
                    overwrite_existing=bool(bf_overwrite),
                )
                if added_days > 0:
                    st.session_state.breadth_history = updated_hist
                    save_breadth_history(updated_hist)
                    rescue_txt = f" ({tv_rescued} rescued via TradingView)" if tv_rescued > 0 else ""
                    st.success(f"✅ Saved **{added_days}** historical trading days across **{valid_stocks}** NSE stocks{rescue_txt} to Firestore!")
                    st.rerun()
                else:
                    st.info("All requested trading days are already stored (check **Overwrite existing** to recompute).")

    st.markdown("---")

    # 7. Benchmark Index Chart (Isolated @st.fragment)
    _render_benchmark_chart_fragment()

    st.markdown("---")

    # 8. Historical Breadth Trend Charts & Market Monitor Table (Isolated @st.fragment)
    _render_historical_breadth_fragment(df_hist)
