import time
import calendar
import re
import json
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime, date, timezone, timedelta
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st
from modules.data import (
    fetch_nifty500_close_on_date,
    get_live_prices_for_tickers,
)
from modules.state import save_tradebook
from modules.styling import get_left_aligned_column_config
from modules.chart_grid import render_chart_grid_body, prefetch_table_top_charts


_fragment = getattr(st, "fragment", lambda fn: fn)

_YAHOO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

SETUP_TYPE_OPTIONS = [
    "Untagged",
    "Base Breakout (VCP / Flat / Triangle)",
    "Bull Flag / HTF Breakout",
    "Base Anticipation (Inside Day / Coil)",
    "10/21 EMA Pullback / Shakeout",
    "50 SMA Pullback / Reclaim",
    "Episodic Pivot (Earnings / Catalyst)",
    "Gap Down Reversal / Undercut & Rally",
    "Other",
]

MARKET_REGIME_OPTIONS = [
    "Untagged",
    "🚀 Early Turnaround (Stage 1→2 Thrust)",
    "🟢 Confirmed Uptrend (Calm Stage 2)",
    "🟡 Choppy / Rotational Grind",
    "🟠 High-Volatility Transition",
    "🔴 Confirmed Downtrend (Bear)",
]


def _rerun_app():
    """Triggers a full-app rerun even when called from inside a @st.fragment."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def format_currency_cal(val):
    if val == 0:
        return "₹0"
    sign = "+" if val > 0 else "-"
    abs_val = abs(val)
    if abs_val >= 10000000:
        return f"{sign}₹{abs_val/10000000:.2f}Cr"
    elif abs_val >= 100000:
        return f"{sign}₹{abs_val/100000:.2f}L"
    elif abs_val >= 1000:
        if abs_val % 1000 >= 100:
            return f"{sign}₹{abs_val/1000:.1f}K"
        else:
            return f"{sign}₹{abs_val/1000:.0f}K"
    else:
        return f"{sign}₹{abs_val:.0f}"


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_nifty500_5y_series():
    """Fetches a 5-year daily Nifty 500 (^CRSLDX) Close series via Yahoo Finance v8 (15-min cache)."""
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/%5ECRSLDX"
        try:
            r = requests.get(
                url,
                params={"range": "5y", "interval": "1d", "includeAdjustedClose": "true"},
                headers=_YAHOO_HEADERS,
                timeout=10,
            )
            if r.status_code != 200:
                continue
            res_list = (r.json().get("chart") or {}).get("result") or []
            if not res_list:
                continue
            res = res_list[0]
            ts = res.get("timestamp") or []
            q_list = (res.get("indicators") or {}).get("quote") or []
            if not ts or not q_list:
                continue
            s = pd.Series(
                q_list[0].get("close"),
                index=pd.to_datetime(ts, unit="s").normalize(),
                dtype=float,
            ).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if not s.empty:
                return s
        except Exception:
            continue
    return pd.Series(dtype=float)


def _build_nifty500_series(breadth_history):
    """Combines cached 5Y Yahoo Nifty 500 closes with any stored Firestore breadth_history closes."""
    base_s = _fetch_nifty500_5y_series().copy()
    if isinstance(breadth_history, dict) and breadth_history:
        extra_pts = {}
        for d_str, payload in breadth_history.items():
            if not isinstance(payload, dict):
                continue
            val = pd.to_numeric(payload.get("Nifty 500 Close"), errors="coerce")
            if pd.notna(val) and float(val) > 10000:
                dt = pd.to_datetime(d_str, errors="coerce")
                if pd.notna(dt):
                    extra_pts[dt.normalize()] = float(val)
        if extra_pts:
            extra_s = pd.Series(extra_pts, dtype=float)
            if base_s.empty:
                base_s = extra_s.sort_index()
            else:
                # Overlay Firestore values where missing or newer while keeping full 5Y Yahoo history
                base_s = extra_s.combine_first(base_s).sort_index()
    return base_s


def get_nifty500_price_fallback(date_str, n500_series=None, local_cache=None):
    """Resolves exact Nifty 500 close on (or nearest prior trading day to) date_str."""
    key = str(date_str or "").strip()
    if local_cache is not None and key in local_cache:
        return local_cache[key]

    resolved = None
    dt = pd.to_datetime(key, errors="coerce")
    if pd.notna(dt) and n500_series is not None and not n500_series.empty:
        dt_norm = dt.normalize()
        if dt_norm in n500_series.index and pd.notna(n500_series.loc[dt_norm]):
            resolved = float(n500_series.loc[dt_norm])
        else:
            prior = n500_series.loc[:dt_norm]
            if not prior.empty and pd.notna(prior.iloc[-1]):
                resolved = float(prior.iloc[-1])
            else:
                nxt = n500_series.loc[dt_norm:]
                if not nxt.empty and pd.notna(nxt.iloc[0]):
                    resolved = float(nxt.iloc[0])

    if resolved is None or resolved <= 10000:
        try:
            val = fetch_nifty500_close_on_date(key, None)
            if val is not None and float(val) > 10000:
                resolved = float(val)
        except Exception:
            pass

    if resolved is None or resolved <= 10000:
        resolved = float(n500_series.iloc[-1]) if (n500_series is not None and not n500_series.empty) else 23681.15

    if local_cache is not None:
        local_cache[key] = resolved
    return resolved


def _classify_regime_unified(pct_50s, pct_20e, ratio_5d=None, bench_above_50=None):
    """Exact same 5-regime classifier used in tabs/breadth_tab.py."""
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


def _infer_regime_from_firestore_breadth(breadth_history, n500_series=None, target_date=None):
    """
    Derives suggested Market Regime and a compact telemetry hint directly from Firestore
    `breadth_history` (latest session if target_date is None, or exact/nearest prior session
    within 5 calendar days when reviewing a historical trade).
    """
    if not isinstance(breadth_history, dict) or not breadth_history:
        if target_date is None:
            return "Untagged", "💡 Tip: Run **⚡ Backfill** in the **🌐 Market Breadth** tab to enable automatic Regime suggestions here."
        return "Untagged", ""

    rows = []
    for d_str, payload in breadth_history.items():
        if isinstance(payload, dict):
            r = dict(payload)
            r["Date"] = str(d_str).strip()
            rows.append(r)
    if not rows:
        return "Untagged", ""

    df = pd.DataFrame(rows)
    df["_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["_dt"]).sort_values("_dt", ascending=True).reset_index(drop=True)
    if df.empty:
        return "Untagged", ""

    up4 = pd.to_numeric(df.get("Up 4%", 0), errors="coerce").fillna(0.0)
    dn4 = pd.to_numeric(df.get("Down 4%", 0), errors="coerce").fillna(0.0)
    df["_r5"] = (up4.rolling(5, min_periods=1).sum() / dn4.rolling(5, min_periods=1).sum().clip(lower=1.0)).round(2)

    if target_date is None:
        row = df.iloc[-1]
    else:
        t_dt = pd.to_datetime(target_date, errors="coerce")
        if pd.isna(t_dt):
            return "Untagged", ""
        prior = df[df["_dt"] <= t_dt.normalize()]
        if prior.empty:
            return "Untagged", ""
        cand = prior.iloc[-1]
        if (t_dt.normalize() - cand["_dt"]).days > 5:
            return "Untagged", ""
        row = cand

    p50 = pd.to_numeric(row.get("> 50S %"), errors="coerce")
    p20 = pd.to_numeric(row.get("> 20E %"), errors="coerce")
    r5 = pd.to_numeric(row.get("_r5"), errors="coerce")
    d_lbl = str(row.get("Date", "")).strip()

    if pd.isna(p50):
        return "Untagged", ""

    bench_above_50 = None
    if n500_series is not None and len(n500_series) >= 50:
        row_dt = row["_dt"]
        s_upto = n500_series.loc[:row_dt]
        if len(s_upto) >= 50:
            sma50_val = float(s_upto.rolling(50).mean().iloc[-1])
            if pd.notna(sma50_val):
                bench_above_50 = bool(float(s_upto.iloc[-1]) > sma50_val)

    sug = _classify_regime_unified(p50, p20, ratio_5d=r5, bench_above_50=bench_above_50)
    p20_s = f" | >20E: {p20:.0f}%" if pd.notna(p20) else ""
    r5_s = f" | 5D Ratio: {r5:.2f}" if pd.notna(r5) else ""
    n500_s = ""
    if bench_above_50 is not None:
        n500_s = " | N500 > 50S" if bench_above_50 else " | N500 < 50S"
    hint = f"📡 Breadth ({d_lbl}): >50S: {p50:.0f}%{p20_s}{r5_s}{n500_s} → Suggested: **{sug}**"
    return sug, hint


def _fmt_price_short(val):
    try:
        v = float(val)
        return f"{v:.0f}" if abs(v - round(v)) < 0.01 else f"{v:.1f}"
    except Exception:
        return ""


def _build_trade_bounded_overlay(row, exits_list, is_open_setup):
    """
    Builds bounded Entry / SL / Exit horizontal segments (strictly from Entry candle -> Exit candle,
    or Entry -> LAST bar for open positions) plus BUY and EXIT candle arrows.
    """
    date_b = str(row.get("Date Bought", "") or "").strip()
    if not date_b or date_b == "N/A":
        return None

    buy_p = pd.to_numeric(row.get("Buy Price (₹)"), errors="coerce")
    sl_p = pd.to_numeric(row.get("Initial SL (₹)"), errors="coerce")

    valid_exits = [
        (str(ed).strip(), float(ep))
        for ed, ep in (exits_list or [])
        if ed and str(ed).strip() != "N/A" and ep is not None and pd.notna(ep) and float(ep) > 0
    ]
    valid_exits.sort(key=lambda x: x[0])

    if is_open_setup:
        line_end = "LAST"
    elif valid_exits:
        line_end = valid_exits[-1][0]
    else:
        ds_row = str(row.get("Date Sold", "") or "").strip()
        line_end = ds_row if (ds_row and ds_row != "N/A") else date_b

    lines = []
    markers = []

    if pd.notna(buy_p) and float(buy_p) > 0:
        bp = round(float(buy_p), 2)
        lines.append({
            "points": [{"time": date_b, "value": bp}, {"time": line_end, "value": bp}],
            "color": "#16A34A",
            "lineStyle": 2,
            "lineWidth": 2,
            "title": "Buy",
        })
        markers.append({
            "time": date_b,
            "position": "belowBar",
            "color": "#16A34A",
            "shape": "arrowUp",
            "text": f"BUY ₹{_fmt_price_short(bp)}",
            "size": 1,
        })

    if pd.notna(sl_p) and float(sl_p) > 0:
        sp = round(float(sl_p), 2)
        lines.append({
            "points": [{"time": date_b, "value": sp}, {"time": line_end, "value": sp}],
            "color": "#EF4444",
            "lineStyle": 2,
            "lineWidth": 2,
            "title": "SL",
        })

    for idx_ex, (ex_d, ex_p) in enumerate(valid_exits[:4], 1):
        ep = round(float(ex_p), 2)
        ex_lbl = "EXIT" if len(valid_exits) == 1 else f"EX{idx_ex}"
        lines.append({
            "points": [{"time": date_b, "value": ep}, {"time": ex_d, "value": ep}],
            "color": "#0284C7",
            "lineStyle": 1,
            "lineWidth": 2,
            "title": ex_lbl,
        })
        markers.append({
            "time": ex_d,
            "position": "aboveBar",
            "color": "#0284C7",
            "shape": "arrowDown",
            "text": f"{ex_lbl} ₹{_fmt_price_short(ep)}",
            "size": 1,
        })

    if not lines and not markers:
        return None

    ticker_lbl = str(row.get("Ticker", "")).split(":")[-1]
    parts = [f"Buy ₹{_fmt_price_short(buy_p)}" if pd.notna(buy_p) else ""]
    if pd.notna(sl_p) and float(sl_p) > 0:
        parts.append(f"SL ₹{_fmt_price_short(sl_p)}")
    if valid_exits:
        parts.append(f"Exit ₹{_fmt_price_short(valid_exits[-1][1])}")
    summary_lbl = f"Trade {ticker_lbl}: " + " · ".join([p for p in parts if p])

    return {
        "label": summary_lbl,
        "hide_card_banner": True,
        "lines": lines,
        "markers": markers,
    }


def _tb_chart_meta_badge(row):
    """Builds a compact status + Risk/R-Multiple + Setup badge for Tradebook Chart View cards."""
    status = str(row.get("Status", "")).strip()
    parts = [status] if status else []

    if "OPEN" in status:
        pr = pd.to_numeric(row.get("Portfolio Risk %"), errors="coerce")
        if pd.notna(pr):
            parts.append("Free Roll" if pr == 0 else f"Risk {pr:.2f}%")
    else:
        r_txt = str(row.get("Setup R", "") or row.get("Realized R", "")).strip()
        if r_txt and r_txt != "0.00R":
            parts.append(r_txt)

    setup_t = str(row.get("Setup Type", "") or "").strip()
    if setup_t and setup_t != "Untagged":
        parts.append(setup_t.split(" (")[0])

    return " · ".join(parts)


def _sync_tags_across_signature(ticker, date_bought, buy_price, setup_type, market_regime):
    """Keeps Setup Type and Market Regime consistent across all split lots of a parent setup."""
    for tr in st.session_state.tradebook.get("trades", []):
        if (
            tr.get("ticker") == ticker
            and tr.get("date_bought") == date_bought
            and abs(float(tr.get("buy_price", 0.0)) - float(buy_price)) < 0.01
        ):
            tr["setup_type"] = setup_type
            tr["market_regime"] = market_regime


def send_tradebook_backup_email(df_export, tb_dict, starting_cap, nav, realized_pnl, win_rate):
    email_addr = st.secrets.get("EMAIL_ADDRESS", "")
    email_pass = st.secrets.get("EMAIL_APP_PASSWORD", "")

    if not email_addr or not email_pass:
        return False, "Missing EMAIL_ADDRESS or EMAIL_APP_PASSWORD in Secrets."

    try:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        subject = f"🛡️ Tradebook Database Backup - {now_str}"

        msg = MIMEMultipart()
        msg["From"] = email_addr
        msg["To"] = email_addr
        msg["Subject"] = subject

        html_body = f"""
        <html>
        <body style="font-family: Arial, sans-serif; color: #1e293b; line-height: 1.6;">
            <h2 style="color: #0f172a;">📓 Tradebook & Institutional Journal Backup</h2>
            <p>Here is your weekly automated backup of your complete trading portfolio database.</p>
            <table style="border-collapse: collapse; width: 100%; max-width: 500px; margin: 15px 0;">
                <tr style="background: #f1f5f9;"><td style="padding: 8px; border: 1px solid #cbd5e1;"><b>Starting Capital</b></td><td style="padding: 8px; border: 1px solid #cbd5e1;">₹{starting_cap:,.2f}</td></tr>
                <tr><td style="padding: 8px; border: 1px solid #cbd5e1;"><b>Portfolio NAV</b></td><td style="padding: 8px; border: 1px solid #cbd5e1;">₹{nav:,.2f}</td></tr>
                <tr style="background: #f1f5f9;"><td style="padding: 8px; border: 1px solid #cbd5e1;"><b>Realized P&L</b></td><td style="padding: 8px; border: 1px solid #cbd5e1;">₹{realized_pnl:,.2f}</td></tr>
                <tr><td style="padding: 8px; border: 1px solid #cbd5e1;"><b>Win Rate</b></td><td style="padding: 8px; border: 1px solid #cbd5e1;">{win_rate:.1f}%</td></tr>
                <tr style="background: #f1f5f9;"><td style="padding: 8px; border: 1px solid #cbd5e1;"><b>Total Trades Logged</b></td><td style="padding: 8px; border: 1px solid #cbd5e1;">{len(df_export)} lots</td></tr>
            </table>
            <p><b>Attachments:</b></p>
            <ul>
                <li><code>tradebook_backup.json</code> — Complete raw database file (with all notes, tags & chart links).</li>
                <li><code>tradebook_export.csv</code> — Excel-ready tabular export.</li>
            </ul>
        </body>
        </html>
        """
        msg.attach(MIMEText(html_body, "html"))

        # Attach CSV
        csv_bytes = df_export.to_csv(index=False, sep=";").encode("utf-8")
        part_csv = MIMEBase("application", "octet-stream")
        part_csv.set_payload(csv_bytes)
        encoders.encode_base64(part_csv)
        part_csv.add_header("Content-Disposition", f"attachment; filename=tradebook_{date.today().strftime('%Y%m%d')}.csv")
        msg.attach(part_csv)

        # Attach JSON
        json_bytes = json.dumps(tb_dict, indent=2).encode("utf-8")
        part_json = MIMEBase("application", "octet-stream")
        part_json.set_payload(json_bytes)
        encoders.encode_base64(part_json)
        part_json.add_header("Content-Disposition", f"attachment; filename=tradebook_backup_{date.today().strftime('%Y%m%d')}.json")
        msg.attach(part_json)

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(email_addr, email_pass)
        server.send_message(msg)
        server.quit()
        return True, "Backup email delivered successfully!"
    except Exception as e:
        return False, str(e)


def _compute_expectancy_table(evaluated_setups, group_cols):
    """Computes setup-aware Expectancy (R & ₹), Win %, Avg Win/Loss R, and Edge Verdict per bucket."""
    if not evaluated_setups:
        return pd.DataFrame()

    df_s = pd.DataFrame(evaluated_setups)
    rows = []
    for keys, g in df_s.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)

        n_tot = len(g)
        wins = g[g["is_win"]]
        losses = g[~g["is_win"]]
        n_w = len(wins)
        n_l = len(losses)

        wr_dec = n_w / n_tot if n_tot > 0 else 0.0
        lr_dec = 1.0 - wr_dec

        avg_win_r = float(wins["setup_r"].mean()) if n_w > 0 else 0.0
        avg_loss_r = float(abs(losses["setup_r"].mean())) if n_l > 0 else 0.0
        exp_r = (wr_dec * avg_win_r) - (lr_dec * avg_loss_r)

        avg_win_inr = float(wins["total_ret_inr"].mean()) if n_w > 0 else 0.0
        avg_loss_inr = float(abs(losses["total_ret_inr"].mean())) if n_l > 0 else 0.0
        exp_inr = (wr_dec * avg_win_inr) - (lr_dec * avg_loss_inr)

        tot_pnl = float(g["total_ret_inr"].sum())
        avg_ret_pct = float(g["setup_ret_pct"].mean())

        if n_tot < 5:
            verdict = "⚪ Low N (<5)"
        elif exp_r >= 0.25:
            verdict = "🟢 STRONG EDGE"
        elif exp_r > 0.0:
            verdict = "🟡 MARGINAL"
        else:
            verdict = "🔴 LEAK"

        row_d = {col: val for col, val in zip(group_cols, keys)}
        row_d.update({
            "Setups": n_tot,
            "W / L": f"{n_w}W / {n_l}L",
            "Win %": f"{wr_dec * 100:.1f}%",
            "Avg Win R": f"+{avg_win_r:.2f}R",
            "Avg Loss R": f"-{avg_loss_r:.2f}R",
            "Expectancy (R)": f"{exp_r:+.2f}R",
            "Expectancy (₹)": f"{'+' if exp_inr >= 0 else '-'}₹{abs(exp_inr):,.0f}",
            "Total P&L (₹)": f"{'+' if tot_pnl >= 0 else '-'}₹{abs(tot_pnl):,.0f}",
            "Avg Ret %": f"{avg_ret_pct:+.2f}%",
            "Verdict": verdict,
            "_sort_exp": exp_r,
            "_sort_n": n_tot,
        })
        rows.append(row_d)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(by=["_sort_exp", "_sort_n"], ascending=[False, False]).drop(
            columns=["_sort_exp", "_sort_n"]
        ).reset_index(drop=True)
    return out


@_fragment
def _render_tradebook_workspace_fragment(
    processed_trade_rows,
    tb_data,
    starting_cap,
    total_portfolio_nav,
    realized_pnl_total,
    overall_wr,
    breadth_history,
    n500_series,
    nifty_date_cache,
):
    """
    Isolated @st.fragment for the Tradebook Action Bar, Status/Month/Setup/Regime Filters,
    Table View / Chart View switch, row selection, and bounded Chart View pagination without
    re-running KPIs, Equity Curve, or Calendar.
    """
    df_all_export = pd.DataFrame(processed_trade_rows)

    # Derive available Entry Months (newest first) across all trades
    month_label_map = {}
    if not df_all_export.empty and "Date Bought" in df_all_export.columns:
        dt_b = pd.to_datetime(df_all_export["Date Bought"], errors="coerce")
        df_all_export["_entry_ym"] = dt_b.dt.strftime("%Y-%m").fillna("Unknown")
        valid_dts = dt_b.dropna().sort_values(ascending=False)
        for ts in valid_dts:
            ym = ts.strftime("%Y-%m")
            if ym not in month_label_map:
                month_label_map[ym] = ts.strftime("%b %Y")
    else:
        df_all_export["_entry_ym"] = pd.Series(dtype=str)

    month_options = ["All Months"] + list(month_label_map.values())
    label_to_ym = {v: k for k, v in month_label_map.items()}

    # Build filtered DataFrame from current widget states
    df_tb_display = df_all_export.copy()
    tb_filter = st.session_state.get("tb_display_filter", "All Positions")
    tb_month_sel = st.session_state.get("tb_month_filter", "All Months")
    if tb_month_sel not in month_options:
        tb_month_sel = "All Months"
        st.session_state["tb_month_filter"] = "All Months"

    tb_setup_sel = st.session_state.get("tb_setup_filter", "All Setups")
    tb_regime_sel = st.session_state.get("tb_regime_filter", "All Regimes")

    if not df_tb_display.empty:
        if tb_filter == "Open Positions Only":
            df_tb_display = df_tb_display[df_tb_display["Status"].str.contains("OPEN")]
        elif tb_filter == "Closed Trades Only":
            df_tb_display = df_tb_display[df_tb_display["Status"].str.contains("WIN|LOSS|SCRATCH|PARTIAL")]

        if tb_month_sel != "All Months":
            target_ym = label_to_ym.get(tb_month_sel)
            if target_ym:
                df_tb_display = df_tb_display[df_tb_display["_entry_ym"] == target_ym]

        if tb_setup_sel != "All Setups" and "Setup Type" in df_tb_display.columns:
            df_tb_display = df_tb_display[df_tb_display["Setup Type"] == tb_setup_sel]

        if tb_regime_sel != "All Regimes" and "Market Regime" in df_tb_display.columns:
            df_tb_display = df_tb_display[df_tb_display["Market Regime"] == tb_regime_sel]

        df_tb_display = df_tb_display.reset_index(drop=True)

    selection_state = st.session_state.get("tb_manage_table", {"selection": {"rows": []}})
    selected_rows = selection_state.get("selection", {}).get("rows", [])

    selected_trade_id = None
    if selected_rows and not df_tb_display.empty:
        idx = selected_rows[0]
        if idx < len(df_tb_display):
            selected_trade_id = df_tb_display.iloc[idx]["trade_id"]

    current_trade_ids_list = df_tb_display["trade_id"].tolist() if not df_tb_display.empty else []

    # Smart Fallback Engine for splitting lots
    def get_trade_property_with_fallback(trade_dict, prop_key):
        val = trade_dict.get(prop_key, "")
        if isinstance(val, str) and val.strip() and val.strip() != "Untagged":
            return val.strip()

        if prop_key in ["entry_chart_url", "trade_notes", "setup_type", "market_regime"]:
            t_ticker = trade_dict.get("ticker")
            t_date = trade_dict.get("date_bought")
            t_price = float(trade_dict.get("buy_price", 0.0))

            for other_tr in st.session_state.tradebook["trades"]:
                if other_tr.get("ticker") == t_ticker and other_tr.get("date_bought") == t_date:
                    if abs(float(other_tr.get("buy_price", 0.0)) - t_price) < 0.01:
                        other_val = other_tr.get(prop_key, "")
                        if isinstance(other_val, str) and other_val.strip() and other_val.strip() != "Untagged":
                            return other_val.strip()
        return "Untagged" if prop_key in ("setup_type", "market_regime") else ""

    # --- DIALOG MODALS ---
    @st.dialog("➕ Log New Position Entry", width="medium")
    def show_buy_modal():
        active_wl = st.session_state.get(
            "active_watchlist_name",
            list(st.session_state.watchlists.keys())[0],
        )
        wl_tickers = st.session_state.watchlists.get(active_wl, [])
        st.caption(f"📍 Populating tickers strictly from active watchlist: **{active_wl}**")

        sel_ticker = st.selectbox("Select Ticker from Active Watchlist:", options=wl_tickers, key="buy_modal_select_ticker")
        custom_ticker = st.text_input("OR Type Custom Ticker (e.g. NSE:BEL):", placeholder="NSE:BEL", key="buy_modal_custom_ticker")
        final_ticker = custom_ticker.strip().upper() if custom_ticker.strip() else sel_ticker

        # Fetch stored catalyst to auto-prefill notes
        clean_key = final_ticker.split(":")[-1].strip().upper() if final_ticker else ""
        cached_catalyst = st.session_state.get("catalyst_reports", {}).get(clean_key, {}).get("report_md", "")
        auto_prefill_notes = f"--- 🚀 AI Catalyst Report ---\n{cached_catalyst}\n----------------------------" if cached_catalyst else ""

        sug_regime, regime_hint = _infer_regime_from_firestore_breadth(breadth_history, n500_series=n500_series)
        default_reg_idx = MARKET_REGIME_OPTIONS.index(sug_regime) if sug_regime in MARKET_REGIME_OPTIONS else 0
        if regime_hint:
            st.caption(regime_hint)

        with st.form("buy_trade_form", clear_on_submit=True):
            b_date = st.date_input("Date Bought:", value=date.today())

            t_col1, t_col2 = st.columns(2)
            with t_col1:
                b_setup = st.selectbox("Setup Type:", options=SETUP_TYPE_OPTIONS, index=1)
            with t_col2:
                b_regime = st.selectbox("Market Regime:", options=MARKET_REGIME_OPTIONS, index=default_reg_idx)

            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                b_shares = st.number_input("Shares Bought:", min_value=1, value=1, step=1)
            with p_col2:
                b_price = st.number_input("Buy Price (₹):", min_value=0.0, value=0.0, step=1.0)
            with p_col3:
                b_sl = st.number_input("Initial Stop Loss (₹):", min_value=0.0, value=0.0, step=1.0)

            entry_chart_url = st.text_input("Entry Chart Image URL(s) (Optional):", placeholder="Paste TradingView image link(s)...")
            trade_notes = st.text_area("Trade Notes & Thesis:", value=auto_prefill_notes, placeholder="Why are you taking this setup? What is the trigger?")

            outlay = b_shares * b_price
            risk_amount = b_shares * (b_price - b_sl)
            st.caption(f"💡 Total Outlay: **₹{outlay:,.2f}** | Initial Risk (1R): **₹{risk_amount:,.2f}**")

            if st.form_submit_button("💾 Save Position Entry", use_container_width=True):
                if final_ticker and b_price > 0:
                    date_s_str = b_date.strftime("%Y-%m-%d")
                    nifty_close_buy = get_nifty500_price_fallback(
                        date_s_str, n500_series=n500_series, local_cache=nifty_date_cache
                    )

                    new_trade = {
                        "id": f"TRD_{int(time.time()*1000)}",
                        "ticker": final_ticker,
                        "status": "OPEN",
                        "date_bought": date_s_str,
                        "shares_bought": int(b_shares),
                        "shares_sold": 0,
                        "buy_price": float(b_price),
                        "initial_sl": float(b_sl),
                        "setup_type": b_setup,
                        "market_regime": b_regime,
                        "nifty500_buy_close": nifty_close_buy,
                        "entry_chart_url": entry_chart_url,
                        "trade_notes": trade_notes,
                    }
                    st.session_state.tradebook["trades"].append(new_trade)
                    save_tradebook(st.session_state.tradebook)
                    st.success(f"✅ Logged position for **{final_ticker}**!")
                    _rerun_app()

    @st.dialog("➖ Log Exit or Partial Sell", width="medium")
    def show_sell_modal(preselected_t_id=None):
        open_lots = [t for t in st.session_state.tradebook["trades"] if t.get("status") == "OPEN"]
        if not open_lots:
            st.info("No open trades currently in your Tradebook!")
            return

        lot_options = []
        default_idx = 0
        for i, t in enumerate(open_lots):
            lbl = f"{t['ticker']} (Bought {t['date_bought']} | {t['shares_bought'] - t['shares_sold']} shs @ ₹{t['buy_price']})"
            lot_options.append((lbl, t))
            if t.get("id") == preselected_t_id:
                default_idx = i

        lot_labels = [opt[0] for opt in lot_options]
        sel_label = st.selectbox("Select Active Position Lot to Sell:", options=lot_labels, index=default_idx)
        sel_lot = next(opt[1] for opt in lot_options if opt[0] == sel_label)
        max_sell = sel_lot["shares_bought"] - sel_lot["shares_sold"]

        with st.form("sell_trade_form", clear_on_submit=True):
            s_date = st.date_input("Date Sold:", value=date.today())
            s_shares = st.number_input("Shares Sold:", min_value=1, max_value=max_sell, value=max_sell, step=1)
            s_price = st.number_input("Sell Price (₹):", min_value=0.1, value=sel_lot["buy_price"], step=1.0)

            exit_chart_url = st.text_input("Exit Chart Image URL(s) (Optional):", placeholder="Paste TradingView image link(s)...")
            st.caption("📝 Original notes are preserved. Add new exit notes below:")
            new_exit_notes = st.text_area("Exit Notes / Lessons (will be appended):", placeholder="What did you do well? What could be improved?")

            if st.form_submit_button("💾 Execute Exit / Partial Sell", use_container_width=True):
                date_s_str = s_date.strftime("%Y-%m-%d")
                nifty_close_sell = get_nifty500_price_fallback(
                    date_s_str, n500_series=n500_series, local_cache=nifty_date_cache
                )

                final_notes = sel_lot.get("trade_notes", "")
                if new_exit_notes.strip():
                    prefix = "\n\n--- Exit Notes ---\n" if final_notes.strip() else ""
                    final_notes += prefix + new_exit_notes.strip()

                if s_shares == max_sell:
                    sel_lot["status"] = "CLOSED"
                    sel_lot["shares_sold"] += s_shares
                    sel_lot["sell_price"] = float(s_price)
                    sel_lot["date_sold"] = date_s_str
                    sel_lot["nifty500_sell_close"] = nifty_close_sell
                    sel_lot["exit_chart_url"] = exit_chart_url
                    sel_lot["trade_notes"] = final_notes
                else:
                    closed_split_lot = {
                        "id": f"TRD_{int(time.time()*1000)}",
                        "ticker": sel_lot["ticker"],
                        "status": "CLOSED",
                        "date_bought": sel_lot["date_bought"],
                        "date_sold": date_s_str,
                        "shares_bought": int(s_shares),
                        "shares_sold": int(s_shares),
                        "buy_price": sel_lot["buy_price"],
                        "sell_price": float(s_price),
                        "initial_sl": sel_lot["initial_sl"],
                        "setup_type": sel_lot.get("setup_type", "Untagged"),
                        "market_regime": sel_lot.get("market_regime", "Untagged"),
                        "nifty500_buy_close": sel_lot.get(
                            "nifty500_buy_close",
                            get_nifty500_price_fallback(
                                sel_lot["date_bought"], n500_series=n500_series, local_cache=nifty_date_cache
                            ),
                        ),
                        "nifty500_sell_close": nifty_close_sell,
                        "entry_chart_url": sel_lot.get("entry_chart_url", ""),
                        "exit_chart_url": exit_chart_url,
                        "trade_notes": final_notes,
                    }
                    sel_lot["shares_bought"] -= s_shares
                    st.session_state.tradebook["trades"].append(closed_split_lot)

                save_tradebook(st.session_state.tradebook)
                st.success(f"✅ Executed exit for **{sel_lot['ticker']}**!")
                _rerun_app()

    @st.dialog("✏️ Edit or Delete Trade", width="medium")
    def show_edit_modal(t_id):
        idx = None
        for i, tr in enumerate(st.session_state.tradebook["trades"]):
            if tr.get("id") == t_id:
                idx = i
                break

        if idx is None:
            st.error("Trade not found.")
            return

        sel_tr = st.session_state.tradebook["trades"][idx]
        curr_setup = get_trade_property_with_fallback(sel_tr, "setup_type")
        curr_regime = get_trade_property_with_fallback(sel_tr, "market_regime")
        setup_opts = SETUP_TYPE_OPTIONS if curr_setup in SETUP_TYPE_OPTIONS else [curr_setup] + SETUP_TYPE_OPTIONS
        regime_opts = MARKET_REGIME_OPTIONS if curr_regime in MARKET_REGIME_OPTIONS else [curr_regime] + MARKET_REGIME_OPTIONS

        st.markdown(f"**Editing Trade:** {sel_tr.get('ticker')} | **Bought:** {sel_tr.get('date_bought')}")
        _, entry_hint = _infer_regime_from_firestore_breadth(
            breadth_history, n500_series=n500_series, target_date=sel_tr.get("date_bought")
        )
        if entry_hint:
            st.caption(entry_hint)
        st.markdown("---")

        with st.form("edit_trade_form"):
            r0c1, r0c2 = st.columns(2)
            with r0c1:
                e_status = st.selectbox("Status", ["OPEN", "CLOSED"], index=0 if sel_tr.get("status") == "OPEN" else 1)
            with r0c2:
                e_tick = st.text_input("Ticker", sel_tr.get("ticker", ""))

            rt1, rt2 = st.columns(2)
            with rt1:
                e_setup = st.selectbox("Setup Type", setup_opts, index=setup_opts.index(curr_setup))
            with rt2:
                e_regime = st.selectbox("Market Regime", regime_opts, index=regime_opts.index(curr_regime))

            c1, c2 = st.columns(2)
            with c1:
                e_sh_b = st.number_input("Shares Bought", value=int(sel_tr.get("shares_bought", 0)))
                e_bp = st.number_input("Buy Price", value=float(sel_tr.get("buy_price", 0.0)))
                e_db = st.date_input("Date Bought", pd.to_datetime(sel_tr.get("date_bought", date.today())))
                e_sl = st.number_input("Initial SL", value=float(sel_tr.get("initial_sl", 0.0)))
            with c2:
                e_sh_s = st.number_input("Shares Sold", value=int(sel_tr.get("shares_sold", 0)))
                e_sp = st.number_input("Sell Price", value=float(sel_tr.get("sell_price", 0.0)))
                e_ds_val = (pd.to_datetime(sel_tr.get("date_sold")) if sel_tr.get("date_sold") and sel_tr.get("date_sold") != "N/A" else date.today())
                e_ds = st.date_input("Date Sold", e_ds_val)

            with st.expander("🖼️ Chart URLs & Trade Notes", expanded=False):
                e_entry_url = st.text_input("Entry Chart URL(s)", sel_tr.get("entry_chart_url", ""))
                e_exit_url = st.text_input("Exit Chart URL(s)", sel_tr.get("exit_chart_url", ""))
                e_notes = st.text_area("Trade Notes", sel_tr.get("trade_notes", ""))

            col_upd, col_del = st.columns(2)
            with col_upd:
                submit_upd = st.form_submit_button("💾 Update Trade", use_container_width=True)
            with col_del:
                submit_del = st.form_submit_button("🗑️ Delete Trade", use_container_width=True)

            if submit_upd:
                sel_tr["status"] = e_status
                sel_tr["ticker"] = e_tick
                sel_tr["shares_bought"] = e_sh_b
                sel_tr["buy_price"] = e_bp
                sel_tr["date_bought"] = e_db.strftime("%Y-%m-%d")
                sel_tr["initial_sl"] = e_sl
                sel_tr["shares_sold"] = e_sh_s
                sel_tr["sell_price"] = e_sp
                sel_tr["date_sold"] = e_ds.strftime("%Y-%m-%d") if e_status == "CLOSED" else "N/A"
                sel_tr["setup_type"] = e_setup
                sel_tr["market_regime"] = e_regime
                sel_tr["entry_chart_url"] = e_entry_url
                sel_tr["exit_chart_url"] = e_exit_url
                sel_tr["trade_notes"] = e_notes
                _sync_tags_across_signature(e_tick, sel_tr["date_bought"], e_bp, e_setup, e_regime)
                save_tradebook(st.session_state.tradebook)
                st.success("Trade updated successfully!")
                _rerun_app()
            if submit_del:
                st.session_state.tradebook["trades"].pop(idx)
                save_tradebook(st.session_state.tradebook)
                st.success("Trade deleted successfully!")
                _rerun_app()

    @st.dialog("👁️ Review Trade Post-Mortem", width="large")
    def show_review_modal(initial_t_id, valid_trade_ids):
        def update_curr_id(new_id):
            st.session_state["review_modal_current_id"] = new_id

        if "review_modal_init_id" not in st.session_state or st.session_state["review_modal_init_id"] != initial_t_id:
            st.session_state["review_modal_init_id"] = initial_t_id
            st.session_state["review_modal_current_id"] = initial_t_id

        curr_id = st.session_state["review_modal_current_id"]

        if curr_id not in valid_trade_ids:
            if initial_t_id in valid_trade_ids:
                curr_id = initial_t_id
                st.session_state["review_modal_current_id"] = initial_t_id
            else:
                st.error("Trade data not found in current view.")
                return

        curr_idx = valid_trade_ids.index(curr_id)

        nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
        with nav_col1:
            st.button("⬅️ Previous Trade", disabled=(curr_idx == 0), on_click=update_curr_id, args=[valid_trade_ids[curr_idx - 1] if curr_idx > 0 else curr_id], use_container_width=True)
        with nav_col2:
            st.markdown(f"<div style='text-align: center; padding-top: 5px; color: #a0aec0;'><b>Reviewing Trade {curr_idx + 1} of {len(valid_trade_ids)}</b></div>", unsafe_allow_html=True)
        with nav_col3:
            st.button("Next Trade ➡️", disabled=(curr_idx == len(valid_trade_ids) - 1), on_click=update_curr_id, args=[valid_trade_ids[curr_idx + 1] if curr_idx < len(valid_trade_ids) - 1 else curr_id], use_container_width=True)

        st.markdown("---")

        sel_tr = next((tr for tr in st.session_state.tradebook["trades"] if tr.get("id") == curr_id), None)
        p_row = next((r for r in processed_trade_rows if r["trade_id"] == curr_id), None)

        st.markdown(f"### 🔍 {p_row['Ticker']} | {p_row['raw_status']} ({p_row['Date Bought']})")

        try:
            d1 = pd.to_datetime(p_row["Date Bought"])
            d2 = pd.to_datetime(p_row["Date Sold"] if p_row["Date Sold"] != "N/A" else date.today())
            days_held = max(1, (d2 - d1).days)
        except Exception:
            days_held = 1

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Return %", f"{p_row['Abs Return %']:+.2f}%")
        pnl_val = p_row["Gain / Loss (₹)"]
        m2.metric("P&L (₹)", f"{'+' if pnl_val >= 0 else '-'}₹{abs(pnl_val):,.1f}")
        m3.metric("R-Multiple", p_row["Realized R"] if p_row["raw_status"] == "CLOSED" else "OPEN")
        m4.metric("Days Held", f"{days_held}d")

        # Historical entry-date breadth hint from Firestore breadth_history
        sug_entry_reg, entry_breadth_hint = _infer_regime_from_firestore_breadth(
            breadth_history, n500_series=n500_series, target_date=p_row["Date Bought"]
        )
        if entry_breadth_hint:
            st.caption(entry_breadth_hint)

        # Quick Setup & Market Regime tagging right inside Post-Mortem Review
        curr_s = get_trade_property_with_fallback(sel_tr, "setup_type")
        curr_r = get_trade_property_with_fallback(sel_tr, "market_regime")
        if curr_r == "Untagged" and sug_entry_reg in MARKET_REGIME_OPTIONS and sug_entry_reg != "Untagged":
            default_r_val = sug_entry_reg
        else:
            default_r_val = curr_r

        s_opts = SETUP_TYPE_OPTIONS if curr_s in SETUP_TYPE_OPTIONS else [curr_s] + SETUP_TYPE_OPTIONS
        r_opts = MARKET_REGIME_OPTIONS if default_r_val in MARKET_REGIME_OPTIONS else [default_r_val] + MARKET_REGIME_OPTIONS

        tg1, tg2, tg3 = st.columns([1.6, 1.6, 0.9])
        with tg1:
            rev_setup = st.selectbox("📐 Setup Type", s_opts, index=s_opts.index(curr_s), key=f"rev_setup_{curr_id}")
        with tg2:
            rev_regime = st.selectbox("🌦️ Market Regime", r_opts, index=r_opts.index(default_r_val), key=f"rev_regime_{curr_id}")
        with tg3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("💾 Save Tags", type="primary", use_container_width=True, key=f"rev_save_tags_{curr_id}"):
                sel_tr["setup_type"] = rev_setup
                sel_tr["market_regime"] = rev_regime
                _sync_tags_across_signature(
                    sel_tr.get("ticker"), sel_tr.get("date_bought"), sel_tr.get("buy_price", 0.0),
                    rev_setup, rev_regime,
                )
                save_tradebook(st.session_state.tradebook)
                st.toast("Saved Setup & Regime tags!", icon="✅")

        st.markdown("---")

        safe_entry_url = get_trade_property_with_fallback(sel_tr, "entry_chart_url")
        safe_trade_notes = get_trade_property_with_fallback(sel_tr, "trade_notes")
        safe_exit_url = sel_tr.get("exit_chart_url", "")

        tab1, tab2, tab3 = st.tabs(["🟢 Entry Charts", "🔴 Exit Charts", "📝 Trade Notes & Lessons"])

        def render_multi_charts(url_string):
            if not url_string:
                st.info("No chart URLs provided.")
                return

            urls = [u.strip() for u in re.split(r"[,;\s\n]+", url_string) if u.strip().startswith("http")]
            if not urls:
                st.info("No valid URLs found. Make sure links start with http:// or https://")
                return

            for i, url in enumerate(urls):
                st.markdown(
                    f"""
                    <div style="margin-bottom: 10px; border: 1px solid #475569; border-radius: 8px; overflow: hidden; background: #1e293b;">
                        <img src="{url}" style="width: 100%; display: block;">
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(f"**🔗 [Open Chart {i+1} in Browser]({url})**")
                st.markdown("<br>", unsafe_allow_html=True)

        with tab1:
            render_multi_charts(safe_entry_url)

        with tab2:
            render_multi_charts(safe_exit_url)

        with tab3:
            notes = st.text_area("📝 Trade Notes & Lessons Learned:", value=safe_trade_notes, height=230, key=f"notes_area_{curr_id}")
            if st.button("💾 Save Notes & Tags", key=f"save_btn_{curr_id}", use_container_width=True):
                sel_tr["trade_notes"] = notes
                sel_tr["setup_type"] = rev_setup
                sel_tr["market_regime"] = rev_regime
                _sync_tags_across_signature(
                    sel_tr.get("ticker"), sel_tr.get("date_bought"), sel_tr.get("buy_price", 0.0),
                    rev_setup, rev_regime,
                )
                save_tradebook(st.session_state.tradebook)
                st.success("Notes & tags saved successfully!")

    @st.dialog("⚙️ Configure Account & Backups", width="small")
    def show_config_modal():
        with st.form("config_capital_form"):
            cap = st.number_input("Starting Portfolio Capital (₹):", min_value=10000.0, value=starting_cap, step=25000.0)
            if st.form_submit_button("💾 Save Config", use_container_width=True):
                st.session_state.tradebook["config"]["starting_capital"] = float(cap)
                save_tradebook(st.session_state.tradebook)
                st.success("Config updated!")
                _rerun_app()

        st.markdown("---")
        st.markdown("**🛡️ Cloud Database Backup**")
        st.caption("Auto-dispatches every Friday after 15:30 IST to your email. Click below to force an immediate backup.")
        if st.button("📧 Email Full Database Backup Now", use_container_width=True, type="secondary"):
            with st.spinner("Dispatching encrypted database JSON & CSV attachments..."):
                export_df = df_all_export if not df_all_export.empty else df_tb_display
                ok, msg = send_tradebook_backup_email(export_df, tb_data, starting_cap, total_portfolio_nav, realized_pnl_total, overall_wr)
                if ok:
                    st.success("✅ Complete database backup sent to your email!")
                else:
                    st.error(f"❌ Backup email failed: {msg}")

    # --- TOP ACTION BUTTONS ---
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5, ctrl_col6 = st.columns([1.1, 1.1, 1.1, 1.1, 1.1, 2.2])
    with ctrl_col1:
        if st.button("➕ Log New Buy", type="primary", use_container_width=True): show_buy_modal()
    with ctrl_col2:
        if st.button("➖ Log Exit", type="secondary", use_container_width=True): show_sell_modal(selected_trade_id)
    with ctrl_col3:
        if st.button("✏️ Edit", type="secondary", use_container_width=True, disabled=(selected_trade_id is None)): show_edit_modal(selected_trade_id)
    with ctrl_col4:
        if st.button("👁️ Review", type="secondary", use_container_width=True, disabled=(selected_trade_id is None)):
            show_review_modal(selected_trade_id, current_trade_ids_list)
    with ctrl_col5:
        if st.button("⚙️ Config", type="secondary", use_container_width=True): show_config_modal()
    with ctrl_col6:
        st.radio("Display Filter:", options=["All Positions", "Open Positions Only", "Closed Trades Only"], horizontal=True, key="tb_display_filter", label_visibility="collapsed")

    # --- MONTH, SETUP TYPE & MARKET REGIME FILTER BAR ---
    if processed_trade_rows:
        used_setups = sorted(set(df_all_export["Setup Type"].dropna().tolist())) if "Setup Type" in df_all_export.columns else []
        used_regimes = sorted(set(df_all_export["Market Regime"].dropna().tolist())) if "Market Regime" in df_all_export.columns else []
        setup_filter_opts = ["All Setups"] + [s for s in SETUP_TYPE_OPTIONS if s in used_setups] + [s for s in used_setups if s not in SETUP_TYPE_OPTIONS]
        regime_filter_opts = ["All Regimes"] + [r for r in MARKET_REGIME_OPTIONS if r in used_regimes] + [r for r in used_regimes if r not in MARKET_REGIME_OPTIONS]

        if st.session_state.get("tb_setup_filter") not in setup_filter_opts:
            st.session_state["tb_setup_filter"] = "All Setups"
        if st.session_state.get("tb_regime_filter") not in regime_filter_opts:
            st.session_state["tb_regime_filter"] = "All Regimes"

        fl1, fl2, fl3 = st.columns([1.15, 1.45, 1.45])
        with fl1:
            st.selectbox("📅 Entry Month:", options=month_options, key="tb_month_filter")
        with fl2:
            st.selectbox("📐 Setup Type:", options=setup_filter_opts, key="tb_setup_filter")
        with fl3:
            st.selectbox("🌦️ Market Regime:", options=regime_filter_opts, key="tb_regime_filter")

    if df_tb_display.empty:
        if not processed_trade_rows:
            st.info("Your Tradebook is empty! Click **'➕ Log New Buy'** above to record your first position.")
        else:
            st.info(f"No rows match the active filters (**{tb_filter}** · **{tb_month_sel}** · **{tb_setup_sel}** · **{tb_regime_sel}**).")
        return

    if total_portfolio_nav > 0:
        curr_val_num = pd.to_numeric(df_tb_display["Current Value (₹)"], errors="coerce").fillna(0.0)
        df_tb_display["Allocation %"] = np.where(curr_val_num > 0, (curr_val_num / total_portfolio_nav) * 100.0, 0.0)
    else:
        df_tb_display["Allocation %"] = 0.0

    float_cols_2dec = [
        "Buy Price (₹)", "Initial SL (₹)", "Current / Sold Price (₹)",
        "Gain / Loss (₹)", "Booked Value (₹)", "Realised Gains (₹)",
        "Abs Return %", "Avg Ret %", "Total Ret (₹)", "Unrealised Value (₹)",
        "Capital Invested (₹)", "Current Value (₹)", "Allocation %", "Portfolio Risk %",
    ]
    for fc in float_cols_2dec:
        if fc in df_tb_display.columns:
            df_tb_display[fc] = pd.to_numeric(df_tb_display[fc], errors="coerce").round(2)

    seen_sigs = set()
    sno_display_list = []
    avg_ret_list = []
    tot_ret_list = []
    port_risk_list = []
    for sig, sno_n, a_ret, t_ret, p_risk in zip(
        df_tb_display["Signature"].tolist(),
        df_tb_display["S.No._num"].tolist(),
        df_tb_display["Avg Ret %"].tolist(),
        df_tb_display["Total Ret (₹)"].tolist(),
        df_tb_display["Portfolio Risk %"].tolist(),
    ):
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            sno_display_list.append(str(sno_n))
            avg_ret_list.append(a_ret)
            tot_ret_list.append(t_ret)
            port_risk_list.append(p_risk)
        else:
            sno_display_list.append("")
            avg_ret_list.append(None)
            tot_ret_list.append(None)
            port_risk_list.append(None)

    df_tb_display["S.No."] = sno_display_list
    df_tb_display["Avg Ret %"] = avg_ret_list
    df_tb_display["Total Ret (₹)"] = tot_ret_list
    df_tb_display["Portfolio Risk %"] = port_risk_list

    tb_table_columns = [
        "S.No.", "Ticker", "Status", "Setup Type", "Market Regime",
        "Shares Bought", "Date Bought", "Buy Price (₹)",
        "Initial SL (₹)", "Current / Sold Price (₹)", "Gain / Loss (₹)", "Realized R",
        "Shares Sold", "Date Sold", "Booked Value (₹)", "Realised Gains (₹)", "Shares Remaining",
        "Abs Return %", "Unrealised Value (₹)", "Capital Invested (₹)",
        "Current Value (₹)", "Allocation %", "Portfolio Risk %", "Avg Ret %", "Total Ret (₹)",
    ]

    # Tradebook Header + Table / Chart View Switch
    tbh1, tbh2 = st.columns([2.8, 1.2])
    with tbh1:
        month_tag = f" · {tb_month_sel}" if tb_month_sel != "All Months" else ""
        st.subheader(f"📋 Tradebook ({len(df_tb_display)} Rows{month_tag})")
    with tbh2:
        st.write("")
        tb_view_mode = st.radio(
            "Tradebook Display Mode",
            options=["📋 Table View", "📈 Chart View"],
            horizontal=True,
            key="tb_view_mode",
            label_visibility="collapsed",
        )

    if tb_view_mode == "📈 Chart View":
        # Collect closed/partial exit (date, price) pairs and open-status per setup
        exits_by_sig = {}
        is_open_by_sig = {}
        for sig_k, r_stat, ds_raw, sp_raw, sh_rem in zip(
            df_tb_display["Signature"].tolist(),
            df_tb_display["raw_status"].tolist(),
            df_tb_display["Date Sold"].tolist(),
            df_tb_display["Current / Sold Price (₹)"].tolist(),
            df_tb_display["Shares Remaining"].tolist(),
        ):
            if r_stat == "OPEN" or int(sh_rem or 0) > 0:
                is_open_by_sig[sig_k] = True
            if r_stat == "CLOSED":
                sp = pd.to_numeric(sp_raw, errors="coerce")
                ds_s = str(ds_raw or "").strip()
                if pd.notna(sp) and sp > 0 and ds_s and ds_s != "N/A":
                    exits_by_sig.setdefault(sig_k, [])
                    pair = (ds_s, round(float(sp), 2))
                    if pair not in exits_by_sig[sig_k]:
                        exits_by_sig[sig_k].append(pair)

        df_tb_charts = df_tb_display.drop_duplicates(subset=["Signature"], keep="first").copy().reset_index(drop=True)

        overlays_list = []
        subtitles_list = []
        for _, r in df_tb_charts.iterrows():
            sig_k = r["Signature"]
            ex_list = exits_by_sig.get(sig_k, [])
            is_open_s = bool(is_open_by_sig.get(sig_k, False))
            overlays_list.append(_build_trade_bounded_overlay(r, ex_list, is_open_s))

            db = str(r.get("Date Bought", ""))
            if is_open_s:
                date_span = f"Bought {db} (Open)"
            elif ex_list:
                date_span = f"{db} → {ex_list[-1][0]}"
            else:
                ds_r = str(r.get("Date Sold", "N/A"))
                date_span = f"Bought {db}" if ds_r == "N/A" else f"{db} → {ds_r}"

            bp_s = _fmt_price_short(r.get("Buy Price (₹)"))
            sl_s = _fmt_price_short(r.get("Initial SL (₹)"))
            subtitles_list.append(f"{date_span} · B:{bp_s} SL:{sl_s}")

        df_tb_charts["_pattern_overlay"] = overlays_list
        df_tb_charts["_card_ret_pct"] = pd.to_numeric(df_tb_charts["Avg Ret %"], errors="coerce").fillna(
            pd.to_numeric(df_tb_charts["Abs Return %"], errors="coerce")
        )
        df_tb_charts["_chart_subtitle"] = subtitles_list

        st.caption(
            f"📈 Showing **{len(df_tb_charts)}** unique setup(s) · "
            "**Bounded Trade Overlay:** 🟢 Green dashed = **Buy** (`▲ BUY` arrow on entry candle) · "
            "🔴 Red dashed = **Initial SL** · 🔵 Blue dotted = **Exit** (`▼ EXIT` arrow on exit candle). "
            "Lines appear strictly between Entry & Exit candles."
        )

        filt_sig = re.sub(r"[^a-z0-9]+", "_", f"{tb_filter}_{tb_month_sel}_{tb_setup_sel}_{tb_regime_sel}".lower())[:36]
        render_chart_grid_body(
            df_tb_charts,
            key_prefix=f"tb_{filt_sig}",
            symbol_col="Ticker",
            fallback_symbol_col="Ticker",
            rs_col="RS Rating",
            chg_col="_card_ret_pct",
            close_col="Current / Sold Price (₹)",
            subtitle_col="_chart_subtitle",
            price_lines_fn=None,
            meta_badge_fn=_tb_chart_meta_badge,
            default_per_page=8,
            default_cols=2,
            show_watchlist_add=False,
        )
    else:
        # Silently pre-warm top unique setups + active RS benchmark while user inspects Table View
        df_tb_prefetch = df_tb_display.drop_duplicates(subset=["Signature"], keep="first")
        prefetch_table_top_charts(
            df_tb_prefetch,
            symbol_col="Ticker",
            fallback_symbol_col="Ticker",
            default_per_page=8,
        )

        st.caption("💡 Select a row to Edit, Delete, Log an Exit, or Review/Tag Setup & Market Regime.")

        col_cfg = get_left_aligned_column_config(tb_table_columns)
        col_cfg["Setup Type"] = st.column_config.Column("Setup Type", alignment="left", width=215)
        col_cfg["Market Regime"] = st.column_config.Column("Market Regime", alignment="left", width=215)

        st.dataframe(
            df_tb_display[tb_table_columns],
            use_container_width=True,
            hide_index=True,
            height=420,
            on_select="rerun",
            selection_mode="single-row",
            key="tb_manage_table",
            column_config=col_cfg,
        )


def render_tradebook_tab():
    st.subheader("📓 Tradebook & Institutional Risk Journal")
    st.caption(
        "Lot-based execution tracking, 1R risk-reward metrics, Setup × Market Regime Expectancy, "
        "portfolio heat, Nifty 500 Shadow Benchmark Alpha, and Trading Performance Calendar."
    )

    tb_data = st.session_state.tradebook
    starting_cap = float(tb_data.get("config", {}).get("starting_capital", 500000.0))
    raw_trades = tb_data.get("trades", [])

    all_trades = sorted(
        raw_trades,
        key=lambda x: (
            x.get("date_bought", "1900-01-01"),
            x.get("ticker", ""),
            1 if x.get("status") == "OPEN" else 0,
            x.get("date_sold", "1900-01-01"),
        ),
        reverse=True,
    )

    breadth_history = st.session_state.get("breadth_history") or {}
    n500_series = _build_nifty500_series(breadth_history)
    nifty_date_cache = {}

    open_trade_tickers = [
        t["ticker"] for t in all_trades if t.get("status") == "OPEN"
    ]
    live_price_map = get_live_prices_for_tickers(open_trade_tickers)

    cash_balance = starting_cap
    realized_pnl_total = 0.0
    unrealized_pnl_total = 0.0
    open_invested_total = 0.0
    open_current_val_total = 0.0

    bench_open_live_val_total = 0.0
    bench_realized_pnl_total = 0.0
    trades_beating_bench = 0
    evaluated_bench_trades = 0

    latest_nifty_close = (
        float(n500_series.iloc[-1])
        if not n500_series.empty
        else 23681.15
    )

    processed_trade_rows = []
    trade_signatures = {}
    sig_tags = {}
    sig_counter = 1

    for tr in all_trades:
        sig = f"{tr.get('ticker')}_{tr.get('date_bought')}_{tr.get('buy_price')}"
        if sig not in trade_signatures:
            trade_signatures[sig] = sig_counter
            sig_counter += 1
        # Inherit non-empty Setup / Regime across split lots of the same parent setup
        st_val = str(tr.get("setup_type", "") or "").strip()
        mr_val = str(tr.get("market_regime", "") or "").strip()
        if sig not in sig_tags:
            sig_tags[sig] = {"setup_type": "Untagged", "market_regime": "Untagged"}
        if st_val and st_val != "Untagged":
            sig_tags[sig]["setup_type"] = st_val
        if mr_val and mr_val != "Untagged":
            sig_tags[sig]["market_regime"] = mr_val

    for idx, tr in enumerate(all_trades, 1):
        status = tr.get("status", "OPEN")
        ticker = tr.get("ticker", "N/A").strip().upper()
        clean_sym = ticker.split(":")[-1] if ":" in ticker else ticker

        sh_bought = int(tr.get("shares_bought", 0))
        sh_sold = int(tr.get("shares_sold", 0))
        sh_rem = max(0, sh_bought - sh_sold)

        b_price = float(tr.get("buy_price", 0.0))
        sl_price = float(tr.get("initial_sl", b_price * 0.92))
        date_b = tr.get("date_bought", "N/A")

        sig = f"{ticker}_{date_b}_{b_price}"
        sl_num_shared = trade_signatures[sig]
        setup_type = str(tr.get("setup_type", "") or "").strip()
        if not setup_type or setup_type == "Untagged":
            setup_type = sig_tags.get(sig, {}).get("setup_type", "Untagged")
        market_regime = str(tr.get("market_regime", "") or "").strip()
        if not market_regime or market_regime == "Untagged":
            market_regime = sig_tags.get(sig, {}).get("market_regime", "Untagged")

        unit_risk = max(0.01, b_price - sl_price)
        nifty_buy_close = get_nifty500_price_fallback(
            date_b, n500_series=n500_series, local_cache=nifty_date_cache
        )

        if status == "OPEN":
            curr_price = float(
                live_price_map.get(
                    ticker,
                    live_price_map.get(clean_sym, tr.get("current_price", b_price)),
                )
            )
            date_s = "N/A"

            capital_invested = sh_rem * b_price
            curr_val = sh_rem * curr_price
            booked_val = 0.0

            realized_pnl = 0.0
            unrealized_pnl = sh_rem * (curr_price - b_price)

            open_invested_total += capital_invested
            open_current_val_total += curr_val
            unrealized_pnl_total += unrealized_pnl

            cash_balance -= capital_invested

            bench_lot_val = capital_invested * (latest_nifty_close / nifty_buy_close) if nifty_buy_close > 0 else capital_invested
            bench_open_live_val_total += bench_lot_val

            lot_return_pct = (((curr_price - b_price) / b_price) * 100) if b_price > 0 else 0.0
            bench_return_pct = (((latest_nifty_close - nifty_buy_close) / nifty_buy_close) * 100) if nifty_buy_close > 0 else 0.0

            if lot_return_pct > bench_return_pct:
                trades_beating_bench += 1
            evaluated_bench_trades += 1

            realized_r = 0.0
            r_num = 0.0

        else:
            sold_price = float(tr.get("sell_price", b_price))
            curr_price = sold_price
            date_s = tr.get("date_sold", "N/A")

            capital_invested = sh_sold * b_price
            booked_val = sh_sold * sold_price
            curr_val = 0.0

            realized_pnl = sh_sold * (sold_price - b_price)
            unrealized_pnl = 0.0

            realized_pnl_total += realized_pnl
            cash_balance += (booked_val - capital_invested)

            nifty_sell_close = get_nifty500_price_fallback(
                date_s, n500_series=n500_series, local_cache=nifty_date_cache
            )
            bench_lot_pnl = capital_invested * ((nifty_sell_close - nifty_buy_close) / nifty_buy_close) if nifty_buy_close > 0 else 0.0
            bench_realized_pnl_total += bench_lot_pnl

            lot_return_pct = (((sold_price - b_price) / b_price) * 100) if b_price > 0 else 0.0
            bench_return_pct = (((nifty_sell_close - nifty_buy_close) / nifty_buy_close) * 100) if nifty_buy_close > 0 else 0.0

            if lot_return_pct > bench_return_pct:
                trades_beating_bench += 1
            evaluated_bench_trades += 1

            r_num = realized_pnl / (sh_sold * unit_risk) if (sh_sold * unit_risk) > 0 else 0.0
            realized_r = r_num

        tot_return_inr = realized_pnl + unrealized_pnl
        abs_return_pct = (
            ((curr_price - b_price) / b_price) * 100 if b_price > 0 else 0.0
        )

        processed_trade_rows.append({
            "trade_id": tr.get("id"),
            "S.No._num": sl_num_shared,
            "Signature": sig,
            "Ticker": ticker,
            "Setup Type": setup_type,
            "Market Regime": market_regime,
            "Shares Bought": sh_bought,
            "Date Bought": date_b,
            "Buy Price (₹)": b_price,
            "Initial SL (₹)": sl_price,
            "Unit Risk (₹)": unit_risk,
            "Current / Sold Price (₹)": curr_price,
            "Gain / Loss (₹)": tot_return_inr,
            "Realized R": f"{realized_r:+.2f}R" if status == "CLOSED" else "0.00R",
            "Realized R Num": r_num,
            "Shares Sold": sh_sold,
            "Booked Value (₹)": booked_val,
            "Realised Gains (₹)": realized_pnl,
            "Shares Remaining": sh_rem,
            "Abs Return %": abs_return_pct,
            "Unrealised Value (₹)": unrealized_pnl,
            "Capital Invested (₹)": capital_invested,
            "Current Value (₹)": curr_val,
            "Date Sold": date_s,
            "raw_status": status,
        })

    total_portfolio_nav = cash_balance + open_current_val_total

    group_metrics = {}
    for r in processed_trade_rows:
        sig = r["Signature"]
        if sig not in group_metrics:
            group_metrics[sig] = {
                "total_capital": 0.0,
                "total_gain_loss": 0.0,
                "total_realized_gains": 0.0,
                "total_shares_rem": 0,
                "total_shares_sold": 0,
                "unit_risk": r["Unit Risk (₹)"],
                "rows_processed": 0,
            }
        group_metrics[sig]["total_capital"] += r["Capital Invested (₹)"]
        group_metrics[sig]["total_gain_loss"] += r["Gain / Loss (₹)"]
        group_metrics[sig]["total_realized_gains"] += r["Realised Gains (₹)"]
        group_metrics[sig]["total_shares_rem"] += r["Shares Remaining"]
        group_metrics[sig]["total_shares_sold"] += r["Shares Sold"]

    open_risk_total = 0.0

    for r in processed_trade_rows:
        sig = r["Signature"]
        gm = group_metrics[sig]
        tot_cap = gm["total_capital"]
        tot_gl = gm["total_gain_loss"]
        tot_rem = gm["total_shares_rem"]
        tot_sold = gm["total_shares_sold"]
        tot_risk_closed = max(0.0, tot_sold * gm["unit_risk"])
        setup_r_val = (gm["total_realized_gains"] / tot_risk_closed) if tot_risk_closed > 0 else 0.0

        r["Avg Ret %"] = (tot_gl / tot_cap * 100) if tot_cap > 0 else 0.0
        r["Total Ret (₹)"] = tot_gl
        r["Setup R"] = f"{setup_r_val:+.2f}R" if tot_sold > 0 else "0.00R"

        is_first_row = (gm["rows_processed"] == 0)
        gm["rows_processed"] += 1

        if is_first_row:
            if tot_rem == 0:
                if tot_gl > 0:
                    r["Status"] = "🔵 WIN"
                elif tot_gl < 0:
                    r["Status"] = "🔴 LOSS"
                else:
                    r["Status"] = "⚪ SCRATCH"
                r["Portfolio Risk %"] = None
            else:
                r["Status"] = "🟢 OPEN"
                if tot_sold > 0:
                    r["Portfolio Risk %"] = 0.0
                else:
                    lot_risk_inr = r["Shares Remaining"] * r["Unit Risk (₹)"]
                    r_pct = (lot_risk_inr / max(total_portfolio_nav, 1.0)) * 100
                    r["Portfolio Risk %"] = r_pct
                    open_risk_total += lot_risk_inr
        else:
            r["Status"] = "PARTIAL EXIT"
            r["Portfolio Risk %"] = None

    portfolio_heat_pct = (
        (open_risk_total / max(total_portfolio_nav, 1.0)) * 100
    )

    cash_pct = (cash_balance / max(total_portfolio_nav, 1.0)) * 100 if total_portfolio_nav > 0 else 0.0
    invested_pct = (open_current_val_total / max(total_portfolio_nav, 1.0)) * 100 if total_portfolio_nav > 0 else 0.0
    net_return_inr = total_portfolio_nav - starting_cap

    portfolio_net_return_pct = (
        (net_return_inr / starting_cap) * 100
        if starting_cap > 0
        else 0.0
    )

    bench_cash_allocated = starting_cap - open_invested_total
    bench_total_nav = bench_cash_allocated + bench_open_live_val_total + bench_realized_pnl_total

    bench_net_return_pct = (
        ((bench_total_nav - starting_cap) / starting_cap) * 100
        if starting_cap > 0
        else 0.0
    )
    alpha_pct = portfolio_net_return_pct - bench_net_return_pct
    alpha_inr = total_portfolio_nav - bench_total_nav

    # --- TOP METRICS BAR ---
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Starting Capital", f"₹{starting_cap:,.2f}", f"Cash: ₹{cash_balance:,.2f} ({cash_pct:.1f}%)")
    with c2:
        net_inr_sign = "+" if net_return_inr >= 0 else "-"
        st.metric("Portfolio NAV", f"₹{total_portfolio_nav:,.2f}", f"{net_inr_sign}₹{abs(net_return_inr):,.2f} ({portfolio_net_return_pct:+.2f}%) Net")
    with c3:
        st.metric("Open Invested (Cost)", f"₹{open_invested_total:,.2f}", f"Live: ₹{open_current_val_total:,.2f} ({invested_pct:.1f}%)")
    with c4:
        st.metric("Realized P&L", f"₹{realized_pnl_total:,.2f}", f"Unrealized: ₹{unrealized_pnl_total:,.2f}")
    with c5:
        heat_color = (
            "🟢 SAFE"
            if portfolio_heat_pct <= 5.0
            else "🟡 MODERATE" if portfolio_heat_pct <= 7.0 else "🔴 HIGH"
        )
        st.metric("Portfolio Heat %", f"{portfolio_heat_pct:.2f}%", heat_color)

    st.markdown("---")
    st.caption("🏆 **Nifty 500 Shadow Benchmark Comparison (Dollar-Weighted Opportunity Cost):**")
    ac1, ac2, ac3, ac4 = st.columns(4)
    with ac1:
        st.metric("Portfolio Net Return", f"{portfolio_net_return_pct:+.2f}%")
    with ac2:
        st.metric("Nifty 500 Shadow Return", f"{bench_net_return_pct:+.2f}%")
    with ac3:
        alpha_inr_sign = "+" if alpha_inr >= 0 else "-"
        st.metric("Alpha (Excess Return)", f"{alpha_pct:+.2f}%", f"{alpha_inr_sign}₹{abs(alpha_inr):,.2f}")
    with ac4:
        beat_pct = (
            (trades_beating_bench / max(evaluated_bench_trades, 1)) * 100
            if evaluated_bench_trades > 0
            else 0.0
        )
        st.metric("Beat Index Win Rate", f"{beat_pct:.1f}%")

    st.markdown("---")

    # Calculate overall win rate for email summary
    closed_for_winrate = [t for t in processed_trade_rows if "WIN" in str(t.get("Status", "")) or "LOSS" in str(t.get("Status", ""))]
    total_closed_cnt = len(closed_for_winrate)
    win_cnt = len([t for t in closed_for_winrate if t["Total Ret (₹)"] > 0])
    overall_wr = (win_cnt / total_closed_cnt * 100) if total_closed_cnt > 0 else 0.0

    # =========================================================================
    # 🕒 AUTOMATIC FRIDAY MARKET-CLOSE BACKUP TRIGGER
    # =========================================================================
    ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    current_iso_week = f"{ist_now.year}-W{ist_now.isocalendar()[1]}"
    last_sent_week = tb_data.get("config", {}).get("last_backup_week", "")

    if ist_now.weekday() == 4 and (ist_now.hour > 15 or (ist_now.hour == 15 and ist_now.minute >= 30)):
        if last_sent_week != current_iso_week and processed_trade_rows:
            df_backup_all = pd.DataFrame(processed_trade_rows)
            ok, _ = send_tradebook_backup_email(df_backup_all, tb_data, starting_cap, total_portfolio_nav, realized_pnl_total, overall_wr)
            if ok:
                st.session_state.tradebook["config"]["last_backup_week"] = current_iso_week
                save_tradebook(st.session_state.tradebook)
                st.toast("📧 Automatic Friday Tradebook Backup delivered to your email!", icon="🛡️")

    # Isolated @st.fragment for Action Bar, Month/Setup/Regime Filters, Table View <-> Chart View
    _render_tradebook_workspace_fragment(
        processed_trade_rows,
        tb_data,
        starting_cap,
        total_portfolio_nav,
        realized_pnl_total,
        overall_wr,
        breadth_history,
        n500_series,
        nifty_date_cache,
    )

    if processed_trade_rows:
        # =========================================================================
        # 📈 INSTITUTIONAL PERFORMANCE STUDIO & MULTI-YEAR MONTHLY ANALYTICS
        # =========================================================================
        st.markdown("---")
        st.subheader("📈 Institutional Performance Studio & Monthly Seasonality")
        st.caption("Monthly cumulative equity curve, multi-year performance matrix, and monthly execution breakdown.")

        all_closed_lots = [t for t in processed_trade_rows if t["Shares Sold"] > 0]

        if all_closed_lots:
            df_perf_raw = pd.DataFrame(all_closed_lots)
            df_perf_raw["Date_DT"] = pd.to_datetime(df_perf_raw["Date Sold"], errors="coerce")
            df_perf_raw = df_perf_raw.dropna(subset=["Date_DT"]).copy()

            bought_dt = pd.to_datetime(df_perf_raw["Date Bought"], errors="coerce")
            df_perf_raw["Holding_Days"] = (df_perf_raw["Date_DT"] - bought_dt).dt.days.fillna(1).clip(lower=1).astype(int)
            df_perf_raw["Year"] = df_perf_raw["Date_DT"].dt.year
            df_perf_raw["Month"] = df_perf_raw["Date_DT"].dt.month

            # --- SETUP-AWARE MONTHLY AGGREGATION ---
            def weighted_abs_return(group):
                cap = group["Capital Invested (₹)"]
                ret = group["Abs Return %"]
                if cap.sum() > 0:
                    return (ret * cap).sum() / cap.sum()
                return ret.mean()

            def weighted_r_multiple(group):
                risk_denom = (group["Shares Sold"] * group["Unit Risk (₹)"]).sum()
                if risk_denom > 0:
                    return group["Realised Gains (₹)"].sum() / risk_denom
                return group["Realized R Num"].mean()

            df_perf = df_perf_raw.groupby(["Signature", "Year", "Month"]).apply(lambda g: pd.Series({
                "Date_DT": g["Date_DT"].max(),
                "Realised Gains (₹)": g["Realised Gains (₹)"].sum(),
                "Abs Return %": weighted_abs_return(g),
                "Realized R Num": weighted_r_multiple(g),
                "Holding_Days": g["Holding_Days"].max(),
            })).reset_index().sort_values(by="Date_DT", ascending=True)

            # 1. Multi-Year Monthly P&L Matrix
            all_years = sorted(df_perf["Year"].unique().tolist(), reverse=True)
            month_abbrs = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

            matrix_data = []
            for y in all_years:
                row_dict = {"Year": str(y)}
                y_pnl_cum = 0.0
                for m_idx, m_name in enumerate(month_abbrs, 1):
                    subset = df_perf[(df_perf["Year"] == y) & (df_perf["Month"] == m_idx)]
                    if not subset.empty:
                        m_pnl = subset["Realised Gains (₹)"].sum()
                        m_ret_pct = (m_pnl / starting_cap) * 100
                        row_dict[m_name] = f"{m_ret_pct:+.2f}%"
                        y_pnl_cum += m_pnl
                    else:
                        row_dict[m_name] = "-"
                y_tot_pct = (y_pnl_cum / starting_cap) * 100
                row_dict["YTD Total"] = f"{y_tot_pct:+.2f}%"
                matrix_data.append(row_dict)

            seasonality_row = {"Year": "Historical Avg"}
            for m_idx, m_name in enumerate(month_abbrs, 1):
                m_pnls = []
                for y in all_years:
                    sub = df_perf[(df_perf["Year"] == y) & (df_perf["Month"] == m_idx)]
                    if not sub.empty:
                        m_pnls.append((sub["Realised Gains (₹)"].sum() / starting_cap) * 100)
                if m_pnls:
                    avg_m = sum(m_pnls) / len(m_pnls)
                    seasonality_row[m_name] = f"{avg_m:+.2f}%"
                else:
                    seasonality_row[m_name] = "-"
            seasonality_row["YTD Total"] = "-"
            matrix_data.append(seasonality_row)

            df_matrix = pd.DataFrame(matrix_data)
            st.markdown("#### 🗓️ Multi-Year Monthly Return Matrix (% of Capital)")
            st.dataframe(df_matrix, use_container_width=True, hide_index=True, column_config=get_left_aligned_column_config(df_matrix.columns))

            # 2. Clean Monthly Cumulative Equity Curve
            df_monthly_agg = df_perf.groupby(["Year", "Month"]).agg(
                Monthly_PnL=("Realised Gains (₹)", "sum"),
                Date_Key=("Date_DT", "max"),
            ).reset_index().sort_values("Date_Key")

            df_monthly_agg["Return_%"] = (df_monthly_agg["Monthly_PnL"] / starting_cap) * 100
            df_monthly_agg["Label"] = df_monthly_agg["Date_Key"].dt.strftime("%b %Y")

            x_labels = df_monthly_agg["Label"].tolist()
            cum_vals = list(df_monthly_agg["Return_%"].cumsum())

            fig_equity = go.Figure()

            fig_equity.add_trace(
                go.Scatter(
                    x=x_labels,
                    y=cum_vals,
                    mode="lines+markers",
                    name="Cumulative P&L %",
                    line=dict(color="#38bdf8", width=3),
                    marker=dict(size=8, color="#38bdf8"),
                    hovertemplate="<b>%{x}</b><br>Cumulative P&L: %{y:+.2f}%<extra></extra>",
                )
            )

            fig_equity.update_layout(
                title="<b>Monthly Cumulative P&L % Growth Curve</b>",
                template="plotly_dark",
                height=320,
                showlegend=False,
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis=dict(showgrid=True, gridcolor="#1e293b"),
                yaxis=dict(showgrid=True, gridcolor="#1e293b", ticksuffix="%"),
            )
            fig_equity.add_hline(y=0, line_dash="solid", line_color="#64748b", opacity=0.8)

            st.plotly_chart(fig_equity, use_container_width=True)

            # 3. Monthly Risk & Execution Tracker Matrix
            c_header, c_filter = st.columns([4, 1])
            with c_header:
                st.markdown("#### 🎯 Monthly Execution & Risk-Reward Breakdown")

            available_years_exec = sorted(df_perf["Year"].dropna().astype(int).unique().tolist(), reverse=True)
            with c_filter:
                selected_exec_year = st.selectbox("Select Year", options=available_years_exec, label_visibility="collapsed", key="exec_filter_year")

            df_perf_filtered = df_perf[df_perf["Year"] == selected_exec_year]

            monthly_groups = list(df_perf_filtered.groupby(["Year", "Month"]))
            monthly_groups.sort(key=lambda x: (x[0][0], x[0][1]), reverse=True)

            tracker_rows = []
            m_trades_list = []
            m_total_r_list = []
            m_rrr_list = []
            m_win_pct_list = []
            m_avg_gain_list = []
            m_avg_loss_list = []
            m_max_gain_list = []
            m_max_loss_list = []
            m_days_gain_list = []
            m_days_loss_list = []

            for (y, m), group in monthly_groups:
                m_label = group["Date_DT"].iloc[0].strftime("%b %Y")
                trades_cnt = len(group)
                tot_r = group["Realized R Num"].sum()

                wins = group[group["Realised Gains (₹)"] > 0]
                losses = group[group["Realised Gains (₹)"] <= 0]
                win_pct = (len(wins) / trades_cnt) * 100 if trades_cnt > 0 else 0.0

                avg_gain = wins["Abs Return %"].mean() if not wins.empty else 0.0
                avg_loss = abs(losses["Abs Return %"].mean()) if not losses.empty else 0.0
                rrr = (avg_gain / avg_loss) if avg_loss > 0 else avg_gain

                biggest_gain = group["Abs Return %"].max()
                biggest_loss = group["Abs Return %"].min()

                avg_days_win = wins["Holding_Days"].mean() if not wins.empty else 0.0
                avg_days_loss = losses["Holding_Days"].mean() if not losses.empty else 0.0

                m_trades_list.append(trades_cnt)
                m_total_r_list.append(tot_r)
                m_rrr_list.append(rrr)
                m_win_pct_list.append(win_pct)
                m_avg_gain_list.append(avg_gain)
                m_avg_loss_list.append(avg_loss)
                m_max_gain_list.append(biggest_gain)
                m_max_loss_list.append(biggest_loss)
                m_days_gain_list.append(avg_days_win)
                m_days_loss_list.append(avg_days_loss)

                tracker_rows.append({
                    "Month": m_label,
                    "Trades": str(trades_cnt),
                    "Total R": f"{tot_r:+.2f}R",
                    "RRR (Payoff)": f"{rrr:.2f}x",
                    "Win %": f"{win_pct:.1f}%",
                    "Avg Gain %": f"+{avg_gain:.2f}%",
                    "Avg Loss %": f"-{avg_loss:.2f}%",
                    "Biggest Gain": f"{biggest_gain:+.2f}%",
                    "Biggest Loss": f"{biggest_loss:+.2f}%",
                    "Avg Days Gain": f"{avg_days_win:.1f}d",
                    "Avg Days Loss": f"{avg_days_loss:.1f}d",
                })

            avg_trades = np.mean(m_trades_list) if m_trades_list else 0.0
            avg_tot_r = np.mean(m_total_r_list) if m_total_r_list else 0.0
            avg_rrr = np.mean(m_rrr_list) if m_rrr_list else 0.0
            avg_win_pct_m = np.mean(m_win_pct_list) if m_win_pct_list else 0.0
            avg_gain_m = np.mean(m_avg_gain_list) if m_avg_gain_list else 0.0
            avg_loss_m = np.mean(m_avg_loss_list) if m_avg_loss_list else 0.0
            avg_max_gain = np.mean(m_max_gain_list) if m_max_gain_list else 0.0
            avg_max_loss = np.mean(m_max_loss_list) if m_max_loss_list else 0.0
            avg_days_gain_m = np.mean(m_days_gain_list) if m_days_gain_list else 0.0
            avg_days_loss_m = np.mean(m_days_loss_list) if m_days_loss_list else 0.0

            tracker_rows.append({
                "Month": "Average",
                "Trades": f"{avg_trades:.1f}",
                "Total R": f"{avg_tot_r:+.2f}R",
                "RRR (Payoff)": f"{avg_rrr:.2f}x",
                "Win %": f"{avg_win_pct_m:.1f}%",
                "Avg Gain %": f"+{avg_gain_m:.2f}%",
                "Avg Loss %": f"-{avg_loss_m:.2f}%",
                "Biggest Gain": f"{avg_max_gain:+.2f}%",
                "Biggest Loss": f"{avg_max_loss:+.2f}%",
                "Avg Days Gain": f"{avg_days_gain_m:.1f}d",
                "Avg Days Loss": f"{avg_days_loss_m:.1f}d",
            })

            df_monthly_tracker = pd.DataFrame(tracker_rows)
            st.dataframe(df_monthly_tracker, use_container_width=True, hide_index=True, column_config=get_left_aligned_column_config(df_monthly_tracker.columns))

        # --- INSTITUTIONAL PERFORMANCE ANALYTICS SUMMARY (SETUP-AWARE) ---
        st.markdown("---")
        st.subheader("📊 Performance Analytics & Risk Metrics")

        # 1. Aggregate unique parent setups across both open and closed lots
        setup_dict = {}
        for r in processed_trade_rows:
            sig = r["Signature"]
            if sig not in setup_dict:
                gm = group_metrics[sig]
                tot_sold = gm["total_shares_sold"]
                tot_cap = gm["total_capital"]
                tot_gl = gm["total_gain_loss"]
                tot_realized = gm["total_realized_gains"]
                unit_risk = gm["unit_risk"]
                tot_risk_closed = tot_sold * unit_risk
                setup_r = (tot_realized / tot_risk_closed) if tot_risk_closed > 0 else 0.0
                setup_ret_pct = (tot_gl / tot_cap * 100.0) if tot_cap > 0 else 0.0

                setup_dict[sig] = {
                    "ticker": r["Ticker"],
                    "date_bought": r["Date Bought"],
                    "date_sold": r["Date Sold"],
                    "Setup Type": r.get("Setup Type", "Untagged"),
                    "Market Regime": r.get("Market Regime", "Untagged"),
                    "total_ret_inr": tot_gl,
                    "total_cap": tot_cap,
                    "setup_ret_pct": setup_ret_pct,
                    "setup_r": setup_r,
                    "shares_rem": gm["total_shares_rem"],
                    "shares_sold": tot_sold,
                    "realized_gains": tot_realized,
                    "is_open": gm["total_shares_rem"] > 0,
                    "is_win": (tot_gl > 0) or (tot_realized > 0),
                }

        # Sort all setups chronologically by entry date (most recent first)
        all_setups_chronological = sorted(
            setup_dict.values(),
            key=lambda x: (x.get("date_bought", "1900-01-01"), x.get("date_sold", "1900-01-01")),
            reverse=True,
        )

        # 2. Evaluate Completed / Tested Setups for Win Rate & Payoff
        evaluated_setups = [
            s for s in all_setups_chronological
            if (not s["is_open"]) or (s["shares_sold"] > 0)
        ]

        total_evaluated = len(evaluated_setups)
        unique_setups = len(setup_dict)
        active_setups = len([s for s in setup_dict.values() if s["is_open"]])

        if total_evaluated > 0:
            wins = [s for s in evaluated_setups if s["total_ret_inr"] > 0 or s["realized_gains"] > 0]
            losses = [s for s in evaluated_setups if s["total_ret_inr"] <= 0 and s["realized_gains"] <= 0 and not s["is_open"]]

            win_count = len(wins)
            loss_count = len(losses)
            eval_total = max(1, win_count + loss_count)

            # Key Calculations
            win_rate = (win_count / eval_total) * 100
            win_rate_dec = win_count / eval_total
            loss_rate_dec = loss_count / eval_total

            avg_win_inr = sum(s["total_ret_inr"] for s in wins) / win_count if win_count > 0 else 0.0
            avg_loss_inr = abs(sum(s["total_ret_inr"] for s in losses)) / loss_count if loss_count > 0 else 0.0

            avg_win_pct = (sum((s["total_ret_inr"] / s["total_cap"] * 100) for s in wins if s["total_cap"] > 0) / win_count) if win_count > 0 else 0.0
            avg_loss_pct = abs(sum((s["total_ret_inr"] / s["total_cap"] * 100) for s in losses if s["total_cap"] > 0) / loss_count) if loss_count > 0 else 0.0

            rr_monetary = avg_win_inr / avg_loss_inr if avg_loss_inr > 0 else avg_win_inr
            rr_ratio = avg_win_pct / avg_loss_pct if avg_loss_pct > 0 else avg_win_pct

            # The Expectancy Engine
            expectancy_inr = (win_rate_dec * avg_win_inr) - (loss_rate_dec * avg_loss_inr)

            # 3. Setup-Aware Progressive Exposure Streak
            streak_count = 0
            last_outcome = None

            for s in all_setups_chronological:
                is_working = (s["total_ret_inr"] > 0) or (s["realized_gains"] > 0)
                is_failed = (s["total_ret_inr"] <= 0) and (not s["is_open"])

                if not is_working and not is_failed:
                    continue

                if last_outcome is None:
                    last_outcome = is_working
                    streak_count = 1
                elif last_outcome == is_working:
                    streak_count += 1
                else:
                    break

            if last_outcome is None:
                streak_label = "⚪ Untested (New Positions)"
            elif last_outcome:
                streak_label = f"🟢 {streak_count} Working Setups"
                if streak_count >= 2:
                    streak_label += " (🚀 Full Size Permitted)"
            else:
                streak_label = f"🔴 {streak_count} Losses"
                if streak_count >= 3:
                    streak_label += " (⚠️ Cut Size 50%)"

            # Calculate average holding days for completed portions
            closed_lots = [t for t in processed_trade_rows if t["raw_status"] == "CLOSED"]

            def calc_days(t):
                try:
                    d1 = datetime.strptime(t["Date Bought"], "%Y-%m-%d")
                    d2 = datetime.strptime(t["Date Sold"], "%Y-%m-%d")
                    return max(1, (d2 - d1).days)
                except Exception:
                    return 1

            win_lots = [t for t in closed_lots if t["Gain / Loss (₹)"] > 0]
            loss_lots = [t for t in closed_lots if t["Gain / Loss (₹)"] <= 0]

            avg_days_win = sum(calc_days(t) for t in win_lots) / len(win_lots) if win_lots else 0
            avg_days_loss = sum(calc_days(t) for t in loss_lots) / len(loss_lots) if loss_lots else 0

        else:
            win_count, loss_count, win_rate = 0, 0, 0.0
            avg_win_inr, avg_loss_inr, avg_win_pct, avg_loss_pct = 0.0, 0.0, 0.0, 0.0
            rr_monetary, rr_ratio, avg_days_win, avg_days_loss = 0.0, 0.0, 0, 0
            expectancy_inr = 0.0
            streak_label = "⚪ No Closed Trades"

        # --- TOP METRIC CARDS ---
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1: st.metric("Total Setups Logged", f"{unique_setups}", f"Live / Active: {active_setups}")
        with k2: st.metric("Win Rate %", f"{win_rate:.1f}%", f"{win_count}W / {loss_count}L")
        with k3: st.metric("Avg Win (₹ / %)", f"₹{avg_win_inr:,.0f}", f"+{avg_win_pct:.2f}%")
        with k4: st.metric("Avg Loss (₹ / %)", f"-₹{avg_loss_inr:,.0f}", f"-{avg_loss_pct:.2f}%")
        with k5: st.metric("Payoff Ratio (R:R)", f"{rr_ratio:.2f}x", f"Monetary: {rr_monetary:.2f}x")

        k6, k7, k8, k9 = st.columns(4)
        with k6: st.metric("Avg Days Held (Winners)", f"{avg_days_win:.1f} Days")
        with k7: st.metric("Avg Days Held (Losers)", f"{avg_days_loss:.1f} Days")
        with k8:
            exp_sign = "+" if expectancy_inr > 0 else "-" if expectancy_inr < 0 else ""
            st.metric("Expectancy (Per Setup)", f"{exp_sign}₹{abs(expectancy_inr):,.0f}", f"Edge: {'🟢 Positive' if expectancy_inr > 0 else '🔴 Negative' if expectancy_inr < 0 else '⚪ Neutral'}")
        with k9: st.metric("Progressive Exposure Streak", streak_label)

        # =========================================================================
        # 🎯 EDGE DISCOVERY: EXPECTANCY BY SETUP TYPE & MARKET REGIME
        # =========================================================================
        st.markdown("---")
        st.subheader("🎯 Edge Discovery: Expectancy by Setup Type & Market Regime")
        st.caption(
            "Measures true R-Expectancy `((Win% × Avg Win R) − (Loss% × Avg Loss R))` per parent setup "
            "so you can double down on winning buckets and cut negative-expectancy regime/setup combinations."
        )

        if total_evaluated == 0:
            st.info("Close or partially book at least one trade to populate the Setup × Market Regime Expectancy Matrix.")
        else:
            untagged_cnt = sum(
                1 for s in evaluated_setups
                if s["Setup Type"] == "Untagged" or s["Market Regime"] == "Untagged"
            )
            if untagged_cnt > 0:
                st.caption(
                    f"💡 **{untagged_cnt} of {total_evaluated}** completed setup(s) are still `Untagged`. "
                    "Select any row above and click **👁️ Review** to tag Setup Type & Market Regime rapidly with Prev/Next navigation."
                )

            etab_setup, etab_regime, etab_matrix = st.tabs([
                "📐 By Setup Type",
                "🌦️ By Market Regime",
                "🔀 Setup × Regime Matrix",
            ])

            with etab_setup:
                df_exp_setup = _compute_expectancy_table(evaluated_setups, ["Setup Type"])
                cfg_s = get_left_aligned_column_config(df_exp_setup.columns)
                cfg_s["Setup Type"] = st.column_config.Column("Setup Type", alignment="left", width=230)
                st.dataframe(df_exp_setup, use_container_width=True, hide_index=True, column_config=cfg_s)

            with etab_regime:
                df_exp_regime = _compute_expectancy_table(evaluated_setups, ["Market Regime"])
                cfg_r = get_left_aligned_column_config(df_exp_regime.columns)
                cfg_r["Market Regime"] = st.column_config.Column("Market Regime", alignment="left", width=240)
                st.dataframe(df_exp_regime, use_container_width=True, hide_index=True, column_config=cfg_r)

            with etab_matrix:
                df_exp_matrix = _compute_expectancy_table(evaluated_setups, ["Market Regime", "Setup Type"])
                cfg_m = get_left_aligned_column_config(df_exp_matrix.columns)
                cfg_m["Market Regime"] = st.column_config.Column("Market Regime", alignment="left", width=220)
                cfg_m["Setup Type"] = st.column_config.Column("Setup Type", alignment="left", width=215)
                st.dataframe(df_exp_matrix, use_container_width=True, hide_index=True, column_config=cfg_m)

        # --- TRADING PERFORMANCE VISUAL CALENDAR ---
        st.markdown("---")
        st.subheader("📅 Trading Performance Calendar")

        if len(all_closed_lots) == 0:
            st.info("No closed trades available to generate the Trading Calendar yet.")
        else:
            df_closed_cal = pd.DataFrame(all_closed_lots)
            df_closed_cal["Date_DT"] = pd.to_datetime(df_closed_cal["Date Sold"], errors="coerce")
            df_closed_cal = df_closed_cal.dropna(subset=["Date_DT"]).sort_values(by="Date_DT", ascending=True)

            df_closed_cal["Month_Year"] = df_closed_cal["Date_DT"].dt.strftime("%b %Y")
            months = df_closed_cal["Month_Year"].unique().tolist()
            months.reverse()

            cal_col1, cal_col2 = st.columns([1, 3])
            with cal_col1:
                selected_month_str = st.selectbox("Select Month to Display", months, label_visibility="collapsed")

            selected_dt = datetime.strptime(selected_month_str, "%b %Y")
            target_year, target_month = selected_dt.year, selected_dt.month

            month_data = df_closed_cal[(df_closed_cal["Date_DT"].dt.year == target_year) & (df_closed_cal["Date_DT"].dt.month == target_month)]
            monthly_pnl = month_data["Realised Gains (₹)"].sum()
            monthly_trades = month_data["Ticker"].count()

            monthly_color_hex = "#63BE7B" if monthly_pnl > 0 else "#F8696B" if monthly_pnl < 0 else "#A0A5B5"

            with cal_col2:
                st.markdown(f"<div style='text-align: right; padding-top: 5px; color: #A0A5B5; font-size: 14px;'>Monthly P&L: <span style='color: {monthly_color_hex}; font-weight: bold;'>{format_currency_cal(monthly_pnl)}</span> ({monthly_trades} {'trade' if monthly_trades == 1 else 'trades'})</div>", unsafe_allow_html=True)

            cal = calendar.Calendar(firstweekday=6)
            month_days = cal.monthdatescalendar(target_year, target_month)

            daily_pnl = df_closed_cal.groupby(df_closed_cal["Date_DT"].dt.date).agg(
                pnl=("Realised Gains (₹)", "sum"),
                trades=("Ticker", "count"),
            ).to_dict("index")

            html = "<style>"
            html += ".cal-wrapper { overflow-x: auto; margin-top: 10px; padding-bottom: 10px; }"
            html += ".cal-container { width: 100%; border-collapse: separate; border-spacing: 8px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; min-width: 800px; }"
            html += ".cal-header th { text-align: center; padding: 5px; font-weight: 600; color: #A0A5B5; font-size: 13px; text-transform: uppercase; }"
            html += ".cal-cell { background-color: #1E222D; border: 1px solid #2B2F3E; border-radius: 6px; padding: 10px; width: 12.5%; height: 95px; vertical-align: top; box-shadow: 0 2px 4px rgba(0,0,0,0.1);}"
            html += ".cal-cell-empty { background-color: transparent; border: none; box-shadow: none; }"
            html += ".cal-date { text-align: right; font-size: 13px; color: #A0A5B5; margin-bottom: 2px; font-weight: 600;}"
            html += ".cal-pnl { font-size: 16px; font-weight: 700; text-align: left; margin-top: 10px;}"
            html += ".cal-pnl.green { color: #63BE7B; }"
            html += ".cal-pnl.red { color: #F8696B; }"
            html += ".cal-pnl.zero { color: #7B8191; }"
            html += ".cal-trades { font-size: 12px; color: #A0A5B5; text-align: left; margin-top: 4px; }"
            html += ".cal-week-total { background-color: #262A38; border: 1px solid #363B4E; }"
            html += ".cal-week-label { text-align: center; font-size: 12px; color: #A0A5B5; margin-bottom: 2px; font-weight: 600; text-transform: uppercase;}"
            html += ".cal-week-pnl { text-align: center; font-size: 16px; font-weight: 700; margin-top: 10px; }"
            html += ".cal-week-trades { text-align: center; font-size: 12px; color: #A0A5B5; margin-top: 4px; }"
            html += "</style>"
            html += "<div class='cal-wrapper'><table class='cal-container'>"
            html += "<tr class='cal-header'><th>Sun</th><th>Mon</th><th>Tue</th><th>Wed</th><th>Thu</th><th>Fri</th><th>Sat</th><th>Week Total</th></tr>"

            week_num = 1
            for week in month_days:
                html += "<tr>"
                week_pnl = 0
                week_trades = 0
                for day in week:
                    if day.month != target_month:
                        html += "<td class='cal-cell cal-cell-empty'></td>"
                    else:
                        day_data = daily_pnl.get(day, {"pnl": 0, "trades": 0})
                        pnl = day_data["pnl"]
                        trades = day_data["trades"]
                        week_pnl += pnl
                        week_trades += trades

                        pnl_class = "green" if pnl > 0 else "red" if pnl < 0 else "zero"
                        pnl_str = format_currency_cal(pnl)
                        trade_str = f"{trades} trades" if trades != 1 else "1 trade"

                        html += f"<td class='cal-cell'><div class='cal-date'>{day.day}</div><div class='cal-pnl {pnl_class}'>{pnl_str}</div><div class='cal-trades'>{trade_str}</div></td>"

                wpnl_class = "green" if week_pnl > 0 else "red" if week_pnl < 0 else "zero"
                wpnl_str = format_currency_cal(week_pnl)
                wtrade_str = f"{week_trades} trades" if week_trades != 1 else "1 trade"

                html += f"<td class='cal-cell cal-week-total'><div class='cal-week-label'>Week {week_num}</div><div class='cal-week-pnl {wpnl_class}'>{wpnl_str}</div><div class='cal-week-trades'>{wtrade_str}</div></td>"
                html += "</tr>"
                week_num += 1

            html += "</table></div>"
            st.markdown(html, unsafe_allow_html=True)
