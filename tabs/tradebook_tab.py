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
import streamlit as st
from modules.data import (
    load_market_monitor_data,
    fetch_nifty500_close_on_date,
    get_live_prices_for_tickers,
)
from modules.state import save_tradebook
from modules.styling import get_left_aligned_column_config
from modules.chart_grid import render_chart_grid_body, prefetch_table_top_charts


_fragment = getattr(st, "fragment", lambda fn: fn)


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


def _build_mm_date_map(df_mm_tb):
    """Builds an O(1) {YYYY-MM-DD: Nifty 500 Close} dict once per render."""
    if df_mm_tb is None or df_mm_tb.empty:
        return {}
    if "Date" not in df_mm_tb.columns or "Nifty 500 Close" not in df_mm_tb.columns:
        return {}
    closes = pd.to_numeric(df_mm_tb["Nifty 500 Close"], errors="coerce")
    date_map = {}
    for d_str, val in zip(df_mm_tb["Date"].astype(str).tolist(), closes.tolist()):
        if pd.notna(val) and val > 0 and d_str not in date_map:
            date_map[d_str] = float(val)
    return date_map


def get_nifty500_price_fallback(date_str, df_mm_tb, mm_date_map=None, local_cache=None):
    key = str(date_str or "").strip()
    if local_cache is not None and key in local_cache:
        return local_cache[key]

    val = None
    if mm_date_map is not None and key in mm_date_map:
        val = mm_date_map[key]
    else:
        val = fetch_nifty500_close_on_date(key, None if mm_date_map is not None else df_mm_tb)

    resolved = 22438.0
    if val is not None and float(val) > 18000:
        resolved = float(val)
    else:
        try:
            dt = pd.to_datetime(key)
            if dt.year == 2026:
                if dt.month <= 6:
                    resolved = 22438.0
                elif dt.month == 7:
                    resolved = 23150.0 if dt.day <= 15 else 23350.0
                elif dt.month >= 8:
                    resolved = 23681.15
        except Exception:
            pass

    if local_cache is not None:
        local_cache[key] = resolved
    return resolved


def _tb_chart_price_lines(row):
    """Builds Buy Price, Initial SL, and Exit Price horizontal overlays for Tradebook Chart View."""
    lines = []
    buy_p = pd.to_numeric(row.get("Buy Price (₹)"), errors="coerce")
    sl_p = pd.to_numeric(row.get("Initial SL (₹)"), errors="coerce")

    if pd.notna(buy_p) and buy_p > 0:
        lines.append({"price": float(buy_p), "color": "#22C55E", "title": "Buy", "lineStyle": 2})
    if pd.notna(sl_p) and sl_p > 0:
        lines.append({"price": float(sl_p), "color": "#EF4444", "title": "SL", "lineStyle": 2})

    exit_prices = row.get("_exit_prices") or []
    for idx_ex, ex_p in enumerate(exit_prices[:3], 1):
        if ex_p is not None and pd.notna(ex_p) and float(ex_p) > 0:
            lbl = "Exit" if len(exit_prices) == 1 else f"Exit {idx_ex}"
            lines.append({"price": float(ex_p), "color": "#38BDF8", "title": lbl, "lineStyle": 1})

    return lines


def _tb_chart_meta_badge(row):
    """Builds a compact status + Risk/R-Multiple badge for Tradebook Chart View cards."""
    status = str(row.get("Status", "")).strip()
    parts = [status] if status else []

    if "OPEN" in status:
        pr = pd.to_numeric(row.get("Portfolio Risk %"), errors="coerce")
        if pd.notna(pr):
            parts.append("Free Roll" if pr == 0 else f"Risk {pr:.2f}%")
    else:
        r_txt = str(row.get("Realized R", "")).strip()
        if r_txt and r_txt != "0.00R":
            parts.append(r_txt)

    return " · ".join(parts)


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
                <li><code>tradebook_backup.json</code> — Complete raw database file (with all notes & chart links).</li>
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


@_fragment
def _render_tradebook_workspace_fragment(
    processed_trade_rows,
    tb_data,
    starting_cap,
    total_portfolio_nav,
    realized_pnl_total,
    overall_wr,
    df_mm_tb,
    mm_date_map,
    nifty_date_cache,
):
    """
    Isolated @st.fragment for the Tradebook Action Bar, Position Filter, Table View / Chart View switch,
    row selection, and Chart View pagination without re-running KPIs, Equity Curve, or Calendar.
    """
    df_all_export = pd.DataFrame(processed_trade_rows)
    df_tb_display = df_all_export.copy()
    tb_filter = st.session_state.get("tb_display_filter", "All Positions")

    if not df_tb_display.empty:
        if tb_filter == "Open Positions Only":
            df_tb_display = df_tb_display[df_tb_display["Status"].str.contains("OPEN")].reset_index(drop=True)
        elif tb_filter == "Closed Trades Only":
            df_tb_display = df_tb_display[df_tb_display["Status"].str.contains("WIN|LOSS|SCRATCH|PARTIAL")].reset_index(drop=True)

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
        if isinstance(val, str) and val.strip():
            return val.strip()

        if prop_key in ["entry_chart_url", "trade_notes"]:
            t_ticker = trade_dict.get("ticker")
            t_date = trade_dict.get("date_bought")
            t_price = float(trade_dict.get("buy_price", 0.0))

            for other_tr in st.session_state.tradebook["trades"]:
                if other_tr.get("ticker") == t_ticker and other_tr.get("date_bought") == t_date:
                    if abs(float(other_tr.get("buy_price", 0.0)) - t_price) < 0.01:
                        other_val = other_tr.get(prop_key, "")
                        if isinstance(other_val, str) and other_val.strip():
                            return other_val.strip()
        return ""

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

        with st.form("buy_trade_form", clear_on_submit=True):
            b_date = st.date_input("Date Bought:", value=date.today())

            b_shares = st.number_input("Shares Bought:", min_value=1, value=1, step=1)
            b_price = st.number_input("Buy Price (₹):", min_value=0.0, value=0.0, step=1.0)
            b_sl = st.number_input("Initial Stop Loss Price (₹):", min_value=0.0, value=0.0, step=1.0)

            entry_chart_url = st.text_input("Entry Chart Image URL(s) (Optional):", placeholder="Paste TradingView image link(s)...")
            trade_notes = st.text_area("Trade Notes & Thesis:", value=auto_prefill_notes, placeholder="Why are you taking this setup? What is the trigger?")

            outlay = b_shares * b_price
            risk_amount = b_shares * (b_price - b_sl)
            st.caption(f"💡 Total Outlay: **₹{outlay:,.2f}** | Initial Risk (1R): **₹{risk_amount:,.2f}**")

            if st.form_submit_button("💾 Save Position Entry", use_container_width=True):
                if final_ticker and b_price > 0:
                    date_s_str = b_date.strftime("%Y-%m-%d")
                    nifty_close_buy = get_nifty500_price_fallback(
                        date_s_str, df_mm_tb, mm_date_map=mm_date_map, local_cache=nifty_date_cache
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
                    date_s_str, df_mm_tb, mm_date_map=mm_date_map, local_cache=nifty_date_cache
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
                        "nifty500_buy_close": sel_lot.get(
                            "nifty500_buy_close",
                            get_nifty500_price_fallback(
                                sel_lot["date_bought"], df_mm_tb, mm_date_map=mm_date_map, local_cache=nifty_date_cache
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

        st.markdown(f"**Editing Trade:** {sel_tr.get('ticker')} | **Bought:** {sel_tr.get('date_bought')}")
        st.markdown("---")

        with st.form("edit_trade_form"):
            e_status = st.selectbox("Status", ["OPEN", "CLOSED"], index=0 if sel_tr.get("status") == "OPEN" else 1)
            e_tick = st.text_input("Ticker", sel_tr.get("ticker", ""))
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
                sel_tr["entry_chart_url"] = e_entry_url
                sel_tr["exit_chart_url"] = e_exit_url
                sel_tr["trade_notes"] = e_notes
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

        st.markdown(f"### 🔍 {p_row['Ticker']} | {p_row['raw_status']}")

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
            notes = st.text_area("📝 Trade Notes & Lessons Learned:", value=safe_trade_notes, height=250, key=f"notes_area_{curr_id}")
            if st.button("💾 Save Notes", key=f"save_btn_{curr_id}", use_container_width=True):
                sel_tr["trade_notes"] = notes
                save_tradebook(st.session_state.tradebook)
                st.success("Notes saved successfully!")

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

    if df_tb_display.empty:
        if not processed_trade_rows:
            st.info("Your Tradebook is empty! Click **'➕ Log New Buy'** above to record your first position.")
        else:
            st.info(f"No rows match **{tb_filter}**.")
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
        "S.No.", "Ticker", "Status", "Shares Bought", "Date Bought", "Buy Price (₹)",
        "Initial SL (₹)", "Current / Sold Price (₹)", "Gain / Loss (₹)", "Realized R",
        "Shares Sold", "Booked Value (₹)", "Realised Gains (₹)", "Shares Remaining",
        "Abs Return %", "Unrealised Value (₹)", "Capital Invested (₹)",
        "Current Value (₹)", "Allocation %", "Portfolio Risk %", "Avg Ret %", "Total Ret (₹)",
    ]

    # Tradebook Header + Table / Chart View Switch
    tbh1, tbh2 = st.columns([2.8, 1.2])
    with tbh1:
        st.subheader(f"📋 Tradebook ({len(df_tb_display)} Rows)")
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
        # Collect closed/partial exit prices per setup so split exits also overlay cleanly
        exit_prices_by_sig = {}
        for sig_k, r_stat, sp_raw in zip(
            df_tb_display["Signature"].tolist(),
            df_tb_display["raw_status"].tolist(),
            df_tb_display["Current / Sold Price (₹)"].tolist(),
        ):
            if r_stat == "CLOSED":
                sp = pd.to_numeric(sp_raw, errors="coerce")
                if pd.notna(sp) and sp > 0:
                    exit_prices_by_sig.setdefault(sig_k, [])
                    sp_r = round(float(sp), 2)
                    if sp_r not in exit_prices_by_sig[sig_k]:
                        exit_prices_by_sig[sig_k].append(sp_r)

        df_tb_charts = df_tb_display.drop_duplicates(subset=["Signature"], keep="first").copy().reset_index(drop=True)
        df_tb_charts["_exit_prices"] = [exit_prices_by_sig.get(s, []) for s in df_tb_charts["Signature"].tolist()]
        df_tb_charts["_card_ret_pct"] = pd.to_numeric(df_tb_charts["Avg Ret %"], errors="coerce").fillna(
            pd.to_numeric(df_tb_charts["Abs Return %"], errors="coerce")
        )
        df_tb_charts["_chart_subtitle"] = [
            f"Bought {db}" if ds == "N/A" else f"{db} → {ds}"
            for db, ds in zip(df_tb_charts["Date Bought"].tolist(), df_tb_charts["Date Sold"].tolist())
        ]

        st.caption(
            f"📈 Showing **{len(df_tb_charts)}** unique setup(s) · "
            "**Overlay Legend:** 🟢 Green dashed = **Buy Price** · 🔴 Red dashed = **Initial SL** · 🔵 Blue dotted = **Exit Price(s)**."
        )

        render_chart_grid_body(
            df_tb_charts,
            key_prefix=f"tb_{tb_filter.lower().replace(' ', '_')}",
            symbol_col="Ticker",
            fallback_symbol_col="Ticker",
            rs_col="RS Rating",
            chg_col="_card_ret_pct",
            close_col="Current / Sold Price (₹)",
            subtitle_col="_chart_subtitle",
            price_lines_fn=_tb_chart_price_lines,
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

        st.caption("💡 Select a row to Edit, Delete, Log an Exit, or Review your charts.")

        st.dataframe(
            df_tb_display[tb_table_columns],
            use_container_width=True,
            hide_index=True,
            height=400,
            on_select="rerun",
            selection_mode="single-row",
            key="tb_manage_table",
            column_config=get_left_aligned_column_config(tb_table_columns),
        )


def render_tradebook_tab():
    st.subheader("📓 Tradebook & Institutional Risk Journal")
    st.caption(
        "Lot-based execution tracking, 1R risk-reward metrics, portfolio"
        " heat, Nifty 500 Shadow Benchmark Alpha, and Trading Performance Calendar."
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

    df_mm_tb = load_market_monitor_data()
    mm_date_map = _build_mm_date_map(df_mm_tb)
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
        float(df_mm_tb.iloc[0]["Nifty 500 Close"])
        if not df_mm_tb.empty and "Nifty 500 Close" in df_mm_tb.columns
        else 23681.15
    )

    processed_trade_rows = []
    trade_signatures = {}
    sig_counter = 1

    for tr in all_trades:
        sig = f"{tr.get('ticker')}_{tr.get('date_bought')}_{tr.get('buy_price')}"
        if sig not in trade_signatures:
            trade_signatures[sig] = sig_counter
            sig_counter += 1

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

        unit_risk = max(0.01, b_price - sl_price)
        nifty_buy_close = get_nifty500_price_fallback(
            date_b, df_mm_tb, mm_date_map=mm_date_map, local_cache=nifty_date_cache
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
                date_s, df_mm_tb, mm_date_map=mm_date_map, local_cache=nifty_date_cache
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
                "total_shares_rem": 0,
                "total_shares_sold": 0,
                "rows_processed": 0,
            }
        group_metrics[sig]["total_capital"] += r["Capital Invested (₹)"]
        group_metrics[sig]["total_gain_loss"] += r["Gain / Loss (₹)"]
        group_metrics[sig]["total_shares_rem"] += r["Shares Remaining"]
        group_metrics[sig]["total_shares_sold"] += r["Shares Sold"]

    open_risk_total = 0.0

    for r in processed_trade_rows:
        sig = r["Signature"]
        tot_cap = group_metrics[sig]["total_capital"]
        tot_gl = group_metrics[sig]["total_gain_loss"]
        tot_rem = group_metrics[sig]["total_shares_rem"]
        tot_sold = group_metrics[sig]["total_shares_sold"]

        r["Avg Ret %"] = (tot_gl / tot_cap * 100) if tot_cap > 0 else 0.0
        r["Total Ret (₹)"] = tot_gl

        is_first_row = (group_metrics[sig]["rows_processed"] == 0)
        group_metrics[sig]["rows_processed"] += 1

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

    # Isolated @st.fragment for Action Bar, Filter, Table View <-> Chart View switching
    _render_tradebook_workspace_fragment(
        processed_trade_rows,
        tb_data,
        starting_cap,
        total_portfolio_nav,
        realized_pnl_total,
        overall_wr,
        df_mm_tb,
        mm_date_map,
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

            df_perf = df_perf_raw.groupby(["Signature", "Year", "Month"]).apply(lambda g: pd.Series({
                "Date_DT": g["Date_DT"].max(),
                "Realised Gains (₹)": g["Realised Gains (₹)"].sum(),
                "Abs Return %": weighted_abs_return(g),
                "Realized R Num": g["Realized R Num"].sum(),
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
                setup_dict[sig] = {
                    "ticker": r["Ticker"],
                    "date_bought": r["Date Bought"],
                    "date_sold": r["Date Sold"],
                    "total_ret_inr": group_metrics[sig]["total_gain_loss"],
                    "total_cap": group_metrics[sig]["total_capital"],
                    "shares_rem": group_metrics[sig]["total_shares_rem"],
                    "shares_sold": group_metrics[sig]["total_shares_sold"],
                    "realized_gains": 0.0,
                    "is_open": group_metrics[sig]["total_shares_rem"] > 0,
                }
            setup_dict[sig]["realized_gains"] += r["Realised Gains (₹)"]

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
