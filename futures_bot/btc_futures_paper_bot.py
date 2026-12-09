import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests

BASE_URL = "https://api.india.delta.exchange"
HEADERS = {"Accept": "application/json", "User-Agent": "btc-smc-complete-bot/6.0"}
IST = ZoneInfo("Asia/Kolkata")

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "btc_futures_history.db")
REPORT_PATH = str(BASE_DIR / "btc_futures_report.txt")

CONTRACTS = 10
POLL_SECONDS = 120
SLIPPAGE_USD = 2.0
LTF_RESOLUTION = "5m"
HTF_RESOLUTION = "15m"
MAX_HOLD_HOURS = 6.0

# Risk & Circuit Breaker Controls
MAX_DAILY_LOSS_USD = 250.0
MAX_CONSECUTIVE_LOSSES = 3
BREAKEVEN_TRIGGER_R = 1.0
TRAIL_TRIGGER_R = 1.8
TRAIL_OFFSET_R = 0.8

MAX_RUNTIME_SECONDS = int(os.environ.get("BOT_MAX_RUNTIME_SECONDS", "0"))


def init_db(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS futures_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                setup_tag TEXT NOT NULL,
                confluences TEXT NOT NULL,
                htf_bias TEXT NOT NULL,
                session_tag TEXT NOT NULL,
                trade_date_ist TEXT NOT NULL,
                oi_val REAL,
                vwap_val REAL,
                atr_val REAL,
                rr_ratio REAL NOT NULL,
                contracts INTEGER NOT NULL,
                entry_time_ist TEXT NOT NULL,
                entry_ts REAL NOT NULL,
                entry_price REAL NOT NULL,
                initial_sl_price REAL NOT NULL,
                sl_price REAL NOT NULL,
                tp_price REAL NOT NULL,
                risk_per_unit REAL NOT NULL,
                be_moved INTEGER NOT NULL DEFAULT 0,
                fib_zone TEXT,
                status TEXT NOT NULL,
                exit_time_ist TEXT,
                exit_ts REAL,
                exit_price REAL,
                exit_reason TEXT,
                pnl_per_unit REAL,
                total_pnl_usd REAL,
                win INTEGER
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def get_ist_session(now_ist: datetime) -> str:
    hour = now_ist.hour + now_ist.minute / 60.0
    if 18.5 <= hour <= 24.0 or 0.0 <= hour < 1.5:
        return "US_OVERLAP_IST"
    if 12.5 <= hour < 18.5:
        return "EU_SESSION_IST"
    return "OFFPEAK_ASIA_IST"


def fetch_candles_df(symbol: str, resolution: str, lookback_hours: int) -> pd.DataFrame:
    end_ts = int(time.time())
    start_ts = end_ts - lookback_hours * 3600
    resp = requests.get(
        f"{BASE_URL}/v2/history/candles",
        params={"symbol": symbol, "resolution": resolution, "start": start_ts, "end": end_ts},
        headers=HEADERS,
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()
    candles = payload.get("result") or []
    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles)
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)
    return df


def fetch_futures_oi(symbol: str = "BTCUSD") -> float:
    try:
        resp = requests.get(
            f"{BASE_URL}/v2/tickers",
            params={"contract_types": "perpetual_futures", "underlying_asset_symbols": "BTC"},
            headers=HEADERS,
            timeout=12,
        )
        resp.raise_for_status()
        for item in resp.json().get("result") or []:
            if str(item.get("symbol", "")).upper() == symbol.upper() or item.get("oi") is not None:
                return float(item.get("oi") or 0.0)
    except Exception:
        pass
    return 0.0


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 1:
        return float((df["high"] - df["low"]).tail(max(1, len(df))).mean())
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return float(tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().iloc[-1])


def compute_vwap(df: pd.DataFrame) -> float:
    recent = df.tail(48).copy()
    tp = (recent["high"] + recent["low"] + recent["close"]) / 3.0
    if "volume" in recent.columns and float(recent["volume"].sum()) > 0:
        return float((tp * recent["volume"]).sum() / recent["volume"].sum())
    return float(tp.mean())


def compute_htf_bias(htf_df: pd.DataFrame) -> str:
    if len(htf_df) < 22:
        return "NEUTRAL"
    closes = htf_df["close"]
    ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
    last_close = float(closes.iloc[-1])
    prev_high = float(htf_df["high"].iloc[-10:-1].max())
    prev_low = float(htf_df["low"].iloc[-10:-1].min())

    if last_close > ema20 and last_close >= prev_high * 0.999:
        return "BULLISH"
    if last_close > ema20:
        return "MILD_BULL"
    if last_close < ema20 and last_close <= prev_low * 1.001:
        return "BEARISH"
    if last_close < ema20:
        return "MILD_BEAR"
    return "NEUTRAL"


def detect_candle_rejection(last: pd.Series, prev: pd.Series) -> dict:
    o1, h1, l1, c1 = float(prev["open"]), float(prev["high"]), float(prev["low"]), float(prev["close"])
    o2, h2, l2, c2 = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])

    rng2 = max(h2 - l2, 1e-6)
    body2 = abs(c2 - o2)
    upper_wick2 = h2 - max(o2, c2)
    lower_wick2 = min(o2, c2) - l2

    bull_pin = (
        (lower_wick2 >= 2.2 * max(body2, 1e-6))
        and (lower_wick2 / rng2 >= 0.55)
        and (c2 >= o2 or (h2 - c2) <= rng2 * 0.35)
    )
    bear_pin = (
        (upper_wick2 >= 2.2 * max(body2, 1e-6))
        and (upper_wick2 / rng2 >= 0.55)
        and (c2 <= o2 or (c2 - l2) <= rng2 * 0.35)
    )

    bull_engulf = (c1 < o1) and (c2 > o2) and (c2 >= o1) and (o2 <= c1)
    bear_engulf = (c1 > o1) and (c2 < o2) and (c2 <= o1) and (o2 >= c1)

    return {
        "bull_rej": bull_pin or bull_engulf,
        "bear_rej": bear_pin or bear_engulf,
    }


def detect_order_flow_pressure(row: pd.Series, avg_vol: float) -> dict:
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    vol = float(row.get("volume", 0.0) or 0.0)
    rng = max(h - l, 1e-6)
    body = c - o
    body_ratio = abs(body) / rng
    vol_ratio = (vol / avg_vol) if avg_vol > 0 else 1.0
    close_pos = (c - l) / rng

    bull_flow = (body > 0 and body_ratio >= 0.45 and close_pos >= 0.65) or (close_pos >= 0.72 and vol_ratio >= 1.1)
    bear_flow = (body < 0 and body_ratio >= 0.45 and close_pos <= 0.35) or (close_pos <= 0.28 and vol_ratio >= 1.1)
    return {"bull_flow": bull_flow, "bear_flow": bear_flow}


def check_circuit_breaker(conn: sqlite3.Connection, trade_date_ist: str) -> tuple[bool, str]:
    day_rows = conn.execute(
        "SELECT total_pnl_usd, win FROM futures_trades WHERE status = 'CLOSED' AND trade_date_ist = ? ORDER BY id DESC",
        (trade_date_ist,),
    ).fetchall()
    if not day_rows:
        return False, "OK"

    day_pnl = sum(float(r[0] or 0.0) for r in day_rows)
    if day_pnl <= -MAX_DAILY_LOSS_USD:
        return True, f"DAILY_LOSS_LIMIT(${day_pnl:+.2f})"

    consec_losses = 0
    for r in day_rows:
        if int(r[1] or 0) == 0:
            consec_losses += 1
        else:
            break
    if consec_losses >= MAX_CONSECUTIVE_LOSSES:
        return True, f"CONSEC_LOSS_PAUSE({consec_losses})"

    return False, "OK"


def detect_full_smc(ltf_df: pd.DataFrame, htf_bias: str, session_tag: str, oi_val: float) -> dict:
    cur_price = float(ltf_df["close"].iloc[-1])
    last = ltf_df.iloc[-1]
    prev = ltf_df.iloc[-2]
    avg_vol = float(ltf_df["volume"].tail(20).mean()) if "volume" in ltf_df.columns else 0.0
    atr_val = compute_atr(ltf_df, 14)
    vwap_val = compute_vwap(ltf_df)
    flow = detect_order_flow_pressure(last, avg_vol)
    rej = detect_candle_rejection(last, prev)

    lookback = ltf_df.iloc[-19:-1]
    swing_high = float(lookback["high"].max())
    swing_low = float(lookback["low"].min())
    swing_range = max(swing_high - swing_low, cur_price * 0.002)

    prior_seg = ltf_df.iloc[-11:-4]
    prior_high = float(prior_seg["high"].max())
    prior_low = float(prior_seg["low"].min())

    bull_bos = cur_price > prior_high and float(prev["close"]) <= prior_high * 1.001
    bear_bos = cur_price < prior_low and float(prev["close"]) >= prior_low * 0.999
    bull_choch = float(prev["low"]) < prior_low and cur_price > prior_low
    bear_choch = float(prev["high"]) > prior_high and cur_price < prior_high

    fib_050 = swing_high - 0.50 * swing_range
    fib_0618 = swing_high - 0.618 * swing_range
    fib_0786 = swing_high - 0.786 * swing_range

    in_ote_bull = (fib_0786 * 0.998) <= cur_price <= (fib_0618 * 1.003)
    in_ote_bear = (fib_050 * 0.997) <= cur_price <= (fib_0618 * 1.002)

    bull_sweep = (
        (float(last["low"]) < swing_low and cur_price > swing_low)
        or (float(prev["low"]) < swing_low and float(prev["close"]) > swing_low)
        or (float(last["low"]) < vwap_val and cur_price > vwap_val and rej["bull_rej"])
    )
    bear_sweep = (
        (float(last["high"]) > swing_high and cur_price < swing_high)
        or (float(prev["high"]) > swing_high and float(prev["close"]) < swing_high)
        or (float(last["high"]) > vwap_val and cur_price < vwap_val and rej["bear_rej"])
    )

    bull_fvg = False
    bear_fvg = False
    recent = ltf_df.tail(8).reset_index(drop=True)
    for i in range(len(recent) - 2):
        c1, c3 = recent.iloc[i], recent.iloc[i + 2]
        if float(c3["low"]) > float(c1["high"]) and (float(c1["high"]) * 0.998 <= cur_price <= float(c3["low"]) * 1.003):
            bull_fvg = True
        if float(c3["high"]) < float(c1["low"]) and (float(c3["high"]) * 0.997 <= cur_price <= float(c1["low"]) * 1.002):
            bear_fvg = True

    bull_ob = False
    bear_ob = False
    ob_slice = ltf_df.tail(10).reset_index(drop=True)
    for i in range(len(ob_slice) - 2):
        b0, b1 = ob_slice.iloc[i], ob_slice.iloc[i + 1]
        if float(b0["close"]) < float(b0["open"]) and (float(b1["close"]) - float(b1["open"])) > cur_price * 0.0012:
            if float(b0["low"]) * 0.998 <= cur_price <= float(b0["high"]) * 1.003:
                bull_ob = True
        if float(b0["close"]) > float(b0["open"]) and (float(b1["open"]) - float(b1["close"])) > cur_price * 0.0012:
            if float(b0["low"]) * 0.997 <= cur_price <= float(b0["high"]) * 1.002:
                bear_ob = True

    htf_bull_ok = htf_bias in ("BULLISH", "MILD_BULL", "NEUTRAL")
    htf_bear_ok = htf_bias in ("BEARISH", "MILD_BEAR", "NEUTRAL")

    long_tags = []
    if bull_sweep:
        long_tags.append("SWEEP_LOW")
    if bull_bos:
        long_tags.append("BULL_BOS")
    if bull_choch:
        long_tags.append("BULL_CHOCH")
    if bull_ob:
        long_tags.append("BULL_OB")
    if bull_fvg:
        long_tags.append("BULL_FVG")
    if in_ote_bull or cur_price <= fib_050:
        long_tags.append("OTE_DISC")
    if flow["bull_flow"]:
        long_tags.append("BULL_FLOW")
    if rej["bull_rej"]:
        long_tags.append("BULL_REJ")
    if cur_price >= vwap_val:
        long_tags.append("ABOVE_VWAP")
    if htf_bias in ("BULLISH", "MILD_BULL"):
        long_tags.append("HTF_BULL")

    short_tags = []
    if bear_sweep:
        short_tags.append("SWEEP_HIGH")
    if bear_bos:
        short_tags.append("BEAR_BOS")
    if bear_choch:
        short_tags.append("BEAR_CHOCH")
    if bear_ob:
        short_tags.append("BEAR_OB")
    if bear_fvg:
        short_tags.append("BEAR_FVG")
    if in_ote_bear or cur_price >= fib_050:
        short_tags.append("OTE_PREM")
    if flow["bear_flow"]:
        short_tags.append("BEAR_FLOW")
    if rej["bear_rej"]:
        short_tags.append("BEAR_REJ")
    if cur_price <= vwap_val:
        short_tags.append("BELOW_VWAP")
    if htf_bias in ("BEARISH", "MILD_BEAR"):
        short_tags.append("HTF_BEAR")

    session_rr_boost = 0.5 if session_tag == "US_OVERLAP_IST" else 0.0

    if htf_bull_ok and len(long_tags) >= 4 and len(long_tags) > len(short_tags):
        anchor_low = min(float(last["low"]), float(prev["low"]), swing_low)
        struct_sl = max(0.0, (cur_price - anchor_low) + max(15.0, cur_price * 0.0005))
        atr_sl = atr_val * 1.4
        sl_dist = max(45.0, min(max(struct_sl, atr_sl), cur_price * 0.005))
        base_rr = 3.5 if len(long_tags) >= 5 else 2.5
        rr = min(4.0, round(base_rr + session_rr_boost, 1))
        return {
            "side": "LONG",
            "setup_tag": "SMC_LONG_A+" if len(long_tags) >= 5 else "SMC_LONG_A",
            "confluences": ",".join(long_tags),
            "htf_bias": htf_bias,
            "session_tag": session_tag,
            "oi_val": oi_val,
            "vwap_val": vwap_val,
            "atr_val": atr_val,
            "rr": rr,
            "sl_dist": sl_dist,
            "fib_zone": f"0.5={fib_050:.1f}|0.618={fib_0618:.1f}|0.786={fib_0786:.1f}",
            "price": cur_price,
        }

    if htf_bear_ok and len(short_tags) >= 4 and len(short_tags) > len(long_tags):
        anchor_high = max(float(last["high"]), float(prev["high"]), swing_high)
        struct_sl = max(0.0, (anchor_high - cur_price) + max(15.0, cur_price * 0.0005))
        atr_sl = atr_val * 1.4
        sl_dist = max(45.0, min(max(struct_sl, atr_sl), cur_price * 0.005))
        base_rr = 3.5 if len(short_tags) >= 5 else 2.5
        rr = min(4.0, round(base_rr + session_rr_boost, 1))
        return {
            "side": "SHORT",
            "setup_tag": "SMC_SHORT_A+" if len(short_tags) >= 5 else "SMC_SHORT_A",
            "confluences": ",".join(short_tags),
            "htf_bias": htf_bias,
            "session_tag": session_tag,
            "oi_val": oi_val,
            "vwap_val": vwap_val,
            "atr_val": atr_val,
            "rr": rr,
            "sl_dist": sl_dist,
            "fib_zone": f"0.5={fib_050:.1f}|0.618={fib_0618:.1f}|0.786={fib_0786:.1f}",
            "price": cur_price,
        }

    return {
        "side": None,
        "setup_tag": "WAIT_SETUP",
        "confluences": f"L:{len(long_tags)}/S:{len(short_tags)}",
        "htf_bias": htf_bias,
        "session_tag": session_tag,
        "oi_val": oi_val,
        "vwap_val": vwap_val,
        "atr_val": atr_val,
        "rr": 2.0,
        "sl_dist": max(50.0, atr_val * 1.4),
        "fib_zone": f"0.5={fib_050:.1f}|0.618={fib_0618:.1f}|0.786={fib_0786:.1f}",
        "price": cur_price,
    }


def fetch_snapshot(now_ist: datetime, symbol: str = "BTCUSD") -> dict | None:
    ltf_df = fetch_candles_df(symbol, LTF_RESOLUTION, 6)
    htf_df = fetch_candles_df(symbol, HTF_RESOLUTION, 12)
    if len(ltf_df) < 22:
        return None

    htf_bias = compute_htf_bias(htf_df)
    session_tag = get_ist_session(now_ist)
    oi_val = fetch_futures_oi(symbol)
    snap = detect_full_smc(ltf_df, htf_bias, session_tag, oi_val)
    snap["symbol"] = symbol
    return snap


def evaluate_cycle(conn: sqlite3.Connection, snap: dict | None, now_ist: datetime) -> str:
    if not snap:
        return "NO_CANDLES"

    now_ts = now_ist.timestamp()
    now_ist_str = now_ist.strftime("%Y-%m-%d %H:%M:%S")
    trade_date_ist = now_ist.strftime("%Y-%m-%d")
    cur = snap["price"]

    open_trades = conn.execute("SELECT * FROM futures_trades WHERE status = 'OPEN'").fetchall()
    cols = [d[0] for d in conn.execute("SELECT * FROM futures_trades LIMIT 1").description] if open_trades else []

    for raw in open_trades:
        t = dict(zip(cols, raw))
        side = t["side"]
        entry = float(t["entry_price"])
        sl = float(t["sl_price"])
        tp = float(t["tp_price"])
        risk = max(float(t["risk_per_unit"] or 1.0), 1.0)
        be_moved = int(t["be_moved"] or 0)
        held_hours = (now_ts - float(t["entry_ts"])) / 3600.0

        if side == "LONG":
            r_mult = (cur - entry) / risk
            if r_mult >= TRAIL_TRIGGER_R:
                trail_sl = round(cur - (TRAIL_OFFSET_R * risk), 2)
                if trail_sl > sl:
                    sl = trail_sl
                    be_moved = 2
            elif r_mult >= BREAKEVEN_TRIGGER_R and be_moved == 0:
                be_sl = round(entry + SLIPPAGE_USD, 2)
                if be_sl > sl:
                    sl = be_sl
                    be_moved = 1
        else:
            r_mult = (entry - cur) / risk
            if r_mult >= TRAIL_TRIGGER_R:
                trail_sl = round(cur + (TRAIL_OFFSET_R * risk), 2)
                if trail_sl < sl:
                    sl = trail_sl
                    be_moved = 2
            elif r_mult >= BREAKEVEN_TRIGGER_R and be_moved == 0:
                be_sl = round(entry - SLIPPAGE_USD, 2)
                if be_sl < sl:
                    sl = be_sl
                    be_moved = 1

        conn.execute(
            "UPDATE futures_trades SET sl_price = ?, be_moved = ? WHERE id = ?",
            (sl, be_moved, t["id"]),
        )

        exit_price = None
        reason = None

        if side == "LONG":
            if cur <= sl:
                exit_price = cur - SLIPPAGE_USD
                reason = "TRAIL_STOP_LONG" if be_moved == 2 else ("BE_STOP_LONG" if be_moved == 1 else "SL_HIT_LONG")
            elif cur >= tp:
                exit_price = cur - SLIPPAGE_USD
                reason = "TP_HIT_LONG"
        else:
            if cur >= sl:
                exit_price = cur + SLIPPAGE_USD
                reason = "TRAIL_STOP_SHORT" if be_moved == 2 else ("BE_STOP_SHORT" if be_moved == 1 else "SL_HIT_SHORT")
            elif cur <= tp:
                exit_price = cur + SLIPPAGE_USD
                reason = "TP_HIT_SHORT"

        if reason is None and held_hours >= MAX_HOLD_HOURS:
            exit_price = (cur - SLIPPAGE_USD) if side == "LONG" else (cur + SLIPPAGE_USD)
            reason = "MAX_HOLD_6H"

        if reason is not None and exit_price is not None:
            pnl_per_unit = (exit_price - entry) if side == "LONG" else (entry - exit_price)
            total_pnl = pnl_per_unit * int(t["contracts"])
            win = 1 if pnl_per_unit > 0 else 0
            conn.execute(
                """
                UPDATE futures_trades
                SET status = 'CLOSED',
                    exit_time_ist = ?,
                    exit_ts = ?,
                    exit_price = ?,
                    exit_reason = ?,
                    pnl_per_unit = ?,
                    total_pnl_usd = ?,
                    win = ?
                WHERE id = ?
                """,
                (
                    now_ist_str,
                    now_ts,
                    round(exit_price, 2),
                    reason,
                    round(pnl_per_unit, 2),
                    round(total_pnl, 2),
                    win,
                    t["id"],
                ),
            )

    cb_triggered, cb_reason = check_circuit_breaker(conn, trade_date_ist)
    still_open = conn.execute("SELECT COUNT(*) FROM futures_trades WHERE status = 'OPEN'").fetchone()[0]

    if still_open == 0 and not cb_triggered and snap["side"] is not None:
        side = snap["side"]
        rr = float(snap["rr"])
        sl_dist = float(snap["sl_dist"])
        tp_dist = sl_dist * rr

        if side == "LONG":
            entry_price = round(cur + SLIPPAGE_USD, 2)
            sl_price = round(entry_price - sl_dist, 2)
            tp_price = round(entry_price + tp_dist, 2)
        else:
            entry_price = round(cur - SLIPPAGE_USD, 2)
            sl_price = round(entry_price + sl_dist, 2)
            tp_price = round(entry_price - tp_dist, 2)

        conn.execute(
            """
            INSERT INTO futures_trades (
                symbol, side, setup_tag, confluences, htf_bias, session_tag, trade_date_ist,
                oi_val, vwap_val, atr_val, rr_ratio, contracts, entry_time_ist, entry_ts,
                entry_price, initial_sl_price, sl_price, tp_price, risk_per_unit, be_moved,
                fib_zone, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'OPEN')
            """,
            (
                snap["symbol"],
                side,
                snap["setup_tag"],
                snap["confluences"],
                snap["htf_bias"],
                snap["session_tag"],
                trade_date_ist,
                round(float(snap["oi_val"]), 2),
                round(float(snap["vwap_val"]), 2),
                round(float(snap["atr_val"]), 2),
                rr,
                CONTRACTS,
                now_ist_str,
                now_ts,
                entry_price,
                sl_price,
                sl_price,
                tp_price,
                round(sl_dist, 2),
                snap["fib_zone"],
            ),
        )

    conn.commit()
    cb_suffix = f" | CB={cb_reason}" if cb_triggered else ""
    return f"{snap['setup_tag']} | HTF={snap['htf_bias']} | {snap['session_tag']} [{snap['confluences']}]{cb_suffix}"


def write_report(conn: sqlite3.Connection, snap: dict | None, now_ist: datetime):
    now_str = now_ist.strftime("%Y-%m-%d %H:%M:%S IST")
    trade_date_ist = now_ist.strftime("%Y-%m-%d")
    all_df = pd.read_sql_query("SELECT * FROM futures_trades ORDER BY id DESC", conn)
    closed_df = all_df[all_df["status"] == "CLOSED"].copy()
    open_df = all_df[all_df["status"] == "OPEN"].copy()
    cb_triggered, cb_reason = check_circuit_breaker(conn, trade_date_ist)

    total_trades = len(all_df)
    closed_count = len(closed_df)
    open_count = len(open_df)

    win_df = closed_df[closed_df["total_pnl_usd"] > 0]
    loss_df = closed_df[closed_df["total_pnl_usd"] <= 0]

    win_count = int(len(win_df))
    loss_count = int(len(loss_df))
    win_pnl = float(win_df["total_pnl_usd"].sum()) if not win_df.empty else 0.0
    loss_pnl = float(loss_df["total_pnl_usd"].sum()) if not loss_df.empty else 0.0
    net_pnl = float(closed_df["total_pnl_usd"].sum()) if not closed_df.empty else 0.0
    win_rate = (win_count / closed_count * 100.0) if closed_count > 0 else 0.0

    lines = [
        "=" * 108,
        f"BTC FUTURES FULL SMC + ATR + VWAP + BE/TRAIL + CIRCUIT BREAKER REPORT ({CONTRACTS} CONTRACTS) | {now_str}",
        "=" * 108,
    ]
    if snap:
        lines.append(
            f"Market 5m/15m : Price=${snap['price']:,.2f} | VWAP=${snap['vwap_val']:,.2f} | "
            f"ATR14=${snap['atr_val']:.1f} | HTF(15m)={snap['htf_bias']} | OI={snap['oi_val']:,.0f}"
        )
        lines.append(
            f"Session / Scan: {snap['session_tag']} | {snap['setup_tag']} [{snap['confluences']}] | "
            f"CB={'PAUSED (' + cb_reason + ')' if cb_triggered else 'ACTIVE'}"
        )

    lines.extend([
        "-" * 108,
        "PNL & TRADE SUMMARY",
        "-" * 108,
        f"Total Trades  : {total_trades} (Closed: {closed_count} | Open: {open_count})",
        f"Win Trades    : {win_count} | Win PnL : +${win_pnl:,.2f}",
        f"Loss Trades   : {loss_count} | Loss PnL: -${abs(loss_pnl):,.2f}",
        f"Win Rate      : {win_rate:.2f}%",
        f"Net PnL       : ${net_pnl:+,.2f}",
    ])

    lines.append("\n--- OPEN TRADES (WITH SL & TP) ---")
    if open_df.empty:
        lines.append("No open trades.")
    else:
        open_view = open_df[
            ["id", "side", "setup_tag", "rr_ratio", "entry_price", "sl_price", "tp_price", "be_moved", "confluences"]
        ].rename(columns={"sl_price": "active_sl", "tp_price": "target_tp"})
        lines.append(open_view.to_string(index=False))

    lines.append("\n--- EVERY TRADE LOG (SL, TP & PNL FOR EVERY TRADE) ---")
    if all_df.empty:
        lines.append("No trades recorded yet.")
    else:
        every_view = all_df[
            [
                "id",
                "status",
                "side",
                "setup_tag",
                "rr_ratio",
                "entry_price",
                "initial_sl_price",
                "sl_price",
                "tp_price",
                "exit_price",
                "exit_reason",
                "total_pnl_usd",
            ]
        ].rename(
            columns={
                "initial_sl_price": "init_sl",
                "sl_price": "final_sl",
                "tp_price": "tp",
                "total_pnl_usd": "pnl_usd",
            }
        )
        lines.append(every_view.to_string(index=False))

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    init_db()
    start_ts = time.time()
    cycle = 0
    while True:
        now_ist = datetime.now(IST)
        try:
            snap = fetch_snapshot(now_ist)
            conn = sqlite3.connect(DB_PATH)
            try:
                status_str = evaluate_cycle(conn, snap, now_ist)
                write_report(conn, snap, now_ist)
                cycle += 1
                price_str = f"${snap['price']:,.2f}" if snap else "N/A"
                print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Cycle #{cycle} | Price: {price_str} | {status_str}")
            finally:
                conn.close()
        except Exception as exc:
            print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Warning: {exc}")

        if MAX_RUNTIME_SECONDS > 0 and (time.time() - start_ts) >= MAX_RUNTIME_SECONDS:
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
