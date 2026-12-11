import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests

BASE_URL = "https://api.india.delta.exchange"
HEADERS = {"Accept": "application/json", "User-Agent": "btc-smc-autonomous-bot/8.1"}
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

# Self-Learning, Filtering & Adaptation Controls
MISTAKE_LOSS_THRESHOLD = 2
MISTAKE_COOLDOWN_HOURS = 12.0
EXPLORE_EVERY_N_CYCLES = 4
MIN_CONFLUENCES_FILTER = 3

MAX_RUNTIME_SECONDS = int(os.environ.get("BOT_MAX_RUNTIME_SECONDS", "0"))

ALL_STRATEGIES = [
    "SMC_SWEEP_REVERSAL",
    "SMC_POI_PULLBACK",
    "BREAKOUT_FLOW_TREND",
    "VWAP_REJECTION_SCALP",
    "HIGH_CONFLUENCE_CORE",
    "MOMENTUM_CONTINUATION",
    "SELF_EVOLVED_META",
]


def _ensure_column(conn: sqlite3.Connection, table: str, col: str, col_type: str):
    existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if col not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")


def init_db(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS futures_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                strategy_name TEXT NOT NULL DEFAULT 'SMC_SWEEP_REVERSAL',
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
                mistake_note TEXT,
                pnl_per_unit REAL,
                total_pnl_usd REAL,
                win INTEGER
            )
            """
        )
        _ensure_column(conn, "futures_trades", "strategy_name", "TEXT NOT NULL DEFAULT 'SMC_SWEEP_REVERSAL'")
        _ensure_column(conn, "futures_trades", "mistake_note", "TEXT")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mistake_patterns (
                pattern_key TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                side TEXT NOT NULL,
                session_tag TEXT NOT NULL,
                htf_bias TEXT NOT NULL,
                loss_count INTEGER NOT NULL DEFAULT 0,
                net_pnl_usd REAL NOT NULL DEFAULT 0.0,
                last_loss_ts REAL NOT NULL DEFAULT 0.0,
                blocked_until_ts REAL NOT NULL DEFAULT 0.0,
                lesson TEXT NOT NULL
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
    candles = resp.json().get("result") or []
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
    return {"bull_rej": bull_pin or bull_engulf, "bear_rej": bear_pin or bear_engulf}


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


def compute_strategy_leaderboard(conn: sqlite3.Connection) -> list[dict]:
    closed_df = pd.read_sql_query(
        "SELECT strategy_name, total_pnl_usd, win FROM futures_trades WHERE status = 'CLOSED'",
        conn,
    )
    board = []
    for name in ALL_STRATEGIES:
        sub = closed_df[closed_df["strategy_name"] == name] if not closed_df.empty else pd.DataFrame()
        n = int(len(sub))
        wins = int((sub["total_pnl_usd"] > 0).sum()) if n > 0 else 0
        losses = int((sub["total_pnl_usd"] <= 0).sum()) if n > 0 else 0
        net_pnl = float(sub["total_pnl_usd"].sum()) if n > 0 else 0.0
        win_rate = (wins / n * 100.0) if n > 0 else 0.0

        if n == 0:
            score = 10.0 if name != "SELF_EVOLVED_META" else -50.0
        else:
            confidence = min(1.0, n / 3.0)
            wr_bonus = (win_rate - 45.0) * 12.0
            loss_penalty = losses * 350.0
            score = (net_pnl * confidence) + (wr_bonus * confidence) - loss_penalty

        board.append(
            {
                "strategy": name,
                "trades": n,
                "wins": wins,
                "losses": losses,
                "win_rate": round(win_rate, 2),
                "net_pnl": round(net_pnl, 2),
                "score": round(score, 2),
            }
        )

    board.sort(key=lambda x: (x["score"], x["net_pnl"], x["win_rate"]), reverse=True)
    return board


def get_evolved_blueprint(conn: sqlite3.Connection) -> dict:
    closed_df = pd.read_sql_query(
        "SELECT strategy_name, side, session_
