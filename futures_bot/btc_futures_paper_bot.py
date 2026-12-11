import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests

BASE_URL = "https://api.india.delta.exchange"
HEADERS = {"Accept": "application/json", "User-Agent": "btc-smc-autonomous-bot/8.2"}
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
    sql_query = (
        "SELECT strategy_name, side, session_tag, htf_bias, "
        "rr_ratio, total_pnl_usd, win, confluences "
        "FROM futures_trades WHERE status = 'CLOSED'"
    )
    closed_df = pd.read_sql_query(sql_query, conn)
    if closed_df.empty:
        return {
            "active": False,
            "summary": "Collecting initial trades before synthesizing evolved rule.",
            "best_side": None,
            "best_session": None,
            "preferred_rr": 2.4,
            "min_conf": 4,
        }

    win_df = closed_df[closed_df["total_pnl_usd"] > 0]
    if win_df.empty:
        return {
            "active": True,
            "summary": "No winning trades yet -> strict filter (min 4 confluences, conservative 2.0R target).",
            "best_side": None,
            "best_session": None,
            "preferred_rr": 2.0,
            "min_conf": 4,
        }

    best_side = str(win_df["side"].value_counts().index[0])
    best_session = str(win_df["session_tag"].value_counts().index[0])
    avg_win_rr = float(win_df["rr_ratio"].mean()) if "rr_ratio" in win_df.columns else 2.5
    preferred_rr = round(max(1.8, min(3.5, avg_win_rr * 0.92)), 1)

    return {
        "active": True,
        "summary": f"Favors {best_side} in {best_session} | min 4 confluences | adapted R:R {preferred_rr}",
        "best_side": best_side,
        "best_session": best_session,
        "preferred_rr": preferred_rr,
        "min_conf": 4,
    }


def _pattern_keys(strategy_name: str, side: str, session_tag: str, htf_bias: str) -> list[tuple[str, str]]:
    return [
        (f"EXACT|{strategy_name}|{side}|{session_tag}", "EXACT_SETUP_SESSION"),
        (f"SIDE_SESSION|{side}|{session_tag}", "SIDE_SESSION"),
        (f"STRAT_SIDE|{strategy_name}|{side}", "STRATEGY_SIDE"),
        (f"STRAT_HTF|{strategy_name}|{htf_bias}", "STRATEGY_HTF"),
    ]


def is_pattern_quarantined(
    conn: sqlite3.Connection,
    strategy_name: str,
    side: str,
    session_tag: str,
    htf_bias: str,
    now_ts: float,
) -> tuple[bool, str]:
    for key, scope in _pattern_keys(strategy_name, side, session_tag, htf_bias):
        row = conn.execute(
            "SELECT blocked_until_ts, loss_count, lesson FROM mistake_patterns WHERE pattern_key = ?",
            (key,),
        ).fetchone()
        if row and float(row[0] or 0.0) > now_ts:
            rem_min = max(1, int((float(row[0]) - now_ts) / 60.0))
            return True, f"BLOCKED[{scope}]: {row[2]} ({rem_min}m left)"
    return False, "OK"


def record_mistake_on_close(
    conn: sqlite3.Connection,
    trade: dict,
    total_pnl: float,
    win: int,
    exit_reason: str,
    now_ts: float,
) -> str | None:
    if win == 1:
        return None

    strat = str(trade.get("strategy_name") or trade.get("setup_tag") or "UNKNOWN")
    side = str(trade.get("side") or "UNKNOWN")
    session_tag = str(trade.get("session_tag") or "UNKNOWN")
    htf_bias = str(trade.get("htf_bias") or "UNKNOWN")
    primary_lesson = f"{exit_reason} ({strat} {side} @ {session_tag}, {htf_bias}) -> ${total_pnl:+.2f}"

    for key, scope in _pattern_keys(strat, side, session_tag, htf_bias):
        thresh = (
            MISTAKE_LOSS_THRESHOLD
            if scope in ("EXACT_SETUP_SESSION", "STRATEGY_SIDE")
            else (MISTAKE_LOSS_THRESHOLD + 1)
        )
        cooldown_hrs = MISTAKE_COOLDOWN_HOURS if scope == "EXACT_SETUP_SESSION" else (MISTAKE_COOLDOWN_HOURS * 0.75)

        existing = conn.execute(
            "SELECT loss_count, net_pnl_usd, blocked_until_ts FROM mistake_patterns WHERE pattern_key = ?",
            (key,),
        ).fetchone()

        if existing:
            losses = int(existing[0] or 0) + 1
            net_p = float(existing[1] or 0.0) + float(total_pnl)
            prev_block = float(existing[2] or 0.0)
            blocked_until = max(prev_block, now_ts + cooldown_hrs * 3600.0) if losses >= thresh else prev_block
            conn.execute(
                """
                UPDATE mistake_patterns
                SET htf_bias = ?, loss_count = ?, net_pnl_usd = ?, last_loss_ts = ?, blocked_until_ts = ?, lesson = ?
                WHERE pattern_key = ?
                """,
                (htf_bias, losses, round(net_p, 2), now_ts, blocked_until, primary_lesson, key),
            )
        else:
            losses = 1
            blocked_until = now_ts + cooldown_hrs * 3600.0 if losses >= thresh else 0.0
            conn.execute(
                """
                INSERT INTO mistake_patterns (
                    pattern_key, scope, strategy_name, side, session_tag, htf_bias,
                    loss_count, net_pnl_usd, last_loss_ts, blocked_until_ts, lesson
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    scope,
                    strat,
                    side,
                    session_tag,
                    htf_bias,
                    losses,
                    round(float(total_pnl), 2),
                    now_ts,
                    blocked_until,
                    primary_lesson,
                ),
            )

    return primary_lesson


def _adaptive_rr(conn: sqlite3.Connection, strategy_name: str, base_rr: float, session_tag: str) -> float:
    row = conn.execute(
        """
        SELECT COUNT(*),
               COALESCE(SUM(CASE WHEN total_pnl_usd > 0 THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(total_pnl_usd), 0.0)
        FROM futures_trades
        WHERE status = 'CLOSED' AND strategy_name = ?
        """,
        (strategy_name,),
    ).fetchone()
    n = int(row[0] or 0) if row else 0
    wins = int(row[1] or 0) if row else 0
    net_p = float(row[2] or 0.0) if row else 0.0

    rr = base_rr + (0.4 if session_tag == "US_OVERLAP_IST" else 0.0)
    if n >= 2:
        wr = wins / n
        if net_p < 0 or wr < 0.35:
            rr = max(1.6, round(rr - 0.6, 1))
        elif wr >= 0.60 and net_p > 0:
            rr = min(4.0, round(rr + 0.3, 1))
    return min(4.0, round(rr, 1))


def build_candidate_setups(
    conn: sqlite3.Connection,
    ltf_df: pd.DataFrame,
    htf_bias: str,
    session_tag: str,
    oi_val: float,
) -> dict:
    cur_price = float(ltf_df["close"].iloc[-1])
    last = ltf_df.iloc[-1]
    prev = ltf_df.iloc[-2]
    avg_vol = float(ltf_df["volume"].tail(20).mean()) if "volume" in ltf_df.columns else 0.0
    atr_val = compute_atr(ltf_df, 14)
    vwap_val = compute_vwap(ltf_df)
    flow = detect_order_flow_pressure(last, avg_vol)
    rej = detect_candle_rejection(last, prev)
    evolved = get_evolved_blueprint(conn)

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

    fib_str = f"0.5={fib_050:.1f}|0.618={fib_0618:.1f}|0.786={fib_0786:.1f}"

    def make_setup(strategy_name: str, side: str, tags: list[str], base_rr: float, sl_mult: float) -> dict | None:
        if len(tags) < MIN_CONFLUENCES_FILTER:
            return None
        if side == "LONG" and htf_bias == "BEARISH":
            return None
        if side == "SHORT" and htf_bias == "BULLISH":
            return None

        if side == "LONG":
            anchor = min(float(last["low"]), float(prev["low"]), swing_low)
            struct_sl = max(0.0, (cur_price - anchor) + max(18.0, cur_price * 0.0006))
        else:
            anchor = max(float(last["high"]), float(prev["high"]), swing_high)
            struct_sl = max(0.0, (anchor - cur_price) + max(18.0, cur_price * 0.0006))

        sl_dist = max(50.0, min(max(struct_sl, atr_val * sl_mult), cur_price * 0.005))
        rr = _adaptive_rr(conn, strategy_name, base_rr, session_tag)
        return {
            "strategy_name": strategy_name,
            "side": side,
            "setup_tag": strategy_name,
            "confluences": ",".join(tags),
            "htf_bias": htf_bias,
            "session_tag": session_tag,
            "oi_val": oi_val,
            "vwap_val": vwap_val,
            "atr_val": atr_val,
            "rr": rr,
            "sl_dist": sl_dist,
            "fib_zone": fib_str,
            "price": cur_price,
            "conf_count": len(tags),
        }

    raw_cands: list[dict | None] = []

    if bull_sweep and (bull_bos or bull_choch or rej["bull_rej"]):
        raw_cands.append(make_setup("SMC_SWEEP_REVERSAL", "LONG", long_tags, 2.6, 1.4))
    if bear_sweep and (bear_bos or bear_choch or rej["bear_rej"]):
        raw_cands.append(make_setup("SMC_SWEEP_REVERSAL", "SHORT", short_tags, 2.6, 1.4))

    if (bull_ob or bull_fvg) and (in_ote_bull or cur_price <= fib_050):
        raw_cands.append(make_setup("SMC_POI_PULLBACK", "LONG", long_tags, 2.5, 1.45))
    if (bear_ob or bear_fvg) and (in_ote_bear or cur_price >= fib_050):
        raw_cands.append(make_setup("SMC_POI_PULLBACK", "SHORT", short_tags, 2.5, 1.45))

    if (bull_bos or bull_choch) and flow["bull_flow"] and cur_price >= vwap_val:
        raw_cands.append(make_setup("BREAKOUT_FLOW_TREND", "LONG", long_tags, 2.4, 1.45))
    if (bear_bos or bear_choch) and flow["bear_flow"] and cur_price <= vwap_val:
        raw_cands.append(make_setup("BREAKOUT_FLOW_TREND", "SHORT", short_tags, 2.4, 1.45))

    if rej["bull_rej"] and cur_price >= vwap_val * 0.999:
        raw_cands.append(make_setup("VWAP_REJECTION_SCALP", "LONG", long_tags, 2.0, 1.3))
    if rej["bear_rej"] and cur_price <= vwap_val * 1.001:
        raw_cands.append(make_setup("VWAP_REJECTION_SCALP", "SHORT", short_tags, 2.0, 1.3))

    if len(long_tags) >= 4 and len(long_tags) > len(short_tags):
        raw_cands.append(make_setup("HIGH_CONFLUENCE_CORE", "LONG", long_tags, 2.8, 1.45))
    if len(short_tags) >= 4 and len(short_tags) > len(long_tags):
        raw_cands.append(make_setup("HIGH_CONFLUENCE_CORE", "SHORT", short_tags, 2.8, 1.45))

    if htf_bias in ("BULLISH", "MILD_BULL") and cur_price >= vwap_val and flow["bull_flow"]:
        raw_cands.append(make_setup("MOMENTUM_CONTINUATION", "LONG", long_tags, 2.3, 1.4))
    if htf_bias in ("BEARISH", "MILD_BEAR") and cur_price <= vwap_val and flow["bear_flow"]:
        raw_cands.append(make_setup("MOMENTUM_CONTINUATION", "SHORT", short_tags, 2.3, 1.4))

    if evolved["active"]:
        if len(long_tags) >= evolved["min_conf"] and (
            evolved["best_side"] in (None, "LONG") and evolved["best_session"] in (None, session_tag)
        ):
            meta_l = make_setup("SELF_EVOLVED_META", "LONG", long_tags, evolved["preferred_rr"], 1.45)
            if meta_l:
                meta_l["rr"] = evolved["preferred_rr"]
                raw_cands.append(meta_l)
        if len(short_tags) >= evolved["min_conf"] and (
            evolved["best_side"] in (None, "SHORT") and evolved["best_session"] in (None, session_tag)
        ):
            meta_s = make_setup("SELF_EVOLVED_META", "SHORT", short_tags, evolved["preferred_rr"], 1.45)
            if meta_s:
                meta_s["rr"] = evolved["preferred_rr"]
                raw_cands.append(meta_s)

    candidates = [c for c in raw_cands if c is not None]

    return {
        "candidates": candidates,
        "evolved": evolved,
        "summary": {
            "side": None,
            "strategy_name": "SCAN_HOLD",
            "setup_tag": "SCAN_HOLD",
            "confluences": f"L:{len(long_tags)}/S:{len(short_tags)}|valid:{len(candidates)}",
            "htf_bias": htf_bias,
            "session_tag": session_tag,
            "oi_val": oi_val,
            "vwap_val": vwap_val,
            "atr_val": atr_val,
            "rr": 2.4,
            "sl_dist": max(50.0, atr_val * 1.4),
            "fib_zone": fib_str,
            "price": cur_price,
        },
    }


def fetch_snapshot(conn: sqlite3.Connection, now_ist: datetime, symbol: str = "BTCUSD") -> dict | None:
    ltf_df = fetch_candles_df(symbol, LTF_RESOLUTION, 6)
    htf_df = fetch_candles_df(symbol, HTF_RESOLUTION, 12)
    if len(ltf_df) < 22:
        return None

    htf_bias = compute_htf_bias(htf_df)
    session_tag = get_ist_session(now_ist)
    oi_val = fetch_futures_oi(symbol)
    pack = build_candidate_setups(conn, ltf_df, htf_bias, session_tag, oi_val)
    pack["summary"]["symbol"] = symbol
    for c in pack["candidates"]:
        c["symbol"] = symbol
    return pack


def evaluate_cycle(conn: sqlite3.Connection, pack: dict | None, now_ist: datetime, cycle_num: int) -> str:
    if not pack:
        return "NO_CANDLES"

    summary = pack["summary"]
    candidates = pack["candidates"]
    now_ts = now_ist.timestamp()
    now_ist_str = now_ist.strftime("%Y-%m-%d %H:%M:%S")
    trade_date_ist = now_ist.strftime("%Y-%m-%d")
    cur = summary["price"]

    open_trades = conn.execute("SELECT * FROM futures_trades WHERE status = 'OPEN'").fetchall()
    cols = [d[0] for d in conn.execute("SELECT * FROM futures_trades LIMIT 1").description] if open_trades else []

    for raw in open_trades:
        t = dict(zip(cols, raw))
        side = t["side"]
        entry = float(t["entry_price"])
        sl = float(t["sl_price"])
        tp = float(t["tp_price"])
        risk_val = float(t["risk_per_unit"] or 1.0)
        risk = max(risk_val, 1.0)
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
                be_sl = round(entry + (SLIPPAGE_USD * 2.0), 2)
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
                be_sl = round(entry - (SLIPPAGE_USD * 2.0), 2)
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
            mistake_note = record_mistake_on_close(conn, t, total_pnl, win, reason, now_ts)
            conn.execute(
                """
                UPDATE futures_trades
                SET status = 'CLOSED',
                    exit_time_ist = ?,
                    exit_ts = ?,
                    exit_price = ?,
                    exit_reason = ?,
                    mistake_note = ?,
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
                    mistake_note,
                    round(pnl_per_unit, 2),
                    round(total_pnl, 2),
                    win,
                    t["id"],
                ),
            )

    cb_triggered, cb_reason = check_circuit_breaker(conn, trade_date_ist)
    still_open = conn.execute("SELECT COUNT(*) FROM futures_trades WHERE status = 'OPEN'").fetchone()[0]
    chosen_msg = "WAIT_SETUP"

    if still_open == 0 and not cb_triggered and candidates:
        leaderboard = compute_strategy_leaderboard(conn)
        rank_map = {item["strategy"]: idx for idx, item in enumerate(leaderboard)}

        if cycle_num % EXPLORE_EVERY_N_CYCLES == 0:
            ordered = sorted(candidates, key=lambda c: (-rank_map.get(c["strategy_name"], 99), -c["conf_count"]))
        else:
            ordered = sorted(candidates, key=lambda c: (rank_map.get(c["strategy_name"], 99), -c["conf_count"]))

        selected = None
        blocked_count = 0
        for cand in ordered:
            blocked, _ = is_pattern_quarantined(
                conn,
                cand["strategy_name"],
                cand["side"],
                cand["session_tag"],
                cand["htf_bias"],
                now_ts,
            )
            if blocked:
                blocked_count += 1
                continue
            selected = cand
            break

        if selected is not None:
            side = selected["side"]
            rr = float(selected["rr"])
            sl_dist = float(selected["sl_dist"])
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
                    symbol, strategy_name, side, setup_tag, confluences, htf_bias, session_tag, trade_date_ist,
                    oi_val, vwap_val, atr_val, rr_ratio, contracts, entry_time_ist, entry_ts,
                    entry_price, initial_sl_price, sl_price, tp_price, risk_per_unit, be_moved,
                    fib_zone, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'OPEN')
                """,
                (
                    selected["symbol"],
                    selected["strategy_name"],
                    side,
                    selected["setup_tag"],
                    selected["confluences"],
                    selected["htf_bias"],
                    selected["session_tag"],
                    trade_date_ist,
                    round(float(selected["oi_val"]), 2),
                    round(float(selected["vwap_val"]), 2),
                    round(float(selected["atr_val"]), 2),
                    rr,
                    CONTRACTS,
                    now_ist_str,
                    now_ts,
                    entry_price,
                    sl_price,
                    sl_price,
                    tp_price,
                    round(sl_dist, 2),
                    selected["fib_zone"],
                ),
            )
            chosen_msg = f"OPEN_{selected['strategy_name']}_{side}"
        elif blocked_count > 0:
            chosen_msg = f"FILTERED_MISTAKE({blocked_count})"

    conn.commit()
    cb_suffix = f" | CB={cb_reason}" if cb_triggered else ""
    return (
        f"{chosen_msg} | HTF={summary['htf_bias']} | {summary['session_tag']} "
        f"[{summary['confluences']}]{cb_suffix}"
    )


def write_report(conn: sqlite3.Connection, pack: dict | None, now_ist: datetime):
    now_str = now_ist.strftime("%Y-%m-%d %H:%M:%S IST")
    now_ts = now_ist.timestamp()
    trade_date_ist = now_ist.strftime("%Y-%m-%d")
    all_df = pd.read_sql_query("SELECT * FROM futures_trades ORDER BY id DESC", conn)
    closed_df = all_df[all_df["status"] == "CLOSED"].copy()
    open_df = all_df[all_df["status"] == "OPEN"].copy()
    cb_triggered, cb_reason = check_circuit_breaker(conn, trade_date_ist)
    leaderboard = compute_strategy_leaderboard(conn)
    evolved = pack.get("evolved") if pack else get_evolved_blueprint(conn)

    active_blocks = conn.execute(
        "SELECT pattern_key, scope, loss_count, net_pnl_usd, lesson FROM mistake_patterns WHERE blocked_until_ts > ? ORDER BY blocked_until_ts DESC",
        (now_ts,),
    ).fetchall()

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
        "=" * 118,
        f"BTC FUTURES SELF-LEARNING + MISTAKE GUARDRAIL + ADAPTIVE STRATEGY ENGINE ({CONTRACTS} CONTRACTS) | {now_str}",
        "=" * 118,
    ]
    if pack and pack.get("summary"):
        s = pack["summary"]
        lines.append(
            f"Market 5m/15m : Price=${s['price']:,.2f} | VWAP=${s['vwap_val']:,.2f} | "
            f"ATR14=${s['atr_val']:.1f} | HTF(15m)={s['htf_bias']} | OI={s['oi_val']:,.0f}"
        )
        lines.append(
            f"Session / Scan: {s['session_tag']} | {s['confluences']} | "
            f"CB={'PAUSED (' + cb_reason + ')' if cb_triggered else 'ACTIVE'}"
        )

    lines.extend([
        "-" * 118,
        "PNL & TRADE SUMMARY",
        "-" * 118,
        f"Total Trades  : {total_trades} (Closed: {closed_count} | Open: {open_count})",
        f"Win Trades    : {win_count} | Win PnL : +${win_pnl:,.2f}",
        f"Loss Trades   : {loss_count} | Loss PnL: -${abs(loss_pnl):,.2f}",
        f"Win Rate      : {win_rate:.2f}%",
        f"Net PnL       : ${net_pnl:+,.2f}",
        f"Evolved Rule  : {evolved.get('summary', 'N/A')}",
    ])

    lines.append("\n--- TOP 5 STRATEGIES (RANKED BY WIN RATE & PROFITABILITY SCORE) ---")
    lines.append(pd.DataFrame(leaderboard[:5]).to_string(index=False))

    lines.append("\n--- QUARANTINED / LEARNED MISTAKE PATTERNS (AVOIDED ON NEXT TRADES) ---")
    if not active_blocks:
        lines.append("No active mistake quarantines right now.")
    else:
        blk_df = pd.DataFrame(active_blocks, columns=["pattern_key", "scope", "losses", "net_pnl_usd", "lesson"])
        lines.append(blk_df.to_string(index=False))

    lines.append("\n--- OPEN TRADES (WITH SL & TP) ---")
    if open_df.empty:
        lines.append("No open trades.")
    else:
        open_view = open_df[
            ["id", "strategy_name", "side", "rr_ratio", "entry_price", "sl_price", "tp_price", "be_moved", "confluences"]
        ].rename(columns={"sl_price": "active_sl", "tp_price": "target_tp"})
        lines.append(open_view.to_string(index=False))

    lines.append("\n--- EVERY TRADE LOG (SL, TP, PNL & MISTAKE LESSON FOR EVERY TRADE) ---")
    if all_df.empty:
        lines.append("No trades recorded yet.")
    else:
        every_view = all_df[
            [
                "id",
                "status",
                "strategy_name",
                "side",
                "rr_ratio",
                "entry_price",
                "initial_sl_price",
                "sl_price",
                "tp_price",
                "exit_price",
                "exit_reason",
                "total_pnl_usd",
                "mistake_note",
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
            conn = sqlite3.connect(DB_PATH)
            try:
                pack = fetch_snapshot(conn, now_ist)
                status_str = evaluate_cycle(conn, pack, now_ist, cycle + 1)
                write_report(conn, pack, now_ist)
                cycle += 1
                price_str = f"${pack['summary']['price']:,.2f}" if pack and pack.get("summary") else "N/A"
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
