import os
import time
import json
import threading
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from flask import Flask
from google import genai
from google.genai import types

# ================= CONFIGURATION =================
PAIR = "B-XRP_USDT"
BTC_PAIR = "B-BTC_USDT"
SIGNAL_INTERVAL_SECONDS = 15 * 60  # Har exact 15 min mein signal

_fixed_inr_env = os.getenv("FIXED_USDT_INR", "").strip()
try:
    FIXED_USDT_INR = float(_fixed_inr_env) if _fixed_inr_env else None
except ValueError:
    FIXED_USDT_INR = None
FALLBACK_FUTURES_USDT_INR = 106.0  # CoinDCX Futures INR conversion rate

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
PRIMARY_GEMINI_MODEL = "gemini-3.5-flash-lite"
BACKUP_GEMINI_MODEL = "gemini-2.5-flash-lite"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
DEFAULT_TELEGRAM_CHAT_ID = "-1005997497058"  # Xrp bot signal channel ID
_raw_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
# Single ID, comma-separated IDs (channel,personal), ya env blank ho to default channel ID
TELEGRAM_CHAT_IDS = [
    cid.strip()
    for cid in (_raw_chat_id or DEFAULT_TELEGRAM_CHAT_ID).split(",")
    if cid.strip()
]

IST = timezone(timedelta(hours=5, minutes=30))
app = Flask(__name__)

# Separate Accuracy Trackers: All 15m Predictions vs High-Accuracy A+ Trades
SESSION_STATS = {
    "all_wins": 0,
    "all_total": 0,
    "aplus_wins": 0,
    "aplus_total": 0,
    "last_signal": None,
}


@app.route("/")
def health_check():
    return "CoinDCX XRP Futures Pro 15m AI Bot (v3.2 Anti-Trap) is running!", 200


# ================= COINDCX FUTURES DATA =================
def fetch_coindcx_futures_candles(pair=PAIR, resolution="5", lookback_hours=12):
    end_ts = int(time.time())
    start_ts = end_ts - int(lookback_hours * 3600)

    url = "https://public.coindcx.com/market_data/candlesticks"
    params = {
        "pair": pair,
        "from": start_ts,
        "to": end_ts,
        "resolution": str(resolution),
        "pcode": "f",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    raw = resp.json()

    candles = raw.get("data", raw) if isinstance(raw, dict) else raw
    if not candles:
        raise ValueError(f"CoinDCX se {pair} {resolution}m candles empty aayi hain.")

    df = pd.DataFrame(candles)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["time"] = pd.to_numeric(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def fetch_coindcx_live_prices():
    result = {}
    try:
        url = "https://public.coindcx.com/market_data/v3/current_prices/futures/rt"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        prices = data.get("prices", data)
        for p in (PAIR, BTC_PAIR):
            if p in prices:
                info = prices[p]
                if isinstance(info, dict):
                    val = info.get("ls") or info.get("mp")
                    if val is not None:
                        result[p] = float(val)
                else:
                    result[p] = float(info)
    except Exception:
        pass
    return result


def fetch_coindcx_futures_usdt_inr():
    if FIXED_USDT_INR is not None:
        return float(FIXED_USDT_INR)

    url = "https://api.coindcx.com/api/v1/derivatives/futures/data/conversions"
    for method in ("GET", "POST"):
        try:
            resp = (
                requests.get(url, timeout=10)
                if method == "GET"
                else requests.post(
                    url,
                    json={},
                    headers={"Content-Type": "application/json"},
                    timeout=10,
                )
            )
            if not resp.ok:
                continue
            data = resp.json()
            items = data if isinstance(data, list) else data.get("data", data.get("conversions", [data]))
            if isinstance(items, dict):
                items = [items]
            for item in items:
                if not isinstance(item, dict):
                    continue
                symbol = str(item.get("symbol") or item.get("pair") or "").upper()
                margin = str(item.get("margin_currency_short_name") or item.get("currency") or "").upper()
                if "INR" in symbol or margin == "INR":
                    for key in ("conversion_price", "rate", "price", "value"):
                        if item.get(key) is not None:
                            val = float(item[key])
                            if 70.0 <= val <= 150.0:
                                return val
        except Exception:
            continue

    return FALLBACK_FUTURES_USDT_INR


# ================= INDICATORS & STRUCTURE =================
def add_indicators(df):
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = df["atr"].replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(15.0)

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol_sum = df["volume"].rolling(48, min_periods=1).sum().replace(0, np.nan)
    df["vwap"] = ((tp * df["volume"]).rolling(48, min_periods=1).sum() / vol_sum).fillna(df["close"])
    return df


def find_support_resistance(df, current_price, window=3):
    highs = df["high"].values
    lows = df["low"].values
    swing_highs, swing_lows = [], []

    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            swing_highs.append(highs[i])
        if lows[i] == min(lows[i - window : i + window + 1]):
            swing_lows.append(lows[i])

    resistances = [h for h in swing_highs if h > current_price]
    supports = [l for l in swing_lows if l < current_price]

    nearest_res = min(resistances) if resistances else float(df["high"].tail(30).max())
    nearest_sup = max(supports) if supports else float(df["low"].tail(30).min())
    return nearest_sup, nearest_res


def detect_active_fvg(df, current_price, lookback=25):
    recent = df.tail(lookback).reset_index(drop=True)
    bull_fvg, bear_fvg = None, None

    for i in range(2, len(recent) - 1):
        c_prev2 = recent.iloc[i - 2]
        c_curr = recent.iloc[i]
        future_candles = recent.iloc[i + 1 :]

        if c_curr["low"] > c_prev2["high"]:
            gap_low, gap_high = float(c_prev2["high"]), float(c_curr["low"])
            if (future_candles["close"] >= gap_low).all():
                bull_fvg = (gap_low, gap_high)

        if c_curr["high"] < c_prev2["low"]:
            gap_low, gap_high = float(c_curr["high"]), float(c_prev2["low"])
            if (future_candles["close"] <= gap_high).all():
                bear_fvg = (gap_low, gap_high)

    fvg_bias = "NEUTRAL"
    if bull_fvg and bull_fvg[0] <= current_price <= bull_fvg[1] * 1.003:
        fvg_bias = "BULLISH_FVG_SUPPORT"
    elif bear_fvg and bear_fvg[0] * 0.997 <= current_price <= bear_fvg[1]:
        fvg_bias = "BEARISH_FVG_RESISTANCE"
    elif bull_fvg and not bear_fvg:
        fvg_bias = "BULLISH_FVG_ACTIVE"
    elif bear_fvg and not bull_fvg:
        fvg_bias = "BEARISH_FVG_ACTIVE"

    return bull_fvg, bear_fvg, fvg_bias


def analyze_1m_pressure(df_1m):
    """Body-weighted candle volume pressure (doji aur flat candles ko ignore karta hai)."""
    recent = df_1m.tail(10)
    buy_power = 0.0
    sell_power = 0.0

    for _, row in recent.iterrows():
        rng = float(row["high"]) - float(row["low"])
        diff = float(row["close"]) - float(row["open"])
        vol = float(row["volume"])
        if rng <= 0 or diff == 0 or vol <= 0:
            continue
        body_ratio = abs(diff) / rng
        weighted_vol = vol * body_ratio
        if diff > 0:
            buy_power += weighted_vol
        else:
            sell_power += weighted_vol

    total_power = buy_power + sell_power
    buy_pct = (buy_power / total_power * 100.0) if total_power > 0 else 50.0

    c1 = df_1m.iloc[-1]
    prev5 = df_1m.iloc[-6] if len(df_1m) >= 6 else df_1m.iloc[0]
    prev5_close = float(prev5["close"])
    pct_5m_change = ((float(c1["close"]) - prev5_close) / prev5_close * 100.0) if prev5_close > 0 else 0.0
    ema_1m_dir = "UP" if float(c1["ema9"]) > float(c1["ema21"]) else "DOWN"

    return {
        "buy_pressure_pct": round(buy_pct, 1),
        "ema_1m_dir": ema_1m_dir,
        "pct_5m_change": round(pct_5m_change, 3),
    }


def analyze_15m_price_action(df_15m):
    """Lagging EMA ke alawa recent 15m red/green candles check karta hai."""
    if len(df_15m) < 3:
        return "MIXED"
    curr = df_15m.iloc[-1]
    prev1 = df_15m.iloc[-2]
    prev2 = df_15m.iloc[-3]

    curr_red = float(curr["close"]) < float(curr["open"])
    prev1_red = float(prev1["close"]) < float(prev1["open"])
    prev2_red = float(prev2["close"]) < float(prev2["open"])

    curr_green = float(curr["close"]) > float(curr["open"])
    prev1_green = float(prev1["close"]) > float(prev1["open"])
    prev2_green = float(prev2["close"]) > float(prev2["open"])

    if (prev1_red and prev2_red) or (curr_red and prev1_red):
        return "BEARISH_CONSECUTIVE"
    if (prev1_green and prev2_green) or (curr_green and prev1_green):
        return "BULLISH_CONSECUTIVE"
    return "MIXED"


def analyze_btc_leader(btc_live_price=None):
    try:
        df_btc = add_indicators(fetch_coindcx_futures_candles(BTC_PAIR, resolution="5", lookback_hours=6))
        c = df_btc.iloc[-1]
        prev3 = df_btc.iloc[-4] if len(df_btc) >= 4 else df_btc.iloc[0]
        live = btc_live_price if btc_live_price else float(c["close"])
        prev3_close = float(prev3["close"])
        chg_15m = ((live - prev3_close) / prev3_close * 100.0) if prev3_close > 0 else 0.0

        if float(c["ema9"]) > float(c["ema21"]) and chg_15m >= 0.08:
            bias = "UP"
        elif float(c["ema9"]) < float(c["ema21"]) and chg_15m <= -0.08:
            bias = "DOWN"
        else:
            bias = "FLAT"

        return {"bias": bias, "chg_15m": round(chg_15m, 2), "rsi": round(float(c["rsi"]), 1)}
    except Exception:
        return {"bias": "FLAT", "chg_15m": 0.0, "rsi": 50.0}


def multi_timeframe_analysis(df_1m, df_5m, df_15m, live_price, btc_info):
    c5 = df_5m.iloc[-1]
    p5 = df_5m.iloc[-2]
    c15 = df_15m.iloc[-1]

    sup_5m, res_5m = find_support_resistance(df_5m.tail(80), live_price)
    sup_15m, res_15m = find_support_resistance(df_15m.tail(60), live_price)
    nearest_sup = max(sup_5m, sup_15m) if sup_15m < live_price else sup_5m
    nearest_res = min(res_5m, res_15m) if res_15m > live_price else res_5m

    dist_to_res_pct = ((nearest_res - live_price) / live_price * 100.0) if (live_price > 0 and nearest_res > live_price) else 0.0
    dist_to_sup_pct = ((live_price - nearest_sup) / live_price * 100.0) if (live_price > 0 and nearest_sup < live_price) else 0.0

    last_6_5m = df_5m.tail(6)
    range_30m_pct = ((float(last_6_5m["high"].max()) - float(last_6_5m["low"].min())) / live_price * 100.0) if live_price > 0 else 0.0
    is_tight_chop = range_30m_pct < 0.28

    bull_fvg, bear_fvg, fvg_bias = detect_active_fvg(df_5m, live_price)
    flow_1m = analyze_1m_pressure(df_1m)
    price_action_15m = analyze_15m_price_action(df_15m)

    # Check if active FVG is directly blocking entry within 0.15%
    bear_fvg_near_above = False
    if bear_fvg and live_price > 0:
        gap_low, gap_high = bear_fvg
        if (gap_low <= live_price <= gap_high) or (0.0 <= ((gap_low - live_price) / live_price * 100.0) <= 0.15):
            bear_fvg_near_above = True

    bull_fvg_near_below = False
    if bull_fvg and live_price > 0:
        gap_low, gap_high = bull_fvg
        if (gap_low <= live_price <= gap_high) or (0.0 <= ((live_price - gap_high) / live_price * 100.0) <= 0.15):
            bull_fvg_near_below = True

    # VWAP position with +/- 0.03% clear buffer (exact tie = AT_VWAP)
    vwap_val = float(c5["vwap"])
    vwap_diff_pct = ((live_price - vwap_val) / vwap_val * 100.0) if vwap_val > 0 else 0.0
    if vwap_diff_pct >= 0.03:
        vwap_pos = "ABOVE"
    elif vwap_diff_pct <= -0.03:
        vwap_pos = "BELOW"
    else:
        vwap_pos = "AT_VWAP"

    bull_score = 0.0
    bear_score = 0.0

    trend_15m = "UP" if float(c15["ema9"]) > float(c15["ema21"]) else "DOWN"
    if trend_15m == "UP":
        bull_score += 2.0
    else:
        bear_score += 2.0

    if price_action_15m == "BULLISH_CONSECUTIVE":
        bull_score += 2.0
    elif price_action_15m == "BEARISH_CONSECUTIVE":
        bear_score += 2.0

    if vwap_pos == "ABOVE":
        bull_score += 1.5
    elif vwap_pos == "BELOW":
        bear_score += 1.5

    if float(c5["ema9"]) > float(c5["ema21"]):
        bull_score += 1.5
    else:
        bear_score += 1.5

    if flow_1m["buy_pressure_pct"] >= 58.0:
        bull_score += 2.0
    elif flow_1m["buy_pressure_pct"] <= 42.0:
        bear_score += 2.0

    if flow_1m["ema_1m_dir"] == "UP":
        bull_score += 1.0
    else:
        bear_score += 1.0

    rsi_5m = float(c5["rsi"])
    if rsi_5m >= 52.0:
        bull_score += 1.0
    elif rsi_5m <= 48.0:
        bear_score += 1.0

    if float(c5["macd_hist"]) > float(p5["macd_hist"]):
        bull_score += 1.0
    else:
        bear_score += 1.0

    if btc_info["bias"] == "UP":
        bull_score += 2.0
    elif btc_info["bias"] == "DOWN":
        bear_score += 2.0

    if "BULLISH" in fvg_bias:
        bull_score += 1.0
    elif "BEARISH" in fvg_bias:
        bear_score += 1.0

    if bear_fvg_near_above:
        bear_score += 1.0
    if bull_fvg_near_below:
        bull_score += 1.0

    trap_warning = "NONE"
    if dist_to_res_pct <= 0.22 and trend_15m == "DOWN":
        bear_score += 2.0
        trap_warning = "RESISTANCE_TRAP_IN_DOWNTREND"
    elif dist_to_sup_pct <= 0.22 and trend_15m == "UP":
        bull_score += 2.0
        trap_warning = "SUPPORT_BOUNCE_IN_UPTREND"
    elif bear_fvg_near_above:
        trap_warning = "BEAR_FVG_OVERHEAD"
    elif bull_fvg_near_below:
        trap_warning = "BULL_FVG_BELOW"
    elif dist_to_res_pct <= 0.15:
        trap_warning = "TOO_CLOSE_TO_RESISTANCE"
    elif dist_to_sup_pct <= 0.15:
        trap_warning = "TOO_CLOSE_TO_SUPPORT"

    if bull_score == bear_score:
        if price_action_15m == "BULLISH_CONSECUTIVE":
            bull_score += 0.5
        elif price_action_15m == "BEARISH_CONSECUTIVE":
            bear_score += 0.5
        elif trend_15m == "UP":
            bull_score += 0.5
        else:
            bear_score += 0.5

    tech_dir = "UP" if bull_score > bear_score else "DOWN"
    gap = round(abs(bull_score - bear_score), 1)

    return {
        "live_price": live_price,
        "tech_direction": tech_dir,
        "bull_score": round(bull_score, 1),
        "bear_score": round(bear_score, 1),
        "score_gap": gap,
        "adx_5m": round(float(c5["adx"]), 1),
        "range_30m_pct": round(range_30m_pct, 2),
        "is_tight_chop": is_tight_chop,
        "trend_15m": trend_15m,
        "price_action_15m": price_action_15m,
        "vwap_5m": vwap_val,
        "vwap_pos": vwap_pos,
        "vwap_diff_pct": round(vwap_diff_pct, 2),
        "ema9_5m": float(c5["ema9"]),
        "ema21_5m": float(c5["ema21"]),
        "rsi_5m": rsi_5m,
        "macd_hist_5m": float(c5["macd_hist"]),
        "atr_5m": float(c5["atr"]),
        "support": nearest_sup,
        "resistance": nearest_res,
        "dist_to_sup_pct": round(dist_to_sup_pct, 2),
        "dist_to_res_pct": round(dist_to_res_pct, 2),
        "bull_fvg": bull_fvg,
        "bear_fvg": bear_fvg,
        "fvg_bias": fvg_bias,
        "bear_fvg_near_above": bear_fvg_near_above,
        "bull_fvg_near_below": bull_fvg_near_below,
        "flow_1m": flow_1m,
        "btc": btc_info,
        "trap_warning": trap_warning,
    }


# ================= GEMINI AI CONFIRMATION (WITH AUTO-RETRY) =================
def get_gemini_confirmation(snap):
    if not GEMINI_API_KEY:
        return {
            "direction": snap["tech_direction"],
            "confidence": 65,
            "reason": "Quant Anti-Trap + VWAP + 15M candles engine ke base par signal.",
            "source": "Quant Only",
        }

    prompt = f"""
You are a strict institutional crypto futures scalper predicting the NEXT 15 MINUTES direction of XRPUSDT on CoinDCX.
CRITICAL RULES:
1. NEVER chase a LONG when recent 15m candles are BEARISH_CONSECUTIVE, 5M RSI < 52, or a Bear FVG sits within 0.15% overhead.
2. NEVER chase a SHORT when recent 15m candles are BULLISH_CONSECUTIVE, 5M RSI > 48, or a Bull FVG sits within 0.15% below.
3. Treat VWAP AT_VWAP as neutral (not bullish/bearish). Note that 1M BullVol is body-weighted candle volume pressure, not raw taker delta.
4. Respect 15M candles + 15M EMA trend + 5M VWAP + BTC alignment + S/R room above everything else.
5. You MUST output either "UP" or "DOWN".

Live Futures Data:
- XRP Futures Price: ${snap['live_price']:.4f}
- Quant Bias: {snap['tech_direction']} (Bull: {snap['bull_score']} vs Bear: {snap['bear_score']})
- 15M EMA Trend: {snap['trend_15m']} | 15M Candle Flow: {snap['price_action_15m']}
- 5M VWAP: ${snap['vwap_5m']:.4f} ({snap['vwap_pos']}, {snap['vwap_diff_pct']:+.2f}%)
- 1M Body-Weighted BullVol: {snap['flow_1m']['buy_pressure_pct']}% | 1M EMA: {snap['flow_1m']['ema_1m_dir']}
- BTC 5m Leader: {snap['btc']['bias']} ({snap['btc']['chg_15m']:+.2f}%)
- 30-Min Volatility Range: {snap['range_30m_pct']}% (Tight Chop: {snap['is_tight_chop']}) | ADX: {snap['adx_5m']}
- 5M RSI: {snap['rsi_5m']:.1f} | MACD Hist: {snap['macd_hist_5m']:.6f}
- Nearest Support: ${snap['support']:.4f} ({snap['dist_to_sup_pct']}% away)
- Nearest Resistance: ${snap['resistance']:.4f} ({snap['dist_to_res_pct']}% away)
- FVG (5m): Bull {snap['bull_fvg']} | Bear {snap['bear_fvg']} ({snap['fvg_bias']})
- Blocking FVG: BearAbove={snap['bear_fvg_near_above']} | BullBelow={snap['bull_fvg_near_below']}
- Trap Warning: {snap['trap_warning']}

Return ONLY valid JSON:
{{
  "direction": "UP" or "DOWN",
  "confidence": integer between 50 and 92,
  "reason": "1-2 short sentences in simple Romanized Hindi mentioning 15m candles, VWAP/RSI, FVG/S-R room, and 1m candle pressure"
}}
"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    attempt_plan = [
        (PRIMARY_GEMINI_MODEL, 2),
        (PRIMARY_GEMINI_MODEL, 4),
        (PRIMARY_GEMINI_MODEL, 2),
        (BACKUP_GEMINI_MODEL, 0),
    ]
    last_err = None

    for idx, (model_name, wait_sec) in enumerate(attempt_plan, start=1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            raw_text = (response.text or "").strip()
            if raw_text.startswith("```"):
                lines = [ln for ln in raw_text.splitlines() if not ln.strip().startswith("```")]
                raw_text = "\n".join(lines).strip()
            result = json.loads(raw_text)
            direction = "UP" if str(result.get("direction", "")).upper() == "UP" else "DOWN"
            conf = max(50, min(92, int(result.get("confidence", 65))))
            return {
                "direction": direction,
                "confidence": conf,
                "reason": str(result.get("reason", "15m candles, VWAP/RSI aur FVG room ke base par signal.")),
                "source": f"Gemini AI ({model_name})",
            }
        except Exception as e:
            last_err = e
            print(f"[Gemini Attempt {idx} | {model_name}] Error: {type(e).__name__}: {e}", flush=True)
            if wait_sec > 0:
                time.sleep(wait_sec)

    return {
        "direction": snap["tech_direction"],
        "confidence": 60,
        "reason": f"Gemini retry fallback ({type(last_err).__name__}) - Anti-Trap Quant bias use hua.",
        "source": "Quant Fallback",
    }


# ================= STRICT A+ TRADE FILTER =================
def evaluate_trade_action(final_dir, ai_agrees, snap, rr_ratio):
    reasons_to_skip = []

    if not ai_agrees:
        reasons_to_skip.append("AI vs Quant mismatch")

    if snap["is_tight_chop"]:
        reasons_to_skip.append(f"Sideways Market (30m range {snap['range_30m_pct']}%)")

    if rr_ratio < 1.0:
        reasons_to_skip.append(f"Low R:R (1:{rr_ratio:.2f})")

    if final_dir == "UP":
        if snap["trend_15m"] != "UP":
            reasons_to_skip.append("15M Trend DOWN ke khilaaf")
        if snap["price_action_15m"] == "BEARISH_CONSECUTIVE":
            reasons_to_skip.append("15M lagataar Red candles")
        if snap["vwap_pos"] != "ABOVE":
            reasons_to_skip.append(f"VWAP clear upar nahi ({snap['vwap_pos']})")
        if snap["rsi_5m"] < 52.0:
            reasons_to_skip.append(f"5M RSI weak ({snap['rsi_5m']:.1f})")
        elif snap["rsi_5m"] > 70.0:
            reasons_to_skip.append(f"5M RSI overbought ({snap['rsi_5m']:.1f})")
        if snap["flow_1m"]["buy_pressure_pct"] < 58.0:
            reasons_to_skip.append(f"1M BullVol weak ({snap['flow_1m']['buy_pressure_pct']}%)")
        if snap["btc"]["bias"] == "DOWN":
            reasons_to_skip.append("BTC gir raha hai")
        if snap["dist_to_res_pct"] < 0.22:
            reasons_to_skip.append(f"Resistance paas ({snap['dist_to_res_pct']}%)")
        if snap["bear_fvg_near_above"]:
            reasons_to_skip.append("Upar Bear FVG resistance paas")
    else:
        if snap["trend_15m"] != "DOWN":
            reasons_to_skip.append("15M Trend UP ke khilaaf")
        if snap["price_action_15m"] == "BULLISH_CONSECUTIVE":
            reasons_to_skip.append("15M lagataar Green candles")
        if snap["vwap_pos"] != "BELOW":
            reasons_to_skip.append(f"VWAP clear neeche nahi ({snap['vwap_pos']})")
        if snap["rsi_5m"] > 48.0:
            reasons_to_skip.append(f"5M RSI strong ({snap['rsi_5m']:.1f})")
        elif snap["rsi_5m"] < 30.0:
            reasons_to_skip.append(f"5M RSI oversold ({snap['rsi_5m']:.1f})")
        if snap["flow_1m"]["buy_pressure_pct"] > 42.0:
            reasons_to_skip.append(f"1M BullVol active ({snap['flow_1m']['buy_pressure_pct']}%)")
        if snap["btc"]["bias"] == "UP":
            reasons_to_skip.append("BTC upar ja raha hai")
        if snap["dist_to_sup_pct"] < 0.22:
            reasons_to_skip.append(f"Support paas ({snap['dist_to_sup_pct']}%)")
        if snap["bull_fvg_near_below"]:
            reasons_to_skip.append("Neeche Bull FVG support paas")

    if not reasons_to_skip and snap["score_gap"] >= 5.0:
        return True, "TAKE TRADE (A+ HIGH ACCURACY)", "All Filters Aligned"

    skip_note = ", ".join(reasons_to_skip[:2]) if reasons_to_skip else "Low confluence score"
    return False, f"SKIP / WAIT ({skip_note})", skip_note


# ================= ACCURACY TRACKER =================
def evaluate_previous_signal(df_1m, current_live_usd, is_1m_data=True):
    prev = SESSION_STATS["last_signal"]
    if not prev:
        return "First Signal (v3.2 Tracking Started)"

    lookback_bars = 15 if is_1m_data else 3
    recent = df_1m.tail(lookback_bars)
    high_15m = float(recent["high"].max())
    low_15m = float(recent["low"].min())
    entry = prev["entry"]
    direction = prev["direction"]
    target = prev["target"]

    if direction == "UP":
        hit_target = high_15m >= target
        moved_right = current_live_usd > entry or hit_target
        max_move_pct = ((high_15m - entry) / entry * 100.0) if entry > 0 else 0.0
    else:
        hit_target = low_15m <= target
        moved_right = current_live_usd < entry or hit_target
        max_move_pct = ((entry - low_15m) / entry * 100.0) if entry > 0 else 0.0

    SESSION_STATS["all_total"] += 1
    if moved_right:
        SESSION_STATS["all_wins"] += 1

    if prev["is_aplus"]:
        SESSION_STATS["aplus_total"] += 1
        if moved_right:
            SESSION_STATS["aplus_wins"] += 1

    tag = "RIGHT (Target Hit)" if hit_target else ("RIGHT" if moved_right else "WRONG")
    prev_type = "A+" if prev["is_aplus"] else "Skip"

    all_acc = (SESSION_STATS["all_wins"] / SESSION_STATS["all_total"]) * 100.0
    aplus_txt = (
        f"{SESSION_STATS['aplus_wins']}/{SESSION_STATS['aplus_total']} "
        f"({SESSION_STATS['aplus_wins'] / SESSION_STATS['aplus_total'] * 100:.0f}%)"
        if SESSION_STATS["aplus_total"] > 0
        else "0/0"
    )
    return f"Last ({prev_type}): {tag} ({max_move_pct:+.2f}%) | A+ Acc: {aplus_txt} | All: {all_acc:.0f}%"


# ================= SIGNAL BUILDER & TELEGRAM =================
def generate_signal():
    df_5m = add_indicators(fetch_coindcx_futures_candles(PAIR, resolution="5", lookback_hours=12))
    df_15m = add_indicators(fetch_coindcx_futures_candles(PAIR, resolution="15", lookback_hours=36))

    is_1m_data = True
    try:
        df_1m = add_indicators(fetch_coindcx_futures_candles(PAIR, resolution="1", lookback_hours=3))
    except Exception:
        df_1m = df_5m.copy()
        is_1m_data = False

    live_prices = fetch_coindcx_live_prices()
    live_usd = live_prices.get(PAIR, float(df_1m["close"].iloc[-1]))
    btc_live = live_prices.get(BTC_PAIR)
    futures_usdt_inr = fetch_coindcx_futures_usdt_inr()

    prev_result_line = evaluate_previous_signal(df_1m, live_usd, is_1m_data)
    btc_info = analyze_btc_leader(btc_live)
    snap = multi_timeframe_analysis(df_1m, df_5m, df_15m, live_usd, btc_info)
    ai = get_gemini_confirmation(snap)

    final_dir = ai["direction"]
    ai_agrees = final_dir == snap["tech_direction"]

    expected_move = max(snap["atr_5m"] * 1.4, live_usd * 0.0022)
    sl_move = max(snap["atr_5m"] * 1.2, live_usd * 0.0018)

    if final_dir == "UP":
        raw_target = live_usd + expected_move
        target_usd = min(raw_target, snap["resistance"]) if snap["resistance"] > live_usd * 1.0002 else raw_target
        sl_usd = live_usd - sl_move
        reward_pct = ((target_usd - live_usd) / live_usd * 100.0) if live_usd > 0 else 0.0
        risk_pct = ((live_usd - sl_usd) / live_usd * 100.0) if live_usd > 0 else 0.0
        move_label = "UP TREND (LONG)"
    else:
        raw_target = live_usd - expected_move
        target_usd = max(raw_target, snap["support"]) if (0 < snap["support"] < live_usd * 0.9998) else raw_target
        sl_usd = live_usd + sl_move
        reward_pct = ((live_usd - target_usd) / live_usd * 100.0) if live_usd > 0 else 0.0
        risk_pct = ((sl_usd - live_usd) / live_usd * 100.0) if live_usd > 0 else 0.0
        move_label = "DOWN TREND (SHORT)"

    rr_ratio = (reward_pct / risk_pct) if risk_pct > 0 else 0.0
    is_aplus, action_label, _ = evaluate_trade_action(final_dir, ai_agrees, snap, rr_ratio)

    SESSION_STATS["last_signal"] = {
        "direction": final_dir,
        "entry": live_usd,
        "target": target_usd,
        "sl": sl_usd,
        "is_aplus": is_aplus,
    }

    now_ist = datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST")
    bull_fvg_txt = f"${snap['bull_fvg'][0]:.4f}-${snap['bull_fvg'][1]:.4f}" if snap["bull_fvg"] else "None"
    bear_fvg_txt = f"${snap['bear_fvg'][0]:.4f}-${snap['bear_fvg'][1]:.4f}" if snap["bear_fvg"] else "None"

    return (
        f"CoinDCX XRP Futures | Pro 15m v3.2\n"
        f"Time: {now_ist}\n"
        f"{prev_result_line}\n"
        f"------------------------------------\n"
        f"ACTION: {action_label}\n"
        f"15m Bias: {move_label}\n"
        f"AI Confidence: {ai['confidence']}% ({ai['source']})\n"
        f"------------------------------------\n"
        f"Futures Live: ${live_usd:.4f} | INR {live_usd * futures_usdt_inr:.2f}\n"
        f"Next 15m Target: ${target_usd:.4f} | INR {target_usd * futures_usdt_inr:.2f} ({reward_pct:.2f}%)\n"
        f"Stop-Loss: ${sl_usd:.4f} | INR {sl_usd * futures_usdt_inr:.2f} ({risk_pct:.2f}%)\n"
        f"R:R Ratio: 1:{rr_ratio:.2f} | Rate: INR {futures_usdt_inr:.2f}/USDT\n"
        f"------------------------------------\n"
        f"1M BullVol: {snap['flow_1m']['buy_pressure_pct']}% | BTC 5m: {snap['btc']['bias']} ({snap['btc']['chg_15m']:+.2f}%)\n"
        f"5M VWAP: ${snap['vwap_5m']:.4f} ({snap['vwap_pos']}, {snap['vwap_diff_pct']:+.2f}%)\n"
        f"15M EMA: {snap['trend_15m']} | 15M Candles: {snap['price_action_15m']}\n"
        f"30m Range: {snap['range_30m_pct']}% | 5M RSI: {snap['rsi_5m']:.1f} | ADX: {snap['adx_5m']:.1f}\n"
        f"Support: ${snap['support']:.4f} ({snap['dist_to_sup_pct']}%) | Res: ${snap['resistance']:.4f} ({snap['dist_to_res_pct']}%)\n"
        f"FVG (5m): Bull {bull_fvg_txt} | Bear {bear_fvg_txt}\n"
        f"------------------------------------\n"
        f"AI Reason: {ai['reason']}"
    )


def send_telegram(message):
    print(message, flush=True)
    if not TELEGRAM_BOT_TOKEN:
        print("[Warning] TELEGRAM_BOT_TOKEN missing hai.", flush=True)
        return
    if not TELEGRAM_CHAT_IDS:
        print("[Warning] TELEGRAM_CHAT_ID missing hai.", flush=True)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    for chat_id in TELEGRAM_CHAT_IDS:
        try:
            resp = requests.post(
                url,
                json={"chat_id": chat_id, "text": message},
                timeout=15,
            )
            if not resp.ok:
                print(f"[Telegram Error {resp.status_code} | {chat_id}] {resp.text}", flush=True)
            else:
                print(f"[Telegram OK] Sent to {chat_id}", flush=True)
        except Exception as err:
            print(f"[Telegram Exception | {chat_id}] {err}", flush=True)


def bot_loop():
    print(f"XRP Futures Pro 15m Signal Loop (v3.2 Anti-Trap) started | Chats: {TELEGRAM_CHAT_IDS}", flush=True)
    while True:
        start_t = time.time()
        try:
            signal_text = generate_signal()
            send_telegram(signal_text)
        except Exception as err:
            print(f"[Loop Error] {err}", flush=True)
        elapsed = time.time() - start_t
        time.sleep(max(10, SIGNAL_INTERVAL_SECONDS - elapsed))


if __name__ == "__main__":
    worker = threading.Thread(target=bot_loop, daemon=True)
    worker.start()
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, use_reloader=False)



