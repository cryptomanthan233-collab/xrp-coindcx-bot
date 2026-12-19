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
SIGNAL_INTERVAL_SECONDS = 15 * 60  # Har exact 15 min mein signal

_fixed_inr_env = os.getenv("FIXED_USDT_INR", "").strip()
FIXED_USDT_INR = float(_fixed_inr_env) if _fixed_inr_env else None
FALLBACK_USDT_INR = 92.30

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

IST = timezone(timedelta(hours=5, minutes=30))
app = Flask(__name__)


@app.route("/")
def health_check():
    return "CoinDCX XRP Futures 15m AI Bot is running!", 200


# ================= COINDCX DATA FUNCTIONS =================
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
        raise ValueError(f"CoinDCX se {resolution}m candles empty aayi hain.")

    df = pd.DataFrame(candles)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["time"] = pd.to_numeric(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def fetch_coindcx_live_price(pair=PAIR, fallback_price=None):
    try:
        url = "https://public.coindcx.com/market_data/v3/current_prices/futures/rt"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        prices = data.get("prices", data)
        if pair in prices:
            info = prices[pair]
            if isinstance(info, dict):
                return float(info.get("ls") or info.get("mp") or fallback_price)
            return float(info)
    except Exception:
        pass
    return fallback_price


def fetch_coindcx_usdt_inr():
    if FIXED_USDT_INR is not None:
        return float(FIXED_USDT_INR)
    try:
        resp = requests.get("https://api.coindcx.com/exchange/ticker", timeout=10)
        resp.raise_for_status()
        for item in resp.json():
            if item.get("market") == "USDTINR":
                return float(item["last_price"])
    except Exception:
        pass
    return FALLBACK_USDT_INR


# ================= TECHNICAL, S/R & FVG ANALYSIS =================
def add_indicators(df):
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return df


def find_support_resistance(df, current_price, window=3):
    highs = df["high"].values
    lows = df["low"].values
    swing_highs = []
    swing_lows = []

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
    bull_fvg = None
    bear_fvg = None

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


def technical_analysis(df_5m, df_1h, live_price):
    c5 = df_5m.iloc[-1]
    p5 = df_5m.iloc[-2]
    c1h = df_1h.iloc[-1]

    sup_5m, res_5m = find_support_resistance(df_5m.tail(80), live_price)
    sup_1h, res_1h = find_support_resistance(df_1h.tail(60), live_price)
    nearest_sup = max(sup_5m, sup_1h) if sup_1h < live_price else sup_5m
    nearest_res = min(res_5m, res_1h) if res_1h > live_price else res_5m

    bull_fvg, bear_fvg, fvg_bias = detect_active_fvg(df_5m, live_price)

    bull_score = 0
    bear_score = 0

    if c5["ema9"] > c5["ema21"]:
        bull_score += 2
    else:
        bear_score += 2

    trend_1h = "UP" if c1h["ema9"] > c1h["ema21"] else "DOWN"
    if trend_1h == "UP":
        bull_score += 2
    else:
        bear_score += 2

    if c5["rsi"] >= 50:
        bull_score += 1
    else:
        bear_score += 1

    if c5["macd_hist"] > p5["macd_hist"]:
        bull_score += 1
    else:
        bear_score += 1

    if "BULLISH" in fvg_bias:
        bull_score += 1
    elif "BEARISH" in fvg_bias:
        bear_score += 1

    if bull_score == bear_score:
        if live_price >= c5["ema9"]:
            bull_score += 1
        else:
            bear_score += 1

    tech_dir = "UP" if bull_score > bear_score else "DOWN"
    diff = abs(bull_score - bear_score)
    if diff >= 5:
        strength = "STRONG"
    elif diff >= 3:
        strength = "MODERATE"
    else:
        strength = "WEAK (Risky - Chhota Lot Rakhein)"

    return {
        "live_price": live_price,
        "tech_direction": tech_dir,
        "strength": strength,
        "bull_score": bull_score,
        "bear_score": bear_score,
        "trend_1h": trend_1h,
        "ema9_5m": float(c5["ema9"]),
        "ema21_5m": float(c5["ema21"]),
        "rsi_5m": float(c5["rsi"]),
        "macd_hist_5m": float(c5["macd_hist"]),
        "atr_5m": float(c5["atr"]),
        "support": nearest_sup,
        "resistance": nearest_res,
        "bull_fvg": bull_fvg,
        "bear_fvg": bear_fvg,
        "fvg_bias": fvg_bias,
    }


# ================= GEMINI AI CONFIRMATION =================
def get_gemini_confirmation(snapshot):
    if not GEMINI_API_KEY:
        return {
            "direction": snapshot["tech_direction"],
            "confidence": 65,
            "reason": "Gemini API key set nahi hai - technical S/R + FVG score par signal diya gaya hai.",
            "source": "Technical Only",
        }

    prompt = f"""
You are a disciplined crypto futures scalping analyst for XRPUSDT on CoinDCX.
Predict the most probable directional move for the NEXT 15 MINUTES using this live 5m + 1h data.
You MUST choose either "UP" or "DOWN" (never "NEUTRAL" or "WAIT").

Live Market Snapshot:
- Current Futures Price: ${snapshot['live_price']:.4f}
- Technical Engine Bias: {snapshot['tech_direction']} (Bull: {snapshot['bull_score']}, Bear: {snapshot['bear_score']})
- 1H Trend: {snapshot['trend_1h']}
- 5M EMA9: {snapshot['ema9_5m']:.4f} | 5M EMA21: {snapshot['ema21_5m']:.4f}
- 5M RSI(14): {snapshot['rsi_5m']:.2f} | 5M MACD Hist: {snapshot['macd_hist_5m']:.6f}
- Nearest Support: ${snapshot['support']:.4f}
- Nearest Resistance: ${snapshot['resistance']:.4f}
- Active Bullish FVG: {snapshot['bull_fvg']}
- Active Bearish FVG: {snapshot['bear_fvg']}
- FVG Context: {snapshot['fvg_bias']}

Return ONLY valid JSON with these exact keys:
{{
  "direction": "UP" or "DOWN",
  "confidence": integer between 50 and 92,
  "reason": "1-2 short sentences in simple Romanized Hindi explaining S/R, FVG, and trend"
}}
"""
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        result = json.loads(response.text.strip())
        direction = "UP" if str(result.get("direction", "")).upper() == "UP" else "DOWN"
        return {
            "direction": direction,
            "confidence": int(result.get("confidence", 65)),
            "reason": str(result.get("reason", "S/R aur FVG confluence ke base par signal.")),
            "source": f"Gemini AI ({GEMINI_MODEL})",
        }
    except Exception as e:
        return {
            "direction": snapshot["tech_direction"],
            "confidence": 60,
            "reason": f"Gemini fallback ({type(e).__name__}) - technical S/R + FVG bias use hua.",
            "source": "Technical Fallback",
        }


# ================= SIGNAL BUILDER & TELEGRAM =================
def generate_signal():
    df_5m = add_indicators(fetch_coindcx_futures_candles(PAIR, resolution="5", lookback_hours=12))
    df_1h = add_indicators(fetch_coindcx_futures_candles(PAIR, resolution="60", lookback_hours=96))

    live_usd = fetch_coindcx_live_price(PAIR, fallback_price=float(df_5m["close"].iloc[-1]))
    usdt_inr = fetch_coindcx_usdt_inr()

    snap = technical_analysis(df_5m, df_1h, live_usd)
    ai = get_gemini_confirmation(snap)

    final_dir = ai["direction"]
    expected_move = max(snap["atr_5m"] * 1.7, live_usd * 0.0025)
    sl_move = max(snap["atr_5m"] * 1.5, live_usd * 0.0022)

    if final_dir == "UP":
        raw_target = live_usd + expected_move
        target_usd = min(raw_target, snap["resistance"]) if snap["resistance"] > live_usd * 1.001 else raw_target
        sl_usd = live_usd - sl_move
        move_label = "UP TREND (LONG)"
    else:
        raw_target = live_usd - expected_move
        target_usd = max(raw_target, snap["support"]) if snap["support"] < live_usd * 0.999 else raw_target
        sl_usd = live_usd + sl_move
        move_label = "DOWN TREND (SHORT)"

    agreement = "CONFIRMED" if final_dir == snap["tech_direction"] else "AI OVERRIDE (Caution)"
    now_ist = datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST")
    bull_fvg_txt = f"${snap['bull_fvg'][0]:.4f} - ${snap['bull_fvg'][1]:.4f}" if snap["bull_fvg"] else "None"
    bear_fvg_txt = f"${snap['bear_fvg'][0]:.4f} - ${snap['bear_fvg'][1]:.4f}" if snap["bear_fvg"] else "None"

    return (
        f"CoinDCX XRP Futures | Next 15m AI Signal\n"
        f"Time: {now_ist}\n"
        f"------------------------------------\n"
        f"Prediction: {move_label}\n"
        f"Setup Quality: {snap['strength']} | {agreement}\n"
        f"AI Confidence: {ai['confidence']}% ({ai['source']})\n"
        f"------------------------------------\n"
        f"Live Price: ${live_usd:.4f} | INR {live_usd * usdt_inr:.2f}\n"
        f"Next 15m Target: ${target_usd:.4f} | INR {target_usd * usdt_inr:.2f}\n"
        f"Stop-Loss: ${sl_usd:.4f} | INR {sl_usd * usdt_inr:.2f}\n"
        f"USDT/INR Rate: {usdt_inr:.2f}\n"
        f"------------------------------------\n"
        f"Support: ${snap['support']:.4f} (INR {snap['support'] * usdt_inr:.2f})\n"
        f"Resistance: ${snap['resistance']:.4f} (INR {snap['resistance'] * usdt_inr:.2f})\n"
        f"Bullish FVG (5m): {bull_fvg_txt}\n"
        f"Bearish FVG (5m): {bear_fvg_txt}\n"
        f"1H Trend: {snap['trend_1h']} | 5M RSI: {snap['rsi_5m']:.1f}\n"
        f"------------------------------------\n"
        f"AI Reason: {ai['reason']}"
    )


def send_telegram(message):
    print(message, flush=True)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Warning] TELEGRAM_BOT_TOKEN ya TELEGRAM_CHAT_ID missing hai.", flush=True)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": message},
        timeout=15,
    )
    if not resp.ok:
        print(f"[Telegram Error {resp.status_code}] {resp.text}", flush=True)


def bot_loop():
    print("XRP 15m Signal Loop start ho gaya hai...", flush=True)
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
