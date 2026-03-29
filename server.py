#!/usr/bin/env python3
"""
QuantEdge v3 — run: python server.py
Install first: python install.py
"""
from __future__ import annotations
import json, math, os, sys, time, warnings, webbrowser
from pathlib import Path
from threading import Timer
from typing import Any, Optional
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

import importlib.util

_MISSING = [
    p for p in ["flask","flask_cors","yfinance","numpy","pandas","scipy","sklearn"]
    if importlib.util.find_spec(p) is None
]

if _MISSING:
    print(f"\n❌  Missing: {', '.join(_MISSING)}\n   Run: python install.py\n")
    sys.exit(1)

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file, Response
from flask_cors import CORS
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import yfinance as yf

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & CONFIG
# ─────────────────────────────────────────────────────────────────────────────
PORT      = 5000
KEYS_FILE = Path(__file__).parent / ".keys"
NYSE_TZ   = ZoneInfo("America/New_York")
NSE_TZ    = ZoneInfo("Asia/Kolkata")

INTERVAL_MAX_DAYS = {
    "1m": 7,  "2m": 60,  "5m": 60, "15m": 60,
    "30m": 60, "1h": 730, "1d": 9999,
}

# ─────────────────────────────────────────────────────────────────────────────
# CACHE  (in-memory, no Redis needed)
# ─────────────────────────────────────────────────────────────────────────────
_cache: dict[str, tuple[float, Any]] = {}

def cache_get(k: str) -> Any:
    e = _cache.get(k)
    return e[1] if (e and e[0] > time.time()) else None

def cache_set(k: str, v: Any, ttl: int = 300):
    _cache[k] = (time.time() + ttl, v)

# ─────────────────────────────────────────────────────────────────────────────
# API KEYS
# ─────────────────────────────────────────────────────────────────────────────
_keys: dict[str, str] = {}
if KEYS_FILE.exists():
    try: _keys = json.loads(KEYS_FILE.read_text())
    except: pass

def get_key(n: str) -> str:
    return _keys.get(n.upper(), "") or os.environ.get(n.upper(), "")

# ─────────────────────────────────────────────────────────────────────────────
# SYMBOL MAPS
# ─────────────────────────────────────────────────────────────────────────────
INDIA_MAP = {
    "NIFTY":"^NSEI","NIFTY50":"^NSEI","BANKNIFTY":"^NSEBANK","SENSEX":"^BSESN",
    "RELIANCE":"RELIANCE.NS","TCS":"TCS.NS","INFY":"INFY.NS","INFOSYS":"INFY.NS",
    "HDFCBANK":"HDFCBANK.NS","ICICIBANK":"ICICIBANK.NS","WIPRO":"WIPRO.NS",
    "BAJFINANCE":"BAJFINANCE.NS","SBIN":"SBIN.NS","TATAMOTORS":"TATAMOTORS.NS",
    "TATASTEEL":"TATASTEEL.NS","ITC":"ITC.NS","AXISBANK":"AXISBANK.NS",
    "MARUTI":"MARUTI.NS","SUNPHARMA":"SUNPHARMA.NS","KOTAKBANK":"KOTAKBANK.NS",
    "LT":"LT.NS","HCLTECH":"HCLTECH.NS","TECHM":"TECHM.NS","TITAN":"TITAN.NS",
    "NTPC":"NTPC.NS","ONGC":"ONGC.NS","DRREDDY":"DRREDDY.NS","CIPLA":"CIPLA.NS",
    "ADANIPORTS":"ADANIPORTS.NS","HINDUNILVR":"HINDUNILVR.NS","NESTLEIND":"NESTLEIND.NS",
}
US_MAP = {
    "SPX":"^GSPC","S&P500":"^GSPC","SP500":"^GSPC","DOW":"^DJI","DJIA":"^DJI",
    "NASDAQ":"^IXIC","NDX":"^NDX","VIX":"^VIX","RUT":"^RUT","DXY":"DX-Y.NYB",
    "GOLD":"GC=F","OIL":"CL=F","CRUDE":"CL=F",
    "SPY":"SPY","QQQ":"QQQ","IWM":"IWM","DIA":"DIA",
    "AAPL":"AAPL","MSFT":"MSFT","NVDA":"NVDA","GOOGL":"GOOGL","AMZN":"AMZN",
    "META":"META","TSLA":"TSLA","BRK.B":"BRK-B","JPM":"JPM","V":"V","MA":"MA",
    "XOM":"XOM","LLY":"LLY","BAC":"BAC","KO":"KO","AMD":"AMD","NFLX":"NFLX",
    "UBER":"UBER","PLTR":"PLTR","ADBE":"ADBE","INTC":"INTC",
}
ALL_SYMS = [
    *[{"s":v,"n":k,"m":"IN"} for k,v in INDIA_MAP.items()],
    *[{"s":v,"n":k,"m":"US"} for k,v in US_MAP.items()],
]

def resolve(raw: str) -> str:
    c = raw.strip().upper().replace(" ","")
    if any(c.endswith(x) for x in [".NS",".BO","=F",".NYB"]) or c.startswith("^"):
        return c
    for m in [INDIA_MAP, US_MAP]:
        if c in m: return m[c]
    if not any(c.startswith(x) for x in ["^","GC","CL","DX"]):
        return c + ".NS"
    return c

def is_india(sym: str) -> bool:
    s = sym.upper()
    return s.endswith(".NS") or s.endswith(".BO") or s in {"^NSEI","^NSEBANK","^BSESN"}

# ─────────────────────────────────────────────────────────────────────────────
# DATA FETCHING  — yfinance with rock-solid column normalization
# ─────────────────────────────────────────────────────────────────────────────
def fetch_yf(symbol: str, interval: str, days: int) -> tuple[pd.DataFrame, str]:
    """Returns (DataFrame, source_description)"""
    from datetime import datetime, timedelta, timezone as tz_
    max_days = INTERVAL_MAX_DAYS.get(interval, 365)
    days     = min(days, max_days)   # hard cap — ALWAYS enforce
    end   = datetime.now(tz_.utc)
    start = end - timedelta(days=days)

    df, source = pd.DataFrame(), "yfinance"
    errors = []

    # Attempt 1: modern API
    try:
        df = yf.download(symbol, start=start, end=end, interval=interval,
                         auto_adjust=False, progress=False, multi_level_index=False)
        source = f"yfinance {yf.__version__} (direct)"
    except TypeError:
        pass
    except Exception as e:
        errors.append(str(e))

    # Attempt 2: older API fallback
    if df is None or df.empty:
        try:
            df = yf.download(symbol, start=start, end=end, interval=interval,
                             auto_adjust=False, progress=False)
            source = f"yfinance {yf.__version__} (compat)"
        except Exception as e:
            errors.append(str(e))

    if df is None or df.empty:
        raise ValueError(f"No data from yfinance for {symbol} ({interval}, {days}d). Errors: {'; '.join(errors)}")

    df = _normalize_cols(df)
    df.attrs["source"] = source
    df.attrs["symbol"] = symbol
    df.attrs["interval"] = interval
    df.attrs["days_fetched"] = days
    return df, source


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().strip().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"adj_close": "adj_close", "adjclose": "adj_close"})

    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df.reset_index()
    date_col = df.columns[0]
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"], utc=True)

    for c in ["open","high","low","close","volume"]:
        if c not in df.columns:
            df[c] = 0.0 if c == "volume" else np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = (df.dropna(subset=["open","high","low","close"])
            .pipe(lambda x: x[x["close"] > 0])
            .pipe(lambda x: x[x["high"] >= x["low"]])
            .sort_values("date")
            .reset_index(drop=True))
    df["volume"] = df["volume"].fillna(0)
    return df[["date","open","high","low","close","volume"]]


def get_quote_yf(symbol: str) -> dict:
    try:
        t  = yf.Ticker(symbol)
        fi = t.fast_info
        price = None
        for attr in ["last_price","regular_market_price","regularMarketPrice"]:
            v = getattr(fi, attr, None)
            if v and float(v) > 0:
                price = float(v); break
        if not price:
            h = t.history(period="2d")
            if not h.empty:
                price = float(h["Close"].iloc[-1])
        prev = None
        for attr in ["previous_close","regularMarketPreviousClose"]:
            v = getattr(fi, attr, None)
            if v: prev = float(v); break
        chg = ((price - prev)/prev) if (price and prev) else None
        return {"symbol":symbol,"price":price,"prev_close":prev,
                "change_pct":chg,"source":f"yfinance {yf.__version__}"}
    except Exception as e:
        return {"symbol":symbol,"price":None,"error":str(e),"source":"yfinance"}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def safe(x) -> Optional[float]:
    try:
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 8)
    except: return None

def p(s: pd.Series) -> Optional[float]:
    v = s.dropna()
    return safe(v.mean()) if len(v) > 0 else None

def cond(outcome: pd.Series, mask: pd.Series) -> Optional[float]:
    sub = outcome[mask.fillna(False)].dropna()
    return safe(sub.mean()) if len(sub) >= 5 else None

def _agg_daily(df: pd.DataFrame, tz) -> pd.DataFrame:
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"]).dt.tz_convert(tz).dt.date
    rows = []
    for d, g in df.groupby("_d"):
        g = g.sort_values("date")
        rows.append({"date": pd.Timestamp(d),
                     "open": float(g["open"].iloc[0]),
                     "high": float(g["high"].max()),
                     "low":  float(g["low"].min()),
                     "close":float(g["close"].iloc[-1]),
                     "volume":float(g["volume"].sum())})
    return pd.DataFrame(rows)

# ─────────────────────────────────────────────────────────────────────────────
# PATTERN ENGINE  — "what happened historically when setup X occurred?"
# ─────────────────────────────────────────────────────────────────────────────
SETUP_DEFS = {
    "open_eq_low": {
        "label":  "Open = Low (bullish setup)",
        "desc":   "Today's open price equals (or is within 0.05% of) the intraday low. "
                  "This means sellers tried to push lower but failed — all selling happened at the open. "
                  "Historically this is a strong bullish signal.",
        "detect": lambda r: r["open"] <= r["low"] * 1.0005,
    },
    "open_eq_high": {
        "label":  "Open = High (bearish setup)",
        "desc":   "Today's open equals the intraday high — buyers failed to push higher. "
                  "A strong bearish signal indicating sellers dominated all day.",
        "detect": lambda r: r["open"] >= r["high"] * 0.9995,
    },
    "gap_up_large": {
        "label":  "Large Gap Up (>1%)",
        "desc":   "Price opened more than 1% above yesterday's close. "
                  "Tests whether gap-up momentum continues or gets faded (gap fill).",
        "detect": lambda r: r.get("gap", 0) > 0.010,
    },
    "gap_down_large": {
        "label":  "Large Gap Down (>1%)",
        "desc":   "Price opened more than 1% below yesterday's close.",
        "detect": lambda r: r.get("gap", 0) < -0.010,
    },
    "inside_day": {
        "label":  "Inside Day (Compression)",
        "desc":   "Today's high-low range is fully inside yesterday's range. "
                  "A coiling/compression pattern — often precedes a breakout.",
        "detect": lambda r: (r.get("prev_high") and r.get("prev_low") and
                             r["high"] <= r["prev_high"] and r["low"] >= r["prev_low"]),
    },
    "strong_trend_up": {
        "label":  "Strong Trend Day Up (CVR > 0.85)",
        "desc":   "Close is in the top 15% of the day's range. "
                  "A classic strong trend day up — follow-through probability is elevated.",
        "detect": lambda r: r.get("cvr", 0.5) > 0.85,
    },
    "strong_trend_down": {
        "label":  "Strong Trend Day Down (CVR < 0.15)",
        "desc":   "Close is in the bottom 15% of the day's range. Strong trend day down.",
        "detect": lambda r: r.get("cvr", 0.5) < 0.15,
    },
    "above_avg_range": {
        "label":  "Wide Range Day (>1.5× avg)",
        "desc":   "Today's high-low range is 50% wider than the average. "
                  "Wide range days often signal volatility expansion or institutional activity.",
        "detect": lambda r: r.get("rng", 0) > r.get("_avg_rng", 1e9) * 1.5,
    },
    "narrow_range": {
        "label":  "Narrow Range Day (<0.6× avg)",
        "desc":   "Today's range is less than 60% of average. "
                  "Compression often precedes expansion — watch for breakout next session.",
        "detect": lambda r: 0 < r.get("rng", 0) < r.get("_avg_rng", 0) * 0.6,
    },
    "prev_up_strong": {
        "label":  "Strong Up Day Yesterday",
        "desc":   "Yesterday closed in the top 20% of its range with positive return. "
                  "Tests momentum continuation vs mean reversion.",
        "detect": lambda r: r.get("prev_cvr", 0.5) > 0.80 and r.get("prev_o2c", 0) > 0.005,
    },
}

def run_pattern_engine(daily: pd.DataFrame) -> dict:
    """
    For each setup, find all historical occurrences and compute:
    - forward 1-day return (next day O→C)
    - win rate
    - avg gain / avg loss
    - distribution of outcomes
    """
    if len(daily) < 20:
        return {}

    d = daily.copy().sort_values("date").reset_index(drop=True)

    # Add features
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    hl = (h - l).replace(0, np.nan)
    d["o2c"]     = (c - o) / o.replace(0, np.nan)
    d["gap"]     = o / c.shift(1) - 1
    d["rng"]     = hl / o.replace(0, np.nan)
    d["cvr"]     = (c - l) / hl
    d["prev_high"]= h.shift(1)
    d["prev_low"] = l.shift(1)
    d["prev_cvr"] = d["cvr"].shift(1)
    d["prev_o2c"] = d["o2c"].shift(1)
    avg_rng = float(d["rng"].dropna().mean())
    d["_avg_rng"] = avg_rng

    # Next-day returns (what happened AFTER the setup)
    d["fwd_o2c"]  = d["o2c"].shift(-1)   # next day open-to-close
    d["fwd_c2c"]  = d["close"].pct_change().shift(-1)  # next day close-to-close

    results = {}
    for setup_id, defn in SETUP_DEFS.items():
        try:
            mask = d.apply(defn["detect"], axis=1)
            sub  = d[mask & d["fwd_o2c"].notna()]
            n    = len(sub)
            if n < 5:
                continue

            fwd = sub["fwd_o2c"].values
            wins = fwd[fwd > 0]
            loss = fwd[fwd < 0]

            results[setup_id] = {
                "label":      defn["label"],
                "desc":       defn["desc"],
                "n":          n,
                "pct_of_days":safe(n / len(d)),
                "win_rate":   safe((fwd > 0).mean()),
                "avg_fwd_ret":safe(fwd.mean()),
                "avg_win":    safe(wins.mean()) if len(wins) else None,
                "avg_loss":   safe(loss.mean()) if len(loss) else None,
                "median_fwd": safe(float(np.median(fwd))),
                "std_fwd":    safe(fwd.std()),
                "p5":         safe(float(np.percentile(fwd, 5))),
                "p25":        safe(float(np.percentile(fwd, 25))),
                "p75":        safe(float(np.percentile(fwd, 75))),
                "p95":        safe(float(np.percentile(fwd, 95))),
                "best":       safe(float(fwd.max())),
                "worst":      safe(float(fwd.min())),
                "hist_bins":  [round(float(x)*100, 3) for x in
                               np.histogram(fwd, bins=20)[1][:-1].tolist()],
                "hist_counts":np.histogram(fwd, bins=20)[0].tolist(),
                "recent_dates": [str(d)[:10] for d in sub["date"].tail(5).tolist()],
            }
        except Exception:
            continue

    # Detect TODAY's setups (last row, no forward data needed)
    today_row = d.iloc[-1].to_dict() if len(d) > 0 else {}
    today_row["_avg_rng"] = avg_rng
    today_setups = []
    for setup_id, defn in SETUP_DEFS.items():
        try:
            if defn["detect"](today_row) and setup_id in results:
                res = results[setup_id]
                today_setups.append({
                    "setup_id":   setup_id,
                    "label":      res["label"],
                    "desc":       res["desc"],
                    "n":          res["n"],
                    "win_rate":   res["win_rate"],
                    "avg_fwd_ret":res["avg_fwd_ret"],
                    "avg_win":    res["avg_win"],
                    "avg_loss":   res["avg_loss"],
                    "p25":        res["p25"],
                    "p75":        res["p75"],
                    "signal":     "bullish" if (res["avg_fwd_ret"] or 0) > 0.002 else
                                  "bearish" if (res["avg_fwd_ret"] or 0) < -0.002 else "neutral",
                })
        except Exception:
            continue

    return {"patterns": results, "today_setups": today_setups, "avg_range": avg_rng}


# ─────────────────────────────────────────────────────────────────────────────
# CORE ANALYTICS ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def run_analytics(raw_df: pd.DataFrame, symbol: str, interval: str, source: str) -> dict:
    tz = NSE_TZ if is_india(symbol) else NYSE_TZ
    is_intra = interval not in ("1d","1wk")

    # Build daily summary
    daily = _agg_daily(raw_df, tz) if is_intra else _daily_from_bars(raw_df, tz)
    daily = daily.sort_values("date").reset_index(drop=True)
    n = len(daily)
    if n < 5:
        raise ValueError(f"Only {n} trading days — need at least 5.")

    o, h, l, c = daily["open"], daily["high"], daily["low"], daily["close"]
    hl = (h - l).replace(0, np.nan)

    daily["c2c"]   = c.pct_change()
    daily["log_r"] = np.log(c / c.shift(1))
    daily["gap"]   = o / c.shift(1) - 1
    daily["o2c"]   = (c - o) / o.replace(0, np.nan)
    daily["o2h"]   = (h - o) / o.replace(0, np.nan)
    daily["o2l"]   = (l - o) / o.replace(0, np.nan)
    daily["rng"]   = hl / o.replace(0, np.nan)
    daily["cvr"]   = (c - l) / hl
    daily["mae"]   = (l - o) / o.replace(0, np.nan)
    daily["mfe"]   = (h - o) / o.replace(0, np.nan)
    daily["is_up"] = (c > o).astype(int)
    daily["prev_c"]= c.shift(1)
    daily["prev_up"]= daily["is_up"].shift(1)
    daily["dow"]   = pd.to_datetime(daily["date"]).dt.dayofweek

    gap_up = daily["gap"] > 0.002
    gap_dn = daily["gap"] < -0.002
    daily["filled"] = np.where(
        gap_up,  (l <= daily["prev_c"]*1.001).astype(float),
        np.where(gap_dn, (h >= daily["prev_c"]*0.999).astype(float), np.nan)
    )
    daily["up_f30"] = (daily.get("f30_ret", pd.Series(np.nan, index=daily.index)) > 0).astype(int)

    c2c  = daily["c2c"].dropna()
    o2c  = daily["o2c"].dropna()
    gap_ = daily["gap"].dropna()
    rng_ = daily["rng"].dropna()
    log_r= daily["log_r"].dropna()

    # ── Volatility ─────────────────────────────────────────────────────────
    rv_ann    = safe(log_r.std() * np.sqrt(252))
    rv21      = (log_r.rolling(21).std() * np.sqrt(252)).dropna()
    latest_rv = safe(rv21.iloc[-1]) if len(rv21) > 0 else rv_ann
    vol_regime= ("compressed" if (latest_rv or 0) < (rv_ann or 0)*0.7
                 else "expanded" if (latest_rv or 0) > (rv_ann or 0)*1.4
                 else "normal")
    pk = (1/(4*np.log(2))) * (np.log(h/l)**2)
    rv_pk = safe(np.sqrt(pk.replace([np.inf,-np.inf],np.nan).dropna().mean()*252))
    tr    = pd.concat([h-l,(h-daily["prev_c"]).abs(),(l-daily["prev_c"]).abs()],axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # ── Regime ─────────────────────────────────────────────────────────────
    ma50   = c.rolling(50).mean()
    above  = (c > ma50).astype(int).rolling(20).sum().fillna(10)
    trend_series = ["bull" if v>=15 else "bear" if v<=5 else "neutral" for v in above]
    day_types    = _classify_days(daily)

    # ── Clustering ─────────────────────────────────────────────────────────
    clustering = _cluster(daily)

    # ── HMM ────────────────────────────────────────────────────────────────
    hmm = _try_hmm(log_r)

    # ── Distribution ───────────────────────────────────────────────────────
    def dist(s: pd.Series) -> dict:
        a = s.dropna().values
        if len(a) < 5: return {}
        sig = float(a.std())
        return {
            "mean":safe(a.mean()), "median":safe(float(np.median(a))),
            "std":safe(sig), "skew":safe(float(stats.skew(a))),
            "kurt":safe(float(stats.kurtosis(a))),
            "pcts":{f"p{p}":safe(float(np.percentile(a,p))) for p in [1,5,10,25,50,75,90,95,99]},
            "tail_1s":safe((np.abs(a)>sig).mean()),
            "tail_2s":safe((np.abs(a)>2*sig).mean()),
            "tail_3s":safe((np.abs(a)>3*sig).mean()),
            "n":len(a),
        }

    def hist(s: pd.Series) -> dict:
        a = s.dropna().values
        if len(a)<10: return {}
        cnt, edges = np.histogram(a, bins=50)
        ctr = ((edges[:-1]+edges[1:])/2).tolist()
        mu, sig = float(a.mean()), max(float(a.std()),1e-9)
        pdf = (stats.norm.pdf(ctr,mu,sig)*len(a)*(edges[1]-edges[0])).tolist()
        return {"bins":ctr,"counts":cnt.tolist(),"normal":pdf,"mu":mu,"sigma":sig}

    # ── ToD (intraday only) ────────────────────────────────────────────────
    tod = {}
    if is_intra and len(raw_df) > 20:
        tod = _time_of_day(raw_df, tz)

    # ── Seasonality ────────────────────────────────────────────────────────
    daily["month"] = pd.to_datetime(daily["date"]).dt.month
    m_agg   = daily.groupby("month")["c2c"].agg(["mean","std","count"]).reset_index()
    dow_agg = daily.groupby("dow")["c2c"].agg(["mean","std","count"]).reset_index()

    # ── Pattern engine ─────────────────────────────────────────────────────
    patterns = run_pattern_engine(daily)

    # ── Dates ──────────────────────────────────────────────────────────────
    dates_str = [str(d)[:10] for d in daily["date"].tolist()]

    return {
        "symbol":    symbol,
        "interval":  interval,
        "source":    source,
        "n_days":    n,
        "date_range":{"start":dates_str[0],"end":dates_str[-1]},

        "returns": {
            "n_days":          n,
            "pct_up_days":     p(daily["is_up"]),
            "o2c_mean":        safe(o2c.mean()),      "o2c_std":   safe(o2c.std()),
            "o2h_mean":        safe(daily["o2h"].dropna().mean()),
            "o2l_mean":        safe(daily["o2l"].dropna().mean()),
            "c2c_mean":        safe(c2c.mean()),       "c2c_std":   safe(c2c.std()),
            "gap_mean":        safe(gap_.mean()),      "gap_std":   safe(gap_.std()),
            "mae_mean":        safe(daily["mae"].dropna().mean()),
            "mfe_mean":        safe(daily["mfe"].dropna().mean()),
            "range_mean":      safe(rng_.mean()),      "range_std": safe(rng_.std()),
            "cvr_mean":        safe(daily["cvr"].dropna().mean()),
            "pct_close_top_q": p((daily["cvr"]>0.75).astype(int)),
            "pct_close_bot_q": p((daily["cvr"]<0.25).astype(int)),
            "pct_open_is_low": p((o==l).astype(int)),
            "pct_open_is_high":p((o==h).astype(int)),
            "dates": dates_str,
            "closes":  [safe(x) for x in c.tolist()],
            "opens":   [safe(x) for x in o.tolist()],
            "highs":   [safe(x) for x in h.tolist()],
            "lows":    [safe(x) for x in l.tolist()],
            "volumes": [safe(x) for x in daily["volume"].tolist()],
            "c2c_series":[safe(x) for x in daily["c2c"].tolist()],
            "o2c_series":[safe(x) for x in daily["o2c"].tolist()],
            "gap_series":[safe(x) for x in daily["gap"].tolist()],
        },

        "volatility": {
            "rv_ann":       rv_ann,        "rv_parkinson": rv_pk,
            "atr14_mean":   safe(atr14.dropna().mean()),
            "atr14_pct":    safe((atr14/c).dropna().mean()),
            "tail_1s":      safe((log_r.abs()>log_r.std()).mean()),
            "tail_2s":      safe((log_r.abs()>2*log_r.std()).mean()),
            "tail_3s":      safe((log_r.abs()>3*log_r.std()).mean()),
            "vol_regime":   vol_regime,
            "vol_autocorr1":safe(log_r.abs().autocorr(1)),
            "rv21_series":  [safe(x) for x in rv21.tolist()],
        },

        "distribution": {
            "c2c":dist(c2c), "o2c":dist(o2c), "gap":dist(gap_), "range":dist(rng_),
            "c2c_hist":hist(c2c), "o2c_hist":hist(o2c),
            "monthly": {"months":m_agg["month"].tolist(),
                        "avg":[safe(x) for x in m_agg["mean"].tolist()],
                        "n":m_agg["count"].tolist()},
            "weekday": {"days":dow_agg["dow"].tolist(),
                        "avg":[safe(x) for x in dow_agg["mean"].tolist()],
                        "n":dow_agg["count"].tolist()},
        },

        "probabilities": {
            "p_green":           p(daily["is_up"]),
            "p_green_gap_up":    cond(daily["is_up"], gap_up),
            "p_green_gap_dn":    cond(daily["is_up"], gap_dn),
            "p_fill_gap_up":     cond(daily["filled"].fillna(-1).eq(1).astype(int), gap_up),
            "p_fill_gap_dn":     cond(daily["filled"].fillna(-1).eq(1).astype(int), gap_dn),
            "p_close_top_q":     p((daily["cvr"]>0.75).astype(int)),
            "p_close_bot_q":     p((daily["cvr"]<0.25).astype(int)),
            "p_green_after_up":  cond(daily["is_up"], daily["prev_up"]==1),
            "p_green_after_dn":  cond(daily["is_up"], daily["prev_up"]==0),
            "p_green_mon":       cond(daily["is_up"], daily["dow"]==0),
            "p_green_fri":       cond(daily["is_up"], daily["dow"]==4),
            "gap_matrix":        _gap_matrix(daily),
        },

        "regime": {
            "dates":         dates_str,
            "trend_series":  trend_series,
            "day_types":     day_types,
            "latest_trend":  trend_series[-1] if trend_series else "unknown",
            "vol_regime":    vol_regime,
            "latest_day":    day_types[-1] if day_types else "unknown",
            "day_type_counts":{k:day_types.count(k) for k in set(day_types)},
        },

        "clustering": clustering,
        "hmm":        hmm,
        "time_of_day":tod,
        "patterns":   patterns,
    }


def _daily_from_bars(df: pd.DataFrame, tz) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.tz_convert(tz).dt.date
    agg = d.groupby("date").agg(
        open=("open","first"), high=("high","max"),
        low=("low","min"), close=("close","last"), volume=("volume","sum")
    ).reset_index()
    agg["date"] = pd.to_datetime(agg["date"])
    return agg


def _gap_matrix(d: pd.DataFrame) -> list:
    thr = [-0.03,-0.02,-0.01,-0.005,0,0.005,0.01,0.02,0.03]
    out = []
    for i in range(len(thr)-1):
        lo,hi = thr[i],thr[i+1]
        sub = d[d["gap"].between(lo,hi)]
        if len(sub)<3: continue
        out.append({"range":f"{lo*100:.1f}% to {hi*100:.1f}%","n":len(sub),
                    "p_fill":safe(sub["filled"].dropna().mean()),
                    "p_green":safe(sub["is_up"].mean()),
                    "avg_o2c":safe(sub["o2c"].mean())})
    return out


def _classify_days(d: pd.DataFrame) -> list:
    out = []
    for _, row in d.iterrows():
        cvr = row.get("cvr",0.5) if not pd.isna(row.get("cvr",np.nan)) else 0.5
        g   = row.get("gap",0)   if not pd.isna(row.get("gap",np.nan)) else 0
        up  = bool(row.get("is_up",0))
        if abs(g)>0.005:  out.append("gap_go" if (g>0)==up else "gap_rev")
        elif cvr>0.80:    out.append("trend_up")
        elif cvr<0.20:    out.append("trend_down")
        elif 0.40<cvr<0.60: out.append("balanced")
        elif cvr>=0.60:   out.append("weak_bull")
        else:             out.append("weak_bear")
    return out


def _cluster(d: pd.DataFrame) -> dict:
    feat = d[["o2c","rng","cvr"]].dropna()
    if len(feat)<25: return {}
    try:
        nc = min(6, len(feat)//5)
        X  = StandardScaler().fit_transform(feat.values)
        km = KMeans(n_clusters=nc, n_init=10, random_state=42, max_iter=100)
        lbl= km.fit_predict(X)
        archetypes = []
        for ci in range(nc):
            m = feat.iloc[lbl==ci]
            ao2c=float(m["o2c"].mean()); acvr=float(m["cvr"].mean()); arng=float(m["rng"].mean())
            med = float(feat["rng"].median())
            tag=("Strong Bull" if ao2c>0.008 and acvr>0.70
                 else "Strong Bear" if ao2c<-0.008 and acvr<0.30
                 else "Volatile"   if arng>med*1.3
                 else "Mild Bull"  if ao2c>0.001
                 else "Mild Bear"  if ao2c<-0.001
                 else "Balanced")
            archetypes.append({"label":tag,"n":int((lbl==ci).sum()),
                               "pct":round((lbl==ci).mean()*100,1),
                               "avg_o2c":safe(ao2c),"avg_rng":safe(arng),"avg_cvr":safe(acvr)})
        return {"archetypes":sorted(archetypes,key=lambda x:x["pct"],reverse=True),"n":nc}
    except: return {}


def _try_hmm(log_r: pd.Series) -> dict:
    if len(log_r)<100: return {}
    try:
        from hmmlearn.hmm import GaussianHMM
        X = log_r.values.reshape(-1,1)
        m = GaussianHMM(n_components=3,covariance_type="full",n_iter=100,random_state=42)
        m.fit(X)
        states=m.predict(X)
        vols=[float(np.sqrt(m.covars_[i,0,0])*np.sqrt(252)) for i in range(3)]
        order=np.argsort(vols); names=["Low Vol","Mid Vol","High Vol"]
        return {"states":[{"name":names[i],"vol":safe(vols[order[i]]),"freq":safe((states==order[i]).mean())} for i in range(3)],
                "current":names[np.argsort(vols).tolist().index(int(states[-1]))]}
    except ImportError: return {}
    except: return {}


def _time_of_day(df: pd.DataFrame, tz) -> dict:
    if len(df)<20: return {}
    try:
        d = df.copy()
        d["ts"]   = pd.to_datetime(d["date"]).dt.tz_convert(tz)
        d["day"]  = d["ts"].dt.date
        d["min"]  = d["ts"].dt.strftime("%H:%M")
        d["ret"]  = d.groupby("day")["close"].pct_change()
        d["rng"]  = (d["high"]-d["low"])/d["open"].replace(0,np.nan)
        agg = d.groupby("min").agg(
            avg_ret=("ret","mean"), avg_rng=("rng","mean"),
            pct_up=("ret",lambda x:(x>0).mean()), n=("ret","count")
        ).reset_index()
        return {"minutes":agg["min"].tolist(),
                "avg_ret":[safe(x) for x in agg["avg_ret"]],
                "avg_rng":[safe(x) for x in agg["avg_rng"]],
                "pct_up": [safe(x) for x in agg["pct_up"]],
                "n":agg["n"].tolist()}
    except: return {}


def live_inference(symbol: str, session_ret: float, minutes: int) -> dict:
    key = f"ctx:{symbol}"
    daily = cache_get(key)
    if daily is None:
        try:
            df, _ = fetch_yf(symbol, "1d", 365)
            daily = _daily_from_bars(df, NSE_TZ if is_india(symbol) else NYSE_TZ)
            daily["o2c"] = (daily["close"]-daily["open"])/daily["open"].replace(0,np.nan)
            daily["is_up"]=(daily["close"]>daily["open"]).astype(int)
            cache_set(key, daily, ttl=3600)
        except: return {}

    o2c   = daily["o2c"].dropna()
    if len(o2c)<20: return {}
    mu, sig = float(o2c.mean()), float(o2c.std())
    z       = safe((session_ret-mu)/sig) if sig>0 else 0
    rank    = safe((o2c<session_ret).mean())
    p_base  = float(daily["is_up"].mean())

    green = daily[daily["is_up"]==1]["o2c"].dropna()
    red   = daily[daily["is_up"]==0]["o2c"].dropna()
    if len(green)>10 and len(red)>10 and sig>0:
        frac = max(minutes/390, 0.05)
        proj = session_ret/frac
        lg   = float(stats.norm.pdf(proj,green.mean(),max(green.std(),1e-4)))
        lr   = float(stats.norm.pdf(proj,red.mean(),  max(red.std(), 1e-4)))
        d    = lg*p_base + lr*(1-p_base)
        p_g  = max(0.02, min(0.98, (lg*p_base/d) if d>0 else p_base))
    else:
        p_g = p_base

    abs_z   = abs(z or 0)
    p_trend = min(0.85, 0.28*(1+abs_z))
    lines   = [
        f"Current move {session_ret*100:+.2f}% = {(z or 0):+.1f}σ vs historical distribution",
        f"Probability of green close: {p_g*100:.0f}%",
        f"Trend day probability: {p_trend*100:.0f}%",
    ]
    if abs_z>2:
        lines.append(f"⚠ Move exceeds 2σ — only {(1-stats.norm.cdf(abs_z))*100:.1f}% of sessions extend further")
    return {"session_pct":safe(session_ret*100),"zscore":z,"pct_rank":rank,
            "p_green":safe(p_g),"p_trend":safe(p_trend),"p_reversion":safe(1-p_trend),
            "minutes":minutes,"lines":lines}


def monte_carlo(symbol: str, n: int, horizon: int, method: str) -> dict:
    key = f"mc:{symbol}:{n}:{horizon}:{method}"
    cached = cache_get(key)
    if cached: return cached
    try:
        df, _ = fetch_yf(symbol,"1d",730)
        daily = _daily_from_bars(df, NSE_TZ if is_india(symbol) else NYSE_TZ)
        c2c   = np.log(daily["close"]/daily["close"].shift(1)).dropna().values
        q     = get_quote_yf(symbol)
        S0    = float(q.get("price") or daily["close"].iloc[-1])
    except Exception as e:
        return {"error":str(e)}
    rng = np.random.default_rng(42)
    paths = np.zeros((n,horizon+1)); paths[:,0]=S0
    shocks = (rng.normal(c2c.mean(),c2c.std(),(n,horizon)) if method=="gbm"
              else rng.choice(c2c,size=(n,horizon),replace=True))
    for t in range(horizon):
        paths[:,t+1]=paths[:,t]*np.exp(shocks[:,t])
    end_ret = (paths[:,-1]-S0)/S0
    pcts = {f"p{p}":np.percentile(paths,p,axis=0).tolist() for p in [5,25,50,75,95]}
    v95  = float(np.percentile(end_ret,5))
    r = {"method":method,"horizon":horizon,"n":n,"price":S0,"percentiles":pcts,
         "sample_paths":paths[:8].tolist(),"prob_up":safe((end_ret>0).mean()),
         "exp_ret":safe(end_ret.mean()),"var_95":safe(v95),
         "cvar_95":safe(end_ret[end_ret<=v95].mean())}
    cache_set(key,r,ttl=600)
    return r


# ─────────────────────────────────────────────────────────────────────────────
# FLASK
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

@app.route("/")
def index():
    return send_file("dashboard.html")

@app.route("/api/health")
def health():
    return jsonify({"status":"ok","version":"3.0",
                    "yfinance":getattr(yf,"__version__","?"),
                    "pandas":pd.__version__,"numpy":np.__version__})

@app.route("/api/search")
def search():
    q = request.args.get("q","").upper()
    return jsonify({"results":[x for x in ALL_SYMS
                                if q in x["s"].upper() or q in x["n"].upper()][:12]})

@app.route("/api/resolve/<path:raw>")
def resolve_route(raw):
    sym = resolve(raw)
    return jsonify({"symbol":sym,"market":"IN" if is_india(sym) else "US"})

@app.route("/api/config/keys", methods=["GET"])
def get_keys():
    KNAMES = ["ALPHA_VANTAGE_API_KEY","ALPACA_API_KEY","ALPACA_SECRET_KEY",
              "DHAN_CLIENT_ID","DHAN_ACCESS_TOKEN"]
    def mask(v): return v[:4]+"***"+v[-2:] if len(v)>6 else ("***" if v else "")
    return jsonify({"keys":[{"key":k,"has_value":bool(get_key(k)),
                              "masked":mask(get_key(k))} for k in KNAMES]})

@app.route("/api/config/keys", methods=["POST"])
def save_keys():
    data    = request.json or {}
    persist = data.pop("persist", True)
    mapping = {"ALPHA_VANTAGE_API_KEY":data.get("alpha_vantage_api_key"),
               "ALPACA_API_KEY":data.get("alpaca_api_key"),
               "ALPACA_SECRET_KEY":data.get("alpaca_secret_key"),
               "DHAN_CLIENT_ID":data.get("dhan_client_id"),
               "DHAN_ACCESS_TOKEN":data.get("dhan_access_token")}
    saved = []
    for k,v in mapping.items():
        if v is not None:
            if v.strip(): _keys[k]=v.strip(); saved.append(k)
            else: _keys.pop(k,None)
    if persist:
        try: KEYS_FILE.write_text(json.dumps(_keys,indent=2))
        except Exception as e: return jsonify({"status":"memory_only","error":str(e),"saved":saved})
    return jsonify({"status":"ok","saved":saved})

@app.route("/api/quote/<symbol>")
def quote_route(symbol):
    sym = resolve(symbol)
    k   = f"quote:{sym}"
    cached = cache_get(k)
    if cached: return jsonify(cached)
    q = get_quote_yf(sym)
    cache_set(k, q, ttl=10)
    return jsonify(q)

@app.route("/api/analytics/<symbol>")
def analytics_route(symbol):
    sym      = resolve(symbol)
    interval = request.args.get("interval","1d")
    days     = int(request.args.get("days",365))
    from_d   = request.args.get("from_date") or None
    to_d     = request.args.get("to_date")   or None
    use_cache= request.args.get("cache","true")=="true"

    # HARD CAP — enforce on server side regardless of what client sends
    max_days = INTERVAL_MAX_DAYS.get(interval, 365)
    days     = min(days, max_days)

    ck = f"analytics:{sym}:{interval}:{days}:{from_d}:{to_d}"
    if use_cache:
        cached = cache_get(ck)
        if cached:
            return jsonify(cached)

    try:
        raw, source = fetch_yf(sym, interval, days)
    except Exception as e:
        return jsonify({"error":str(e),"symbol":sym}), 502

    if raw.empty:
        return jsonify({"error":f"No data for {sym}"}), 404

    raw["date"] = pd.to_datetime(raw["date"], utc=True)
    if from_d: raw = raw[raw["date"] >= pd.to_datetime(from_d, utc=True)]
    if to_d:   raw = raw[raw["date"] <= pd.to_datetime(to_d,   utc=True)+pd.Timedelta(days=1)]

    if len(raw) < 5:
        return jsonify({"error":"Not enough data in selected date range"}), 404

    try:
        result = run_analytics(raw, sym, interval, source)
        result["effective_days"] = days
        result["max_days_for_interval"] = max_days
    except Exception as e:
        import traceback
        return jsonify({"error":str(e),"detail":traceback.format_exc()[-600:]}), 500

    cache_set(ck, result, ttl=300)
    return jsonify(result)

@app.route("/api/live/<symbol>")
def live_route(symbol):
    sym   = resolve(symbol)
    s_ret = float(request.args.get("session_ret",0))
    mins  = int(request.args.get("minutes",60))
    return jsonify(live_inference(sym, s_ret, mins))

@app.route("/api/montecarlo/<symbol>")
def mc_route(symbol):
    sym    = resolve(symbol)
    n      = int(request.args.get("n",1000))
    horizon= int(request.args.get("horizon",21))
    method = request.args.get("method","bootstrap")
    r      = monte_carlo(sym,n,horizon,method)
    return (jsonify(r),502) if "error" in r else jsonify(r)


if __name__=="__main__":
    print(f"\n{'='*52}\n  QuantEdge v3  —  http://localhost:{PORT}\n  Press Ctrl+C to stop\n{'='*52}\n")
    Timer(1.2, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)
