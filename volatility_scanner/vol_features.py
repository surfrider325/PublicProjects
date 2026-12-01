"""
vol_features.py
===============
Shared feature + target definitions for the 5-day volatility model.
Used by vol_model_train.py (training) and vol_scanner_app.py (live scoring),
so the two can never drift apart.

All features use daily OHLCV through day t only and are scale-free (ratios,
ranks within the ticker's own history), so a model trained on one data
source transfers to another (Massive store vs yfinance).

Target: log( RMS of daily log returns over t+1..t+5  /  RMS over t-19..t )
  -> predicted daily vol  = rms20 * exp(prediction)
  -> predicted 5-day sigma = daily vol * sqrt(5)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

H = 5
MIN_BARS = 140  # longest window (120) + slack


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    return 100 - 100 / (1 + g / l.clip(lower=1e-12))


def rms(r: pd.Series, n: int) -> pd.Series:
    return np.sqrt((r ** 2).rolling(n).mean())


def stock_features(d: pd.DataFrame) -> pd.DataFrame:
    """d: one ticker, DatetimeIndex, columns Open High Low Close Volume."""
    o, h, l, c, v = (d[k].astype(float) for k in ["Open", "High", "Low", "Close", "Volume"])
    lc = np.log(c); r = lc.diff()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, min_periods=14).mean()
    f = pd.DataFrame(index=d.index)

    # volatility state
    f["rms20"] = rms(r, 20)
    for n in [5, 10, 60, 120]:
        f[f"rms{n}_over_20"] = rms(r, n) / f["rms20"].clip(lower=1e-9)
    f["atr_over_rms"] = (atr / c) / f["rms20"].clip(lower=1e-9)
    f["park20_over_rms"] = np.sqrt((np.log(h / l) ** 2).rolling(20).mean() / (4 * np.log(2))) / f["rms20"].clip(lower=1e-9)
    f["rms20_pctile_120"] = f["rms20"].rolling(120).rank(pct=True)
    f["vol_of_vol"] = rms(r, 5).rolling(20).std() / f["rms20"].clip(lower=1e-9)
    f["skew_20"] = r.rolling(20).skew()
    f["kurt_60"] = r.rolling(60).kurt()
    f["max_abs_ret20"] = r.abs().rolling(20).max() / f["rms20"].clip(lower=1e-9)
    f["days_since_big_move"] = (r.abs() > 2.5 * f["rms20"].shift()).astype(int)
    f["days_since_big_move"] = f["days_since_big_move"].groupby(f["days_since_big_move"].cumsum()).cumcount()
    f["log_rms20"] = np.log(f["rms20"].clip(lower=1e-6))

    # bollinger / squeeze
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    bw = 4 * sd / mid
    f["bb_width_pctile"] = bw.rolling(120).rank(pct=True)
    f["squeeze_on"] = ((2 * sd) < 1.5 * atr).astype(float)
    f["bb_pctb"] = (c - (mid - 2 * sd)) / (4 * sd).clip(lower=1e-9)

    # today's bar (in vol units)
    sig = f["rms20"].clip(lower=1e-9)
    f["ret1_z"] = r / sig
    f["absret1_z"] = r.abs() / sig
    f["gap_z"] = np.log(o / c.shift()) / sig
    f["range_z"] = np.log(h / l) / sig
    f["clv"] = ((c - l) - (h - c)) / (h - l).clip(lower=1e-9)

    # trend / location (vol models care about drawdowns: leverage effect)
    for n in [5, 20, 60]:
        f[f"ret{n}_z"] = (lc - lc.shift(n)) / (sig * np.sqrt(n))
    hi100, lo100 = c.rolling(100).max(), c.rolling(100).min()
    f["rngpos_100"] = (c - lo100) / (hi100 - lo100).clip(lower=1e-9)
    f["drawdown_100"] = np.log(c / hi100)
    f["rsi14"] = _rsi(c, 14)

    # volume / liquidity
    f["vol_1_20"] = v / v.rolling(20).mean()
    f["vol_5_20"] = v.rolling(5).mean() / v.rolling(20).mean()
    f["vol_20_120"] = v.rolling(20).mean() / v.rolling(120).mean()
    f["log_dollar_vol"] = np.log((c * v).rolling(20).mean().clip(lower=1))
    f["amihud"] = np.log((r.abs() / (c * v).clip(lower=1)).rolling(20).mean().clip(lower=1e-15))
    return f


def market_features(spy: pd.DataFrame) -> pd.DataFrame:
    """SPY context, joined onto every ticker by date."""
    c = spy["Close"].astype(float); r = np.log(c).diff()
    m = pd.DataFrame(index=spy.index)
    m["spy_log_rms20"] = np.log(rms(r, 20).clip(lower=1e-6))
    m["spy_rms5_over_20"] = rms(r, 5) / rms(r, 20).clip(lower=1e-9)
    m["spy_ret5_z"] = np.log(c / c.shift(5)) / (rms(r, 20) * np.sqrt(5)).clip(lower=1e-9)
    m["spy_ret20_z"] = np.log(c / c.shift(20)) / (rms(r, 20) * np.sqrt(20)).clip(lower=1e-9)
    m["spy_drawdown_60"] = np.log(c / c.rolling(60).max())
    return m


def target(d: pd.DataFrame) -> pd.DataFrame:
    """Forward 5-day vol ratio target + forward 5-day return (for calibration)."""
    lc = np.log(d["Close"].astype(float)); r = lc.diff()
    fwd_rms = np.sqrt((r.shift(-1) ** 2)[::-1].rolling(H).mean()[::-1])
    out = pd.DataFrame(index=d.index)
    out["y"] = np.log(fwd_rms.clip(lower=1e-6) / rms(r, 20).clip(lower=1e-6))
    out["ret5_fwd"] = lc.shift(-H) - lc
    return out


def build_frame(bars: dict[str, pd.DataFrame], spy: pd.DataFrame, with_target: bool) -> pd.DataFrame:
    """bars: ticker -> daily OHLCV frame. Returns long frame (day, ticker, features[, targets])."""
    mkt = market_features(spy)
    parts = []
    for t, d in bars.items():
        d = d.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
        if len(d) < MIN_BARS:
            continue
        f = stock_features(d)
        f["close"] = d["Close"].astype(float)
        if with_target:
            f = f.join(target(d))
            # split / bad-print guard: no |1d log move| > 0.4 within [t-120, t+5]
            r = np.log(d["Close"].astype(float)).diff().abs()
            bad = (r > 0.4).astype(float)
            f["bad"] = (bad.rolling(121, min_periods=1).max()
                        + bad[::-1].rolling(H + 1, min_periods=1).max()[::-1]) > 0
        f["ticker"] = t
        parts.append(f)
    df = pd.concat(parts)
    df.index.name = "day"
    df = df.reset_index()
    mkt.index = pd.to_datetime(mkt.index).tz_localize(None)
    mkt.index.name = "day"
    df["day"] = pd.to_datetime(df["day"]).dt.tz_localize(None)
    df = df.merge(mkt.reset_index(), on="day", how="left")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    skip = {"day", "ticker", "close", "y", "ret5_fwd", "bad", "rms20"}
    return [c for c in df.columns if c not in skip]
