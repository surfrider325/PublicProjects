"""
breakout_app_backtest.py
========================
Backtest of the ACTUAL breakout_detector.py app logic (price breakout, volume
spike, BB squeeze, flag -> composite net score + label), not the training
scorer used by breakout_event_study.py.

Vectorised replica of price_signal / volume_signal / bb_signal / pattern_signal
/ composite_score with the app's defaults (lookback 20 weeks = 100 bars,
volume threshold 2.0x, BB 20, ATR 14, consol 15). Daily bars from
C:\\market_data\\vol\\vol_panel.parquet.

Outcomes: forward log returns at 1/5/10/20 days, EXCESS over the equal-weight
cross-sectional mean that day (so market drift doesn't flatter the long side).
SEs: per-day cross-sectional mean series, Newey-West lag h; plus a
non-overlapping (every h-th day) t-stat.

Usage: python breakout_app_backtest.py [--verify]
"""
from __future__ import annotations
import sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8")
    except Exception: pass

PANEL = r"C:\market_data\vol\vol_panel.parquet"
HORIZONS = [1, 5, 10, 20]
LOOKBACK = 100  # app default lookback_weeks=20 * 5
W = {"price": 0.35, "volume": 0.25, "bb": 0.20, "pattern": 0.20}


def score_ticker(d: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    out = pd.DataFrame(index=d.index)

    # price_signal
    ph = c.shift(1).rolling(LOOKBACK).max()
    pl = c.shift(1).rolling(LOOKBACK).min()
    rng = (ph - pl).clip(lower=1e-9)
    p_bull = (c > ph) & (c.shift(1) <= ph)
    p_bear = (c < pl) & (c.shift(1) >= pl)
    p_bs = np.round((c - pl) / rng * 100).clip(0, 100)
    p_rs = np.round((ph - c) / rng * 100).clip(0, 100)

    # volume_signal
    avg = v.shift(1).rolling(20).mean().clip(lower=1)
    ratio = v / avg
    up = c > c.shift(1)
    v_bull = (ratio >= 2.0) & up
    v_bear = (ratio >= 2.0) & ~up
    vs = np.minimum(100, np.round(ratio / 4 * 100))
    v_bs = np.where(v_bull, vs, vs - 20).clip(0, 100)
    v_rs = np.where(v_bear, vs, vs - 20).clip(0, 100)

    # bb_signal
    mid = c.rolling(20).mean(); sd = c.rolling(20).std()
    upper, lower = mid + 2 * sd, mid - 2 * sd
    bw = (upper - lower) / mid * 100
    bw60max = bw.rolling(60).max()
    was_sq = bw.shift(1).rolling(4).min() < bw.shift(5).rolling(55).mean() * 0.75
    b_bull = (c > upper) & was_sq
    b_bear = (c < lower) & was_sq
    base = np.round((1 - bw / bw60max.clip(lower=1e-9)) * 100).clip(0, 100)
    b_bs = np.where(b_bull, np.maximum(base, 85), base)
    b_rs = np.where(b_bear, np.maximum(base, 85), base)

    # pattern_signal (pandas_ta atr default = RMA)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, min_periods=14).mean()
    consol_atr = atr.shift(5).rolling(15).mean()
    expn = atr / consol_atr.clip(lower=1e-9)
    cc = c.shift(5)
    prange = (cc.rolling(15).max() - cc.rolling(15).min()) / cc.rolling(15).mean() * 100
    tight = prange < 4.0
    dir_up = c > c.shift(19)
    f_bull = tight & (expn >= 1.5) & dir_up
    f_bear = tight & (expn >= 1.5) & ~dir_up
    f_s = np.where(tight, np.minimum(100, np.round(expn * 40)),
                   np.clip(np.round(50 - prange * 5), 0, 50))

    bull = p_bs * W["price"] + v_bs * W["volume"] + b_bs * W["bb"] + f_s * W["pattern"]
    bear = p_rs * W["price"] + v_rs * W["volume"] + b_rs * W["bb"] + f_s * W["pattern"]
    out["net"] = np.round(bull - bear)
    out["range_pos"] = (c - pl) / rng
    for k, s in [("p_bull", p_bull), ("p_bear", p_bear), ("v_bull", v_bull), ("v_bear", v_bear),
                 ("b_bull", b_bull), ("b_bear", b_bear), ("f_bull", f_bull), ("f_bear", f_bear)]:
        out[k] = s.astype(bool)
    out["bull_sigs"] = out[["p_bull", "v_bull", "b_bull", "f_bull"]].sum(axis=1)
    out["bear_sigs"] = out[["p_bear", "v_bear", "b_bear", "f_bear"]].sum(axis=1)
    out["breakout_level"] = ph
    out["valid"] = c.shift(1).rolling(LOOKBACK).count().eq(LOOKBACK) & bw60max.notna()
    out["sigma"] = atr / c
    return out


def label(net: pd.Series) -> pd.Series:
    bins = [-1e9, -75, -40, -10, 10, 40, 75, 1e9]
    names = ["Strong Breakdown", "Emerging Breakdown", "Watch Bear", "No Signal",
             "Watch Bull", "Emerging Breakout", "Strong Breakout"]
    # app: net>=75 strong, >=40 emerging, >=10 watch; <=-75, <=-40, <=-10
    lab = pd.Series("No Signal", index=net.index)
    lab[net >= 10] = "Watch Bull"; lab[net >= 40] = "Emerging Breakout"; lab[net >= 75] = "Strong Breakout"
    lab[net <= -10] = "Watch Bear"; lab[net <= -40] = "Emerging Breakdown"; lab[net <= -75] = "Strong Breakdown"
    return lab


def build() -> pd.DataFrame:
    p = pd.read_parquet(PANEL, columns=["ticker", "day", "Open", "High", "Low", "Close", "Volume"])
    p = p.sort_values(["ticker", "day"]).reset_index(drop=True)
    parts = []
    for t, d in p.groupby("ticker", sort=False):
        d = d.set_index("day")
        if len(d) < LOOKBACK + 70:
            continue
        s = score_ticker(d)
        lc = np.log(d["Close"])
        r1 = lc.diff()
        # split / bad-data guard: any |1d log move| > 0.4 within [t-100, t+20]
        bad = (r1.abs() > 0.4).astype(float)
        s["bad"] = (bad.rolling(LOOKBACK + 1, min_periods=1).max()
                    + bad[::-1].rolling(21, min_periods=1).max()[::-1]) > 0
        for hz in HORIZONS:
            s[f"f{hz}"] = lc.shift(-hz) - lc
        s["fwd_vol5"] = r1.abs().shift(-1)[::-1].rolling(5).mean()[::-1] / s["sigma"]
        s["c"] = d["Close"]
        # follow-through: close 5 / 10 days later vs breakout level
        s["c5"] = d["Close"].shift(-5); s["c10"] = d["Close"].shift(-10)
        s["min_c5"] = d["Close"].shift(-1)[::-1].rolling(5).min()[::-1]
        s["ticker"] = t
        parts.append(s.reset_index())
    df = pd.concat(parts, ignore_index=True)
    df = df[df["valid"] & ~df["bad"]].copy()
    for hz in HORIZONS:
        df[f"x{hz}"] = df[f"f{hz}"] - df.groupby("day")[f"f{hz}"].transform("mean")
    df["label"] = label(df["net"])
    return df


def nw_t(x: pd.Series, lag: int) -> float:
    x = x.dropna().astype(float).values
    n = len(x)
    if n < lag + 5: return np.nan
    d = x - x.mean(); s = d @ d / n
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * (d[j:] @ d[:-j]) / n
    return float(x.mean() / np.sqrt(max(s, 1e-18) / n))


def event_stats(df, mask, name):
    """Mean excess return (bps), hit rate, NW t and non-overlapping t, per horizon."""
    sub = df[mask]
    row = {"group": name, "n": len(sub), "days": sub["day"].nunique()}
    for hz in HORIZONS:
        col = f"x{hz}"
        s = sub.dropna(subset=[col])
        if len(s) < 30:
            row[f"h{hz}_bps"] = np.nan; continue
        daily = s.groupby("day")[col].mean()
        row[f"h{hz}_bps"] = round(s[col].mean() * 1e4, 1)
        row[f"h{hz}_hit"] = round((s[col] > 0).mean() * 100, 1)
        row[f"h{hz}_t"] = round(nw_t(daily, hz), 2)
        keep = set(np.array(sorted(daily.index))[::hz])
        row[f"h{hz}_NOt"] = round(nw_t(daily[[i in keep for i in daily.index]], 0), 2)
    row["fwd_vol5"] = round(sub["fwd_vol5"].mean(), 3)
    return row


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    df = build()
    print(f"\n  ticker-days: {len(df):,} | tickers {df.ticker.nunique()} | "
          f"{df.day.min().date()} -> {df.day.max().date()}")

    print("\n== 1. NET SCORE DISTRIBUTION (as the app computes it) ==")
    print(df["net"].describe(percentiles=[.01, .05, .5, .95, .99]).round(1).to_string())
    print("\n  label counts:")
    print(df["label"].value_counts().to_string())
    print(f"\n  corr(net, 100d range position) = {df[['net','range_pos']].corr().iloc[0,1]:.3f}")

    order = ["Strong Breakdown", "Emerging Breakdown", "Watch Bear", "No Signal",
             "Watch Bull", "Emerging Breakout", "Strong Breakout"]
    print("\n== 2. FORWARD EXCESS RETURNS BY APP LABEL (bps vs cross-section) ==")
    rows = [event_stats(df, df["label"] == lb, lb) for lb in order if (df["label"] == lb).sum() >= 30]
    rows.append(event_stats(df, df.index == df.index, "ALL"))
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n== 3. INDIVIDUAL SIGNAL TRIGGERS ==")
    trig = [("Price breakout (close > 100d high)", "p_bull"), ("Price breakdown", "p_bear"),
            ("Volume spike, up day", "v_bull"), ("Volume spike, down day", "v_bear"),
            ("BB squeeze -> above upper", "b_bull"), ("BB squeeze -> below lower", "b_bear"),
            ("Bull flag", "f_bull"), ("Bear flag", "f_bear")]
    rows = [event_stats(df, df[k], nm) for nm, k in trig]
    rows.append(event_stats(df, df["bull_sigs"] >= 2, ">=2 bull signals"))
    rows.append(event_stats(df, df["bear_sigs"] >= 2, ">=2 bear signals"))
    rows.append(event_stats(df, df["p_bull"] & df["v_bull"], "Price breakout + volume"))
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n== 4. BREAKOUT FOLLOW-THROUGH (price breakout events) ==")
    ev = df[df["p_bull"]].dropna(subset=["c10", "min_c5"])
    lvl = ev["breakout_level"]
    print(f"  events {len(ev):,}")
    print(f"  still above breakout level after 5d : {(ev['c5'] > lvl).mean()*100:.1f}%")
    print(f"  still above breakout level after 10d: {(ev['c10'] > lvl).mean()*100:.1f}%")
    print(f"  closed back below level within 5d   : {(ev['min_c5'] < lvl).mean()*100:.1f}%  (failed breakout)")
    evb = df[df["p_bear"]].dropna(subset=["c10", "min_c5"])
    print(f"  [breakdowns] still below level after 10d: "
          f"{(evb['c10'] < evb['c'] / (1 + 0)).mean()*100:.1f}% below entry close")

    print("\n== 5. STRATEGY: long every 'Emerging Breakout' (net>=40), hold h days, vs universe ==")
    for nm, m in [("net >= 40", df["net"] >= 40), ("net <= -40 (short)", df["net"] <= -40),
                  ("baseline: top-decile range position", df["range_pos"] >= df.groupby("day")["range_pos"].transform(lambda s: s.quantile(.9)))]:
        sgn = -1 if "short" in nm else 1
        for hz in [5, 10, 20]:
            daily = df[m].groupby("day")[f"x{hz}"].mean() * sgn
            keep = set(np.array(sorted(daily.index))[::hz])
            no = daily[[i in keep for i in daily.index]]
            sh = no.mean() / no.std(ddof=1) * np.sqrt(252 / hz) if len(no) > 5 else np.nan
            print(f"  {nm:38s} h={hz:>2d}  mean excess {daily.mean()*1e4:+7.1f} bps/trade"
                  f"  non-overlap Sharpe {sh:+.2f}  NO t {nw_t(no,0):+.2f}")

    print("\n== 6. STABILITY BY YEAR: 'Emerging Breakout' 10d excess (bps) ==")
    e = df[df["net"] >= 40].dropna(subset=["x10"])
    print(e.groupby(e["day"].dt.year)["x10"].agg(n="size", bps=lambda s: round(s.mean() * 1e4, 1),
                                                 hit=lambda s: round((s > 0).mean() * 100, 1)).to_string())
    df.drop(columns=["c", "c5", "c10", "min_c5"]).to_parquet(r"C:\market_data\app_backtest.parquet", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
