"""
indicator_lab.py
================
How much REAL out-of-sample accuracy do ~50 standard technical indicators have,
singly and combined in a model?

Design (the parts that keep this honest):
  * every feature uses data through day t only; targets are t+1..t+h
  * features are cross-sectionally ranked per day -> the model must pick
    stocks relative to each other, not time the market
  * targets are EXCESS returns vs the equal-weight universe, plus forward vol
  * walk-forward: expanding train, 6-month test blocks, 20-trading-day purge
  * metrics are per-day rank IC (Spearman) with Newey-West t, top-minus-bottom
    decile spread, AUC on sign
  * a shuffled-label run gives the null: what "accuracy" looks like by luck
  * single-indicator scan reports how many pass |t|>2 vs how many luck predicts

Usage: python indicator_lab.py
"""
from __future__ import annotations
import sys, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8")
    except Exception: pass

sys.path.insert(0, r"C:\Users\rcsch\OneDrive\Documents\python")
import breakout_app_backtest as app

PANEL = r"C:\market_data\vol\vol_panel.parquet"
OUT = r"C:\market_data\indicator_lab"
PURGE = 20


def rsi(c, n):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    return 100 - 100 / (1 + g / l.clip(lower=1e-12))


def features(d: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (d[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    lc = np.log(c); r = lc.diff()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, min_periods=14).mean()
    f = pd.DataFrame(index=d.index)
    # momentum / reversal
    for n in [1, 2, 5, 10, 20, 60, 120]:
        f[f"ret_{n}"] = lc - lc.shift(n)
    f["mom_120_20"] = f["ret_120"] - f["ret_20"]
    # trend / location
    for n in [20, 50, 100]:
        ma = c.rolling(n).mean()
        f[f"dist_ma{n}"] = (c - ma) / atr
        hi, lo = c.rolling(n).max(), c.rolling(n).min()
        f[f"rngpos_{n}"] = (c - lo) / (hi - lo).clip(lower=1e-9)
    f["ma20_slope"] = c.rolling(20).mean().pct_change(5)
    f["ma50_slope"] = c.rolling(50).mean().pct_change(10)
    f["ma20_over_50"] = c.rolling(20).mean() / c.rolling(50).mean() - 1
    f["days_since_hi100"] = c.rolling(100).apply(lambda x: 99 - np.argmax(x), raw=True)
    f["days_since_lo100"] = c.rolling(100).apply(lambda x: 99 - np.argmin(x), raw=True)
    # oscillators
    f["rsi2"], f["rsi14"] = rsi(c, 2), rsi(c, 14)
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    f["stoch_k"] = (c - lo14) / (hi14 - lo14).clip(lower=1e-9)
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9).mean()) / atr
    f["williams_r20"] = (h.rolling(20).max() - c) / (h.rolling(20).max() - l.rolling(20).min()).clip(lower=1e-9)
    # bollinger / squeeze
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (mid - 2 * sd)) / (4 * sd).clip(lower=1e-9)
    bw = 4 * sd / mid
    f["bb_width"] = bw
    f["bb_width_pctile"] = bw.rolling(120).rank(pct=True)
    kc = 1.5 * atr
    f["squeeze_on"] = ((2 * sd) < kc).astype(float)
    # volatility
    f["atr_pct"] = atr / c
    for n in [5, 20, 60]:
        f[f"rv_{n}"] = r.rolling(n).std()
    f["rv_5_20"] = f["rv_5"] / f["rv_20"].clip(lower=1e-9)
    f["rv_20_60"] = f["rv_20"] / f["rv_60"].clip(lower=1e-9)
    f["vol_of_vol"] = f["rv_5"].rolling(20).std() / f["rv_20"].clip(lower=1e-9)
    f["skew_20"] = r.rolling(20).skew()
    f["kurt_60"] = r.rolling(60).kurt()
    # today's bar
    f["gap"] = np.log(o / c.shift()) / (atr / c)
    f["range_atr"] = (h - l) / atr
    f["clv"] = ((c - l) - (h - c)) / (h - l).clip(lower=1e-9)
    f["upper_wick"] = (h - np.maximum(o, c)) / (h - l).clip(lower=1e-9)
    f["lower_wick"] = (np.minimum(o, c) - l) / (h - l).clip(lower=1e-9)
    f["intraday_ret"] = np.log(c / o) / (atr / c)
    f["up_streak"] = (r > 0).astype(int).groupby((r <= 0).cumsum()).cumsum()
    # volume
    f["vol_1_20"] = v / v.rolling(20).mean()
    f["vol_5_20"] = v.rolling(5).mean() / v.rolling(20).mean()
    f["vol_20_120"] = v.rolling(20).mean() / v.rolling(120).mean()
    f["dollar_vol"] = np.log((c * v).rolling(20).mean().clip(lower=1))
    obv = (np.sign(r).fillna(0) * v).cumsum()
    f["obv_slope20"] = (obv - obv.shift(20)) / v.rolling(20).sum()
    f["amihud"] = (r.abs() / (c * v).clip(lower=1)).rolling(20).mean() * 1e9
    f["updown_vol"] = (v.where(r > 0, 0).rolling(20).sum() /
                       v.where(r < 0, 0).rolling(20).sum().clip(lower=1))
    # the app's own composite, for comparison
    f["app_net"] = app.score_ticker(d)["net"]
    return f


def build() -> tuple[pd.DataFrame, list[str], list[str]]:
    p = pd.read_parquet(PANEL, columns=["ticker", "day", "Open", "High", "Low", "Close", "Volume"])
    p = p.sort_values(["ticker", "day"])
    parts = []
    for t, d in p.groupby("ticker", sort=False):
        d = d.set_index("day")
        if len(d) < 200:
            continue
        f = features(d)
        lc = np.log(d["Close"]); r = lc.diff()
        bad = (r.abs() > 0.4).astype(float)
        f["bad"] = (bad.rolling(121, min_periods=1).max()
                    + bad[::-1].rolling(21, min_periods=1).max()[::-1]) > 0
        f["y5"] = lc.shift(-5) - lc
        f["y20"] = lc.shift(-20) - lc
        # forward 5d realised vol relative to trailing 20d (log ratio)
        fv = r.shift(-1)[::-1].rolling(5).std()[::-1]
        f["yvol5"] = np.log(fv.clip(lower=1e-6) / r.rolling(20).std().clip(lower=1e-6))
        f["ticker"] = t
        parts.append(f.reset_index())
    df = pd.concat(parts, ignore_index=True)
    df = df[~df["bad"]].drop(columns="bad")
    feats = [c for c in df.columns if c not in ("day", "ticker", "y5", "y20", "yvol5")]
    df = df.dropna(subset=feats[:-1])  # app_net needs 100+60 bars; others ~121
    # market context (same value for all tickers that day; NOT ranked)
    g = df.groupby("day")
    mkt = pd.DataFrame({"mkt_ret5": g["ret_5"].mean(), "mkt_ret20": g["ret_20"].mean(),
                        "mkt_rv20": g["rv_20"].median(), "xs_disp20": g["ret_20"].std()})
    df = df.join(mkt, on="day")
    ctx = list(mkt.columns)
    # cross-sectional rank to [-0.5, 0.5]
    df[feats] = g[feats].rank(pct=True) - 0.5
    # targets: excess vs universe
    for y in ["y5", "y20"]:
        df[y] = df[y] - df.groupby("day")[y].transform("mean")
    df["yvol5"] = df["yvol5"] - df.groupby("day")["yvol5"].transform("mean")
    return df.reset_index(drop=True), feats, ctx


def nw_t(x, lag):
    x = np.asarray(pd.Series(x).dropna(), float); n = len(x)
    if n < lag + 5: return np.nan
    d = x - x.mean(); s = d @ d / n
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * (d[j:] @ d[:-j]) / n
    return float(x.mean() / np.sqrt(max(s, 1e-18) / n))


def daily_ic(df, pred_col, y):
    s = df[["day", pred_col, y]].dropna()
    return s.groupby("day").apply(lambda g: g[pred_col].corr(g[y], method="spearman"))


def evaluate(df, pred_col, y, h):
    s = df.dropna(subset=[pred_col, y])
    ic = daily_ic(s, pred_col, y)
    dec = s.groupby("day")[pred_col].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
    spread = (s[dec == 9].groupby("day")[y].mean() - s[dec == 0].groupby("day")[y].mean())
    keep = set(np.array(sorted(spread.index))[::h])
    no = spread[[i in keep for i in spread.index]]
    auc = roc_auc_score((s[y] > 0).astype(int), s[pred_col]) if y != "yvol5" else np.nan
    return {"IC": ic.mean(), "IC_t": nw_t(ic, h), "IC>0 %": (ic > 0).mean() * 100,
            "D10-D1 bps": spread.mean() * 1e4, "D10-D1 Sharpe": no.mean() / no.std() * np.sqrt(252 / h),
            "AUC": auc}


PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=2000,
              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
              verbose=-1, num_threads=14, seed=7)
ROUNDS = 300


def walk_forward(df, X, y, shuffle=False, tag=""):
    days = np.array(sorted(df["day"].unique()))
    starts = pd.date_range("2023-07-01", df["day"].max(), freq="6MS")
    pred = pd.Series(np.nan, index=df.index)
    imp = None
    for s in starts:
        e = s + pd.DateOffset(months=6)
        te = (df["day"] >= s) & (df["day"] < e)
        if te.sum() == 0: continue
        cut = days[max(0, np.searchsorted(days, s) - PURGE)]
        tr = (df["day"] < cut) & df[y].notna()
        ytr = df.loc[tr, y].groupby(df.loc[tr, "day"]).rank(pct=True) - 0.5
        if shuffle:  # permute target across tickers within each day -> pure noise
            ytr = ytr.groupby(df.loc[tr, "day"]).transform(lambda x: np.random.default_rng(len(x)).permutation(x.values))
        m = lgb.train(PARAMS, lgb.Dataset(df.loc[tr, X], ytr), ROUNDS)
        pred[te] = m.predict(df.loc[te, X])
        imp = pd.Series(m.feature_importance("gain"), index=X)
        print(f"    {tag} fold {s.date()} train {tr.sum():,} test {te.sum():,}", flush=True)
    return pred, imp


def main():
    t0 = time.time()
    pd.set_option("display.width", 220)
    df, feats, ctx = build()
    X = feats + ctx
    print(f"\n  panel {len(df):,} rows | {df.ticker.nunique()} tickers | {df.day.min().date()} -> "
          f"{df.day.max().date()} | {len(feats)} indicators + {len(ctx)} market-context ({time.time()-t0:.0f}s)")

    # ---- 1. single-indicator scan
    print("\n== 1. SINGLE-INDICATOR SCAN (rank IC vs forward excess return, full period) ==")
    rows = []
    for f in feats:
        r = {"indicator": f}
        for y, h in [("y5", 5), ("y20", 20)]:
            ic = daily_ic(df, f, y)
            half = ic.index < ic.index[len(ic) // 2]
            r[f"IC_{y}"] = ic.mean(); r[f"t_{y}"] = nw_t(ic, h)
            r[f"same_sign_halves_{y}"] = np.sign(ic[half].mean()) == np.sign(ic[~half].mean())
        rows.append(r)
    scan = pd.DataFrame(rows).sort_values("t_y20", key=abs, ascending=False)
    print(scan.head(20).to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    for y in ["y5", "y20"]:
        k = (scan[f"t_{y}"].abs() >= 2).sum()
        k3 = ((scan[f"t_{y}"].abs() >= 3) & scan[f"same_sign_halves_{y}"]).sum()
        print(f"  {y}: {k} of {len(feats)} pass |t|>=2 (luck alone ~{0.05*len(feats):.1f}); "
              f"{k3} pass |t|>=3 AND keep sign in both halves")
    scan.to_csv(f"{OUT}_scan.csv", index=False)

    # ---- 2. walk-forward model
    print("\n== 2. WALK-FORWARD LightGBM (all indicators, out-of-sample only) ==")
    res, imps = {}, {}
    for y, h in [("y5", 5), ("y20", 20), ("yvol5", 5)]:
        df[f"p_{y}"], imps[y] = walk_forward(df, X, y, tag=y)
        res[f"model -> {y}"] = evaluate(df, f"p_{y}", y, h)
        if y != "yvol5":
            df[f"n_{y}"], _ = walk_forward(df, X, y, shuffle=True, tag=y + " NULL")
            res[f"SHUFFLED null -> {y}"] = evaluate(df, f"n_{y}", y, h)
            oos = df[f"p_{y}"].notna()
            res[f"app_net alone -> {y}"] = evaluate(df[oos], "app_net", y, h)
    res["naive rv_5_20 alone -> yvol5"] = evaluate(df[df["p_yvol5"].notna()], "rv_5_20", "yvol5", 5)
    print(pd.DataFrame(res).T.to_string(float_format=lambda x: f"{x:+.4f}"))

    print("\n== 3. OOS IC BY 6-MONTH BLOCK ==")
    oos = df[df["p_y20"].notna()]
    for y in ["y5", "y20", "yvol5"]:
        ic = daily_ic(oos, f"p_{y}", y)
        idx = pd.DatetimeIndex(ic.index)
        lab = idx.year.astype(str) + "H" + np.where(idx.month > 6, "2", "1")
        print(f"  {y:6s}", ic.groupby(lab).mean().round(4).to_dict())

    print("\n== 4. TOP FEATURES BY GAIN (last fold) ==")
    for y in imps:
        print(f"  {y}: " + ", ".join(imps[y].sort_values(ascending=False).head(10).index))
    df[["day", "ticker", "y5", "y20", "yvol5", "p_y5", "p_y20", "p_yvol5"]].to_parquet(f"{OUT}_oos.parquet")
    print(f"\n  done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
