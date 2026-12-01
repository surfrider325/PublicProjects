"""
vol_model_train.py
==================
Train + validate the 5-day volatility-expansion model used by vol_scanner_app.py.

1. Walk-forward evaluation (expanding train, 6-month test blocks, 20-day purge):
   - rank IC of prediction vs realised forward vol ratio (per day, NW t-stat)
   - rank IC of predicted 5-day sigma vs realised |5-day move|, vs the naive
     "trailing 20d vol" baseline
   - calibration: the 50/68/90% move ranges are sized from EARLIER folds only,
     then coverage is measured on the current fold
2. Final model on all data -> models/vol5_lgbm.txt + models/vol5_meta.json
3. OOS predictions -> models/vol5_oos.parquet (track record shown in the app)

Usage: python vol_model_train.py
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8")
    except Exception: pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vol_features as vf

PANEL = r"C:\market_data\vol\vol_panel.parquet"
MODEL_DIR = HERE / "models"
PURGE = 20
LEVELS = [0.50, 0.68, 0.90]
PARAMS = dict(objective="huber", alpha=1.0, learning_rate=0.03, num_leaves=63,
              min_data_in_leaf=1000, feature_fraction=0.7, bagging_fraction=0.7,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=14, seed=11)
ROUNDS = 400


def load() -> pd.DataFrame:
    import massive_feed
    p = pd.read_parquet(PANEL, columns=["ticker", "day", "Open", "High", "Low", "Close", "Volume"])
    bars = {t: g.set_index("day")[["Open", "High", "Low", "Close", "Volume"]]
            for t, g in p.groupby("ticker", sort=False)}
    spy = massive_feed.download("SPY", period="6y", interval="1d", auto_adjust=True,
                                progress=False, live_today=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    df = vf.build_frame(bars, spy, with_target=True)
    df = df[~df["bad"]].dropna(subset=["y", "rms20_pctile_120", "rms120_over_20"])
    return df.reset_index(drop=True)


def nw_t(x, lag):
    x = np.asarray(pd.Series(x).dropna(), float); n = len(x)
    if n < lag + 5: return float("nan")
    d = x - x.mean(); s = d @ d / n
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * (d[j:] @ d[:-j]) / n
    return float(x.mean() / np.sqrt(max(s, 1e-18) / n))


def daily_ic(df, a, b):
    s = df[["day", a, b]].dropna()
    return s.groupby("day").apply(lambda g: g[a].corr(g[b], method="spearman"))


def sigma5(df, pred):
    return df["rms20"] * np.exp(pred) * np.sqrt(vf.H)


def multipliers(z: pd.Series) -> dict:
    z = z.replace([np.inf, -np.inf], np.nan).dropna()
    return {f"{int(l*100)}": float(z.quantile(l)) for l in LEVELS}


def main() -> int:
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    df = load()
    X = vf.feature_columns(df)
    print(f"panel {len(df):,} rows | {df.ticker.nunique()} tickers | {df.day.min().date()} -> "
          f"{df.day.max().date()} | {len(X)} features ({time.time()-t0:.0f}s)")

    days = np.array(sorted(df["day"].unique()))
    starts = pd.date_range("2023-07-01", df["day"].max(), freq="6MS")
    df["pred"] = np.nan
    folds, prior_z = [], None
    for s in starts:
        e = s + pd.DateOffset(months=6)
        te = (df["day"] >= s) & (df["day"] < e)
        if te.sum() == 0: continue
        cut = days[max(0, np.searchsorted(days, s) - PURGE)]
        tr = df["day"] < cut
        m = lgb.train(PARAMS, lgb.Dataset(df.loc[tr, X], df.loc[tr, "y"]), ROUNDS)
        df.loc[te, "pred"] = m.predict(df.loc[te, X])
        sub = df[te].copy()
        sub["sig5"] = sigma5(sub, sub["pred"]); sub["naive5"] = sub["rms20"] * np.sqrt(vf.H)
        sub["absret5"] = sub["ret5_fwd"].abs()
        sub["z"] = sub["absret5"] / sub["sig5"]
        # calibration from earlier folds only (first fold: in-sample on train)
        if prior_z is None:
            itr = df[tr].dropna(subset=["ret5_fwd"])
            prior_z = itr["ret5_fwd"].abs() / sigma5(itr, m.predict(itr[X]))
        k = multipliers(prior_z)
        ic_ratio = daily_ic(sub, "pred", "y")
        ic_lvl = daily_ic(sub, "sig5", "absret5")
        ic_naive = daily_ic(sub, "naive5", "absret5")
        resid = ((sub["y"] - sub["pred"]) ** 2).mean()
        base = ((sub["y"] - df.loc[tr, "y"].mean()) ** 2).mean()
        row = {"block": str(s.date()), "n": int(te.sum()),
               "ic_vol_ratio": float(ic_ratio.mean()),
               "ic_move_size": float(ic_lvl.mean()), "ic_move_size_naive": float(ic_naive.mean()),
               "r2_log_ratio": float(1 - resid / base)}
        zz = sub["z"].dropna()
        for l in LEVELS:
            row[f"cover_{int(l*100)}"] = float((zz <= k[f"{int(l*100)}"]).mean())
        folds.append(row)
        print(f"  {row['block']}  IC(ratio) {row['ic_vol_ratio']:+.3f}  IC(move) {row['ic_move_size']:+.3f}"
              f" vs naive {row['ic_move_size_naive']:+.3f}  R2 {row['r2_log_ratio']:+.3f}"
              f"  cover68 {row['cover_68']:.3f} cover90 {row['cover_90']:.3f}", flush=True)
        prior_z = pd.concat([prior_z, sub["z"]]) if len(folds) > 1 else sub["z"]

    oos = df[df["pred"].notna()].copy()
    oos["sig5"] = sigma5(oos, oos["pred"]); oos["absret5"] = oos["ret5_fwd"].abs()
    oos["naive5"] = oos["rms20"] * np.sqrt(vf.H)
    ic_r, ic_m, ic_n = daily_ic(oos, "pred", "y"), daily_ic(oos, "sig5", "absret5"), daily_ic(oos, "naive5", "absret5")
    # decile lift: realised |5d move| by predicted expansion decile
    oos["dec"] = oos.groupby("day")["pred"].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
    lift = (oos.groupby("dec").apply(lambda g: (g["absret5"] / g["naive5"]).median())).round(3).to_dict()
    overall = {"ic_vol_ratio": float(ic_r.mean()), "ic_vol_ratio_t": nw_t(ic_r, vf.H),
               "ic_move_size": float(ic_m.mean()), "ic_move_size_t": nw_t(ic_m, vf.H),
               "ic_move_size_naive": float(ic_n.mean()),
               "realised_move_vs_naive_by_decile": {str(int(k)): v for k, v in lift.items()}}
    print("\nOVERALL OOS", json.dumps(overall, indent=1))

    # final model on everything
    final = lgb.train(PARAMS, lgb.Dataset(df[X], df["y"]), ROUNDS)
    final.save_model(str(MODEL_DIR / "vol5_lgbm.txt"))
    imp = pd.Series(final.feature_importance("gain"), index=X).sort_values(ascending=False)
    oos_z = (oos["absret5"] / oos["sig5"])
    meta = {"features": X, "horizon_days": vf.H, "trained_through": str(df["day"].max().date()),
            "train_rows": int(len(df)), "tickers": int(df.ticker.nunique()),
            "range_multipliers": multipliers(oos_z),
            "folds": folds, "overall": overall,
            "importance": {k: float(v) for k, v in (imp / imp.sum()).head(20).items()},
            "data_source": "Massive 1-min store aggregated to daily (vol_panel.parquet) + SPY"}
    (MODEL_DIR / "vol5_meta.json").write_text(json.dumps(meta, indent=2))
    oos[["day", "ticker", "close", "sig5", "naive5", "absret5", "ret5_fwd", "pred", "y"]].to_parquet(MODEL_DIR / "vol5_oos.parquet", index=False)
    print(f"\nsaved model + meta + OOS to {MODEL_DIR}  ({time.time()-t0:.0f}s)")
    print("range multipliers (x predicted 5d sigma):", meta["range_multipliers"])
    print("top features:", list(imp.head(10).index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
