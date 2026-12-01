import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import vol_features as vf

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def _one(bars_long, t):
    return bars_long[bars_long.ticker == t].set_index("day")[["Open", "High", "Low", "Close", "Volume"]]


def test_features_have_no_lookahead(bars_long):
    """Changing bars AFTER day t must not change any feature AT day t."""
    d = _one(bars_long, "AAA")
    cut = d.index[250]
    base = vf.stock_features(d).loc[:cut]
    d2 = d.copy()
    d2.loc[d2.index > cut, ["Open", "High", "Low", "Close"]] *= 3.0
    d2.loc[d2.index > cut, "Volume"] *= 10
    moved = vf.stock_features(d2).loc[:cut]
    pd.testing.assert_frame_equal(base, moved)


def test_target_is_forward_only(bars_long):
    d = _one(bars_long, "BBB")
    y = vf.target(d)["y"]
    assert y.iloc[-vf.H:].isna().all(), "last H days cannot have a target"
    assert y.iloc[150:-vf.H].notna().all()


def test_model_contract_and_prediction(bars_long):
    meta = json.loads((MODEL_DIR / "vol5_meta.json").read_text())
    booster = lgb.Booster(model_file=str(MODEL_DIR / "vol5_lgbm.txt"))
    bars = {t: _one(bars_long, t) for t in bars_long.ticker.unique() if t != "SPY"}
    frame = vf.build_frame(bars, _one(bars_long, "SPY"), with_target=False)
    missing = set(meta["features"]) - set(frame.columns)
    assert not missing, f"model expects features the code no longer builds: {missing}"
    assert booster.feature_name() == meta["features"]
    last = frame.dropna(subset=["rms20", "rms120_over_20"]).groupby("ticker").tail(1)
    pred = booster.predict(last[meta["features"]])
    assert np.isfinite(pred).all()
    assert (np.abs(pred) < 3).all(), "log vol-ratio predictions should be modest"
    k = meta["range_multipliers"]
    assert 0 < k["50"] < k["68"] < k["90"]


def test_features_are_scale_free(bars_long):
    """Multiplying all prices by 10 must not change the scale-free features."""
    d = _one(bars_long, "CCC")
    a = vf.stock_features(d)
    d2 = d.copy(); d2[["Open", "High", "Low", "Close"]] *= 10
    b = vf.stock_features(d2)
    drop = ["log_dollar_vol", "amihud"]  # liquidity-level features legitimately move with price
    pd.testing.assert_frame_equal(a.drop(columns=drop), b.drop(columns=drop), atol=1e-9, rtol=1e-6)
