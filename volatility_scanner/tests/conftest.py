import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "BRK.B"]


def synth_bars(tickers=TICKERS, n=330, seed=0) -> pd.DataFrame:
    """Random-walk OHLCV with volatility regimes, long format (ticker, day, OHLCV)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end="2026-11-27", periods=n)
    rows = []
    for i, t in enumerate(list(tickers) + ["SPY"]):
        vol = 0.01 + 0.02 * (np.sin(np.arange(n) / (20 + 5 * i)) > 0.6) + rng.uniform(0, 0.005)
        r = rng.normal(0, vol)
        c = 50 * (1 + i) * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, vol / 3))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 2)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 2)))
        v = rng.lognormal(14, 0.4, n)
        rows.append(pd.DataFrame({"ticker": t, "day": days, "Open": o, "High": h, "Low": l, "Close": c, "Volume": v}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def bars_long():
    return synth_bars()


@pytest.fixture
def fixture_env(tmp_path, monkeypatch, bars_long):
    f = tmp_path / "bars.parquet"
    bars_long.to_parquet(f, index=False)
    uni = tmp_path / "universe.txt"
    uni.write_text("\n".join(TICKERS))
    monkeypatch.setenv("DATA_SOURCE", "fixture")
    monkeypatch.setenv("VOL_FIXTURE", str(f))
    monkeypatch.setenv("UNIVERSE_FILE", str(uni))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    return tmp_path
