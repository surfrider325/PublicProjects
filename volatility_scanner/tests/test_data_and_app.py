from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import vol_data

ET = ZoneInfo("America/New_York")
APP = str(Path(__file__).resolve().parents[1] / "vol_scanner_app.py")


def test_last_complete_session():
    f = vol_data.last_complete_session
    assert str(f(datetime(2026, 11, 30, 21, 0, tzinfo=ET))) == "2026-11-30"   # Mon evening
    assert str(f(datetime(2026, 11, 30, 10, 0, tzinfo=ET))) == "2026-11-27"   # Mon morning -> Fri
    assert str(f(datetime(2026, 11, 29, 12, 0, tzinfo=ET))) == "2026-11-27"   # Sunday -> Fri


def test_parse_grouped():
    j = {"results": [{"T": "AAPL", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100, "t": 0},
                     {"T": "BRK.B", "o": 3, "h": 4, "l": 2.5, "c": 3.5, "v": 50, "t": 0}]}
    df = vol_data.parse_grouped(j, pd.Timestamp("2026-11-27").date())
    assert list(df.ticker) == ["AAPL", "BRK.B"]
    assert df.loc[1, "Close"] == 3.5 and (df.day == "2026-11-27").all()
    assert vol_data.parse_grouped({}, pd.Timestamp("2026-11-26").date()).empty


def test_reused_ticker_history_is_trimmed():
    days_a = pd.bdate_range("2026-01-01", periods=30)
    days_b = pd.bdate_range("2026-05-01", periods=20)
    df = pd.DataFrame({"ticker": "BNY", "day": list(days_a) + list(days_b),
                       "Open": 1.0, "High": 1.0, "Low": 1.0,
                       "Close": [10.0] * 30 + [140.0] * 20, "Volume": 1.0})
    out = vol_data._split(df)["BNY"]
    assert len(out) == 20 and out.Close.min() == 140.0


def test_fixture_source_and_share_class_names(fixture_env):
    bars = vol_data.get_bars(vol_data.read_universe())
    assert "SPY" in bars and "BRK-B" in bars and len(bars) == 8


def test_app_smoke(fixture_env):
    """Run the whole Streamlit script headless on synthetic data: no exceptions, a scored table."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("Tickers scored") == "7"
    assert len(at.dataframe) >= 2  # scanner table + walk-forward table
