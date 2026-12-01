"""
vol_data.py
===========
Daily OHLCV for the scanner, from one of three sources (env DATA_SOURCE):

  massive   Massive "grouped daily" endpoint: ONE request returns every US stock's
            bar for a date. Bars are cached in DATA_DIR/daily_bars.parquet, so after
            the first fill each refresh is a single request. Works from cloud IPs.
  yfinance  Batch download from Yahoo. Fine on a home connection; Yahoo often
            throttles or blocks cloud/datacenter IPs.
  fixture   Read bars from VOL_FIXTURE (a parquet file). Used by tests/CI.

Default: massive if MASSIVE_API_KEY is set, else yfinance.

Splits: grouped bars are split-adjusted as of the day they were fetched, so a
cached history goes stale when a stock splits. Each refresh asks the splits
endpoint what executed since the last refresh and re-downloads those tickers'
full history.

CLI (used by the refresher container):
    python vol_data.py --refresh            # incremental update, then exit
    python vol_data.py --loop 900           # refresh every 15 min forever
"""
from __future__ import annotations
import argparse, json, logging, os, sys, time
from datetime import date, datetime, timedelta, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

LOG = logging.getLogger("vol_data")
HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
API = os.environ.get("MASSIVE_API_BASE", "https://api.massive.com")
HISTORY_SESSIONS = int(os.environ.get("HISTORY_SESSIONS", "320"))  # features need ~260
COLS = ["Open", "High", "Low", "Close", "Volume"]


def data_dir() -> Path:
    d = Path(os.environ.get("DATA_DIR", HERE / "data"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def source() -> str:
    s = os.environ.get("DATA_SOURCE", "").strip().lower()
    if s:
        return s
    return "massive" if os.environ.get("MASSIVE_API_KEY") else "yfinance"


def read_universe(path: str | Path | None = None) -> list[str]:
    p = Path(path or os.environ.get("UNIVERSE_FILE", HERE / "universe" / "sp500.txt"))
    if not p.exists():
        return []
    return [l.strip().upper() for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def last_complete_session(now: datetime | None = None) -> date:
    """Most recent weekday whose regular session has closed (+30 min for the delayed feed)."""
    now = now or datetime.now(ET)
    d = now.date()
    if now.weekday() >= 5 or now.time() < dtime(16, 30):
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


# ───────────────────────── Massive ─────────────────────────
class Massive:
    def __init__(self, key: str | None = None):
        key = key or os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")
        if not key:
            raise RuntimeError("MASSIVE_API_KEY is not set")
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {key}", "Accept": "application/json"})

    def get(self, url: str, params: dict | None = None) -> dict:
        for attempt in range(6):
            try:
                r = self.s.get(url, params=params, timeout=60)
            except requests.RequestException as e:
                LOG.warning("network error %s (attempt %d)", e, attempt + 1)
                time.sleep(min(30, 2 ** attempt)); continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                raise RuntimeError(f"Massive auth failed ({r.status_code}): {r.text[:200]}")
            if r.status_code == 404:
                return {}
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(float(r.headers.get("Retry-After", min(30, 2 ** attempt)))); continue
            r.raise_for_status()
        raise RuntimeError(f"Massive: retries exhausted for {url}")

    def grouped(self, day: date) -> pd.DataFrame:
        j = self.get(f"{API}/v2/aggs/grouped/locale/us/market/stocks/{day.isoformat()}",
                     {"adjusted": "true"})
        return parse_grouped(j, day)

    def ticker_daily(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        j = self.get(f"{API}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}",
                     {"adjusted": "true", "sort": "asc", "limit": 50000})
        rows = j.get("results") or []
        if not rows:
            return pd.DataFrame(columns=["ticker", "day"] + COLS)
        df = pd.DataFrame(rows)
        out = pd.DataFrame({"ticker": ticker,
                            "day": pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize(),
                            "Open": df["o"], "High": df["h"], "Low": df["l"], "Close": df["c"], "Volume": df["v"]})
        return out

    def splits_since(self, since: date) -> list[str]:
        out, url = [], f"{API}/v3/reference/splits"
        params = {"execution_date.gte": since.isoformat(), "limit": 1000}
        while url:
            j = self.get(url, params)
            out += [r.get("ticker") for r in j.get("results") or [] if r.get("ticker")]
            url, params = j.get("next_url"), None
        return sorted(set(out))


def parse_grouped(j: dict, day: date) -> pd.DataFrame:
    rows = j.get("results") or []
    if not rows:
        return pd.DataFrame(columns=["ticker", "day"] + COLS)
    df = pd.DataFrame(rows)
    return pd.DataFrame({"ticker": df["T"], "day": pd.Timestamp(day),
                         "Open": df["o"], "High": df["h"], "Low": df["l"],
                         "Close": df["c"], "Volume": df["v"]})


# ───────────────────────── cache ─────────────────────────
class _Lock:
    """Cross-process lock file so the app and the refresher never write at once."""
    def __init__(self, path: Path, stale_s: int = 1800):
        self.path, self.stale_s = path, stale_s

    def __enter__(self):
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd); return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_s:
                        self.path.unlink(missing_ok=True); continue
                except FileNotFoundError:
                    continue
                time.sleep(2)

    def __exit__(self, *a):
        self.path.unlink(missing_ok=True)


def _paths():
    d = data_dir()
    return d / "daily_bars.parquet", d / "state.json", d / ".lock"


def _load_cache():
    bars_p, state_p, _ = _paths()
    bars = pd.read_parquet(bars_p) if bars_p.exists() else pd.DataFrame(columns=["ticker", "day"] + COLS)
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    return bars, state


def refresh_massive(universe: list[str], max_workers: int = 6) -> dict:
    """Bring the cache up to the last completed session. Returns a small report."""
    from concurrent.futures import ThreadPoolExecutor
    bars_p, state_p, lock_p = _paths()
    keep = set(universe) | {"SPY"}
    m = Massive()
    with _Lock(lock_p):
        bars, state = _load_cache()
        end = last_complete_session()
        days, d = [], end
        while len(days) < HISTORY_SESSIONS + 15:          # weekdays; holidays come back empty
            if d.weekday() < 5:
                days.append(d)
            d -= timedelta(days=1)
        start = days[-1]
        done = set(state.get("fetched_days", []))
        todo = [x for x in days if x.isoformat() not in done]
        new = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for day, df in zip(todo, ex.map(m.grouped, todo)):
                if len(df):
                    new.append(df[df["ticker"].isin(keep)])
                # an empty RECENT day may just not be published yet -> retry next time
                if len(df) or (end - day).days > 4:
                    done.add(day.isoformat())
        if new:
            bars = pd.concat([bars] + new, ignore_index=True)

        # splits since last check -> refetch those tickers' whole window
        since = date.fromisoformat(state.get("last_split_check", start.isoformat()))
        split_tk = [t for t in m.splits_since(since - timedelta(days=3)) if t in keep]
        # universe names with no history at all (e.g. newly added to the list)
        have = set(bars["ticker"].unique())
        missing = [t for t in keep if t not in have]
        refetch = sorted(set(split_tk) | set(missing))
        for t in refetch:
            fresh = m.ticker_daily(t, start, end)
            bars = pd.concat([bars[bars["ticker"] != t], fresh], ignore_index=True)

        bars["day"] = pd.to_datetime(bars["day"])
        bars = (bars[(bars["day"] >= pd.Timestamp(start)) & bars["ticker"].isin(keep)]
                .drop_duplicates(["ticker", "day"], keep="last").sort_values(["ticker", "day"]))
        bars[COLS] = bars[COLS].astype(float)
        tmp = bars_p.with_suffix(".tmp"); bars.to_parquet(tmp, index=False); os.replace(tmp, bars_p)
        state = {"fetched_days": sorted(x for x in done if x >= start.isoformat()),
                 "last_split_check": end.isoformat(), "last_refresh": datetime.now(ET).isoformat(timespec="seconds"),
                 "latest_session": str(bars["day"].max().date()) if len(bars) else None}
        state_p.write_text(json.dumps(state))
    rep = {"new_days": len(todo), "refetched": refetch, "rows": len(bars), "latest": state["latest_session"]}
    LOG.info("refresh: %s", rep)
    return rep


def cache_info() -> dict:
    _, state_p, _ = _paths()
    return json.loads(state_p.read_text()) if state_p.exists() else {}


# ───────────────────────── public API ─────────────────────────
MAX_GAP_DAYS = 14  # calendar days; a longer hole means the symbol changed hands


def _split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Long frame -> {ticker: OHLCV}. Keeps only the history after the last multi-week gap:
    grouped bars are keyed by SYMBOL, so a reused ticker (e.g. BNY: a $10 fund until Feb 2026,
    BNY Mellon from May 2026) would otherwise splice two securities together."""
    out = {}
    for t, g in df.groupby("ticker", sort=False):
        g = g.set_index(pd.to_datetime(g["day"]))[COLS].astype(float).sort_index()
        g.index.name = None
        gaps = g.index.to_series().diff() > pd.Timedelta(days=MAX_GAP_DAYS)
        if gaps.any():
            g = g[g.index >= gaps[gaps].index[-1]]
        out[str(t).replace(".", "-")] = g
    return out


def _yfinance(universe: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    import yfinance as yf
    syms = sorted({t.replace(".", "-") for t in universe} | {"SPY"})

    def grab(lst, threads):
        raw = yf.download(lst, period=period, interval="1d", auto_adjust=True,
                          progress=False, group_by="ticker", threads=threads)
        res = {}
        for s in lst:
            try:
                d = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d[COLS].dropna(subset=["Close"])
                d.index = pd.to_datetime(d.index).tz_localize(None)
                if len(d):
                    res[s] = d
            except KeyError:
                continue
        return res

    out = grab(syms, True)
    if out:  # batch downloads sometimes omit the newest session for some names
        newest = max(d.index.max() for d in out.values())
        stale = [s for s in syms if s not in out or out[s].index.max() < newest]
        if stale:
            for s, d in grab(stale, False).items():
                if s not in out or d.index.max() > out[s].index.max():
                    out[s] = d
    return out


def get_bars(universe: list[str], allow_refresh: bool = True) -> dict[str, pd.DataFrame]:
    """ticker -> daily OHLCV frame (tickers use '-' for share classes, plus 'SPY')."""
    src = source()
    if src == "fixture":
        df = pd.read_parquet(os.environ["VOL_FIXTURE"])
        return _split(df[df["ticker"].isin(set(universe) | {"SPY"})])
    if src == "yfinance":
        return _yfinance(universe)
    bars_p, _, _ = _paths()
    if allow_refresh and (not bars_p.exists() or cache_info().get("latest_session") != str(last_complete_session())):
        try:
            refresh_massive(universe)
        except Exception as e:  # serve the stale cache rather than nothing
            LOG.warning("refresh failed, serving cache: %s", e)
            if not bars_p.exists():
                raise
    bars, _ = _load_cache()
    return _split(bars[bars["ticker"].isin(set(universe) | {"SPY"})])


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--loop", type=int, default=0, help="refresh every N seconds forever")
    a = p.parse_args(argv)
    uni = read_universe()
    if source() != "massive":
        LOG.info("DATA_SOURCE=%s: nothing to pre-fetch", source()); return 0
    while True:
        try:
            refresh_massive(uni)
        except Exception as e:
            LOG.exception("refresh failed: %s", e)
        if not a.loop:
            return 0
        time.sleep(a.loop)


if __name__ == "__main__":
    sys.exit(main())
