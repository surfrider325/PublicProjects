"""Collect Massive (formerly Polygon.io) minute bars into Postgres/TimescaleDB.

Commands
    python collector.py run                 # long-running scheduler (what the container runs)
    python collector.py sync                # one hourly-style sync right now
    python collector.py backfill --years 2  # load history; resumable, safe to re-run
    python collector.py splits              # refresh the splits table
    python collector.py universe            # refresh the ticker list, backfill new tickers
    python collector.py daily               # refresh the daily feeds now
    python collector.py feeds-backfill --years 2   # load daily-feed history
    python collector.py status              # row counts, freshness, recent runs

Schedule (America/New_York, Mon-Fri)
    :20 past each hour from 10:20 to 16:20, plus a 20:20 after-hours sweep.
    The Starter plan is 15 minutes delayed, so :20 picks up every bar through :05.
    Each sync starts from the newest stored bar for each ticker, so a missed or
    skipped run loses nothing: the next one fills the gap.
    Daytime runs are skipped when Massive reports the market closed (holidays).
    The 20:20 sweep also refreshes the ticker list (universe.py: S&P 500 members plus
    former members still listed; new tickers are backfilled automatically), stock splits
    and the daily feeds in feeds.py
    (short volume, short interest, news, all-ticker daily bars, Cboe volatility indexes).

Settings (environment)
    MASSIVE_API_KEY  required
    DATABASE_URL     postgresql://... (required)
    UNIVERSE_FILE    seed list for the first run (default: universe/sp500.txt)
    WORKERS          parallel tickers (default 6)
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import psycopg
import requests

import feeds
import universe

API_BASE = "https://api.massive.com"
ET = ZoneInfo("America/New_York")
SLOT_HOURS = (10, 11, 12, 13, 14, 15, 16, 20)
SLOT_MINUTE = 20
OVERLAP = timedelta(minutes=30)        # re-read the last half hour each sync to catch late corrections
BACKFILL_WINDOW_DAYS = 60              # per request window; keeps each response well under 50k bars
BAR_COLS = ("ticker", "ts", "t", "o", "h", "l", "c", "v", "vw", "n", "otc")

log = logging.getLogger("collector")


# --------------------------------------------------------------------------- Massive API
class Massive:
    def __init__(self, api_key: str):
        self.s = requests.Session()
        # Header auth keeps the key out of URLs and logs.
        self.s.headers["Authorization"] = f"Bearer {api_key}"

    def get(self, url: str, params: dict | None = None) -> dict:
        for attempt in range(6):
            try:
                r = self.s.get(url, params=params, timeout=60)
            except requests.RequestException as e:
                log.warning("request error (%s), retrying", type(e).__name__)
                self._sleep(attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                self._sleep(attempt, r)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"giving up on {url.split('?')[0]}")

    @staticmethod
    def _sleep(attempt: int, r: requests.Response | None = None) -> None:
        if r is not None and r.headers.get("Retry-After", "").isdigit():
            time.sleep(float(r.headers["Retry-After"]))
        else:
            time.sleep(min(60.0, 2 ** attempt + random.random()))

    def paged(self, url: str, params: dict | None, key: str = "results"):
        payload = self.get(url, params)
        yield from payload.get(key) or []
        while payload.get("next_url"):
            payload = self.get(payload["next_url"])   # next_url carries the cursor and query
            yield from payload.get(key) or []

    def minute_bars(self, ticker: str, start_ms: int, end_ms: int) -> list[dict]:
        url = f"{API_BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{start_ms}/{end_ms}"
        return list(self.paged(url, {"adjusted": "false", "sort": "asc", "limit": 50_000}))

    def market_status(self) -> str:
        return str(self.get(f"{API_BASE}/v1/marketstatus/now").get("market", "unknown"))

    def splits(self, since: date):
        return self.paged(f"{API_BASE}/v3/reference/splits",
                          {"execution_date.gte": since.isoformat(), "limit": 1000})


# --------------------------------------------------------------------------- database
_local = threading.local()


def db() -> psycopg.Connection:
    """One connection per worker thread."""
    conn = getattr(_local, "conn", None)
    if conn is None or conn.closed:
        conn = psycopg.connect(os.environ["DATABASE_URL"])
        _local.conn, _local.staging = conn, False
    return conn


def _staging(conn: psycopg.Connection) -> None:
    if not _local.staging:
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS _bars (LIKE raw.minute_bars INCLUDING DEFAULTS) ON COMMIT DELETE ROWS")
        conn.commit()
        _local.staging = True


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute((Path(__file__).with_name("schema.sql")).read_text())
    conn.commit()


def write_bars(ticker: str, bars: list[dict], update: bool) -> int:
    """Upsert bars. update=False (backfill) leaves existing rows untouched."""
    if not bars:
        return 0
    conn = db()
    _staging(conn)
    with conn.cursor() as cur:
        with cur.copy(f"COPY _bars ({', '.join(BAR_COLS)}) FROM STDIN") as cp:
            for b in bars:
                cp.write_row((ticker, datetime.fromtimestamp(b["t"] / 1000, tz=timezone.utc), b["t"],
                              b.get("o"), b.get("h"), b.get("l"), b.get("c"), b.get("v"),
                              b.get("vw"), b.get("n"), b.get("otc")))
        cols = ", ".join(BAR_COLS)
        conflict = ("DO UPDATE SET t=EXCLUDED.t, o=EXCLUDED.o, h=EXCLUDED.h, l=EXCLUDED.l, c=EXCLUDED.c, "
                    "v=EXCLUDED.v, vw=EXCLUDED.vw, n=EXCLUDED.n, otc=EXCLUDED.otc, fetched_at=now()"
                    if update else "DO NOTHING")
        cur.execute(f"INSERT INTO raw.minute_bars ({cols}) SELECT {cols} FROM _bars "
                    f"ON CONFLICT (ticker, ts) {conflict}")
        n = cur.rowcount
        cur.execute(
            """INSERT INTO raw.ingest_state (ticker, last_ts) VALUES (%s, %s)
               ON CONFLICT (ticker) DO UPDATE
               SET last_ts = GREATEST(raw.ingest_state.last_ts, EXCLUDED.last_ts), updated_at = now()""",
            (ticker, datetime.fromtimestamp(bars[-1]["t"] / 1000, tz=timezone.utc)))
    conn.commit()
    return n


def start_run(conn, kind: str, market: str | None = None) -> int:
    rid = conn.execute("INSERT INTO raw.collector_runs (kind, market) VALUES (%s, %s) RETURNING id",
                       (kind, market)).fetchone()[0]
    conn.commit()
    return rid


def finish_run(conn, rid: int, tickers: int, rows: int, errors: int, note: str = "") -> None:
    conn.execute("UPDATE raw.collector_runs SET finished_at=now(), tickers=%s, rows=%s, errors=%s, note=%s "
                 "WHERE id=%s", (tickers, rows, errors, note[:1000], rid))
    conn.commit()


# --------------------------------------------------------------------------- jobs
def universe_file() -> Path:
    return Path(os.environ.get("UNIVERSE_FILE", Path(__file__).with_name("universe") / "sp500.txt"))


def read_universe() -> list[str]:
    """Tickers to collect: raw.universe (S&P 500 members plus former members still listed).
    Falls back to the bundled file before the first universe refresh."""
    conn = db()
    universe.seed_from_file(conn, universe_file())
    tickers = universe.active_tickers(conn)
    conn.commit()
    return tickers


def refresh_universe(api: "Massive", backfill_new: bool = True) -> dict:
    conn = db()
    rid = start_run(conn, "universe")
    summary = universe.refresh(api, conn, universe_file())
    finish_run(conn, rid, summary["collected"], len(summary["added"]), 0,
               f"added {summary['added']} left_index {summary['left_index']} stopped {summary['stopped']}")
    if backfill_new and summary["added"]:
        log.info("backfilling %d new tickers", len(summary["added"]))
        backfill(api, 2)       # only tickers without history do any work
    return summary


def _rollback_on_error(fn):
    """Leave the worker's connection usable after a failed ticker."""
    def wrapper(t: str) -> int:
        try:
            return fn(t)
        except Exception:
            conn = getattr(_local, "conn", None)
            if conn is not None and not conn.closed:
                conn.rollback()
            raise
    return wrapper


def _fan_out(tickers: list[str], fn) -> tuple[int, int, list[str]]:
    rows = errors = 0
    failed: list[str] = []
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 6))) as pool:
        futs = {pool.submit(fn, t): t for t in tickers}
        for i, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            try:
                rows += f.result()
            except Exception as e:                       # one bad ticker must not stop the run
                errors += 1
                failed.append(t)
                log.error("%s failed: %s", t, e)
            if i % 100 == 0:
                log.info("  %d/%d tickers, %s rows", i, len(tickers), f"{rows:,}")
    return rows, errors, failed


def sync(api: Massive, kind: str = "manual", market: str | None = None) -> int:
    """Fetch every ticker from its newest stored bar up to now."""
    conn = db()
    tickers = read_universe()
    last = dict(conn.execute("SELECT ticker, last_ts FROM raw.ingest_state").fetchall())
    conn.commit()
    now_ms = int(time.time() * 1000)
    day_start = datetime.now(ET).replace(hour=4, minute=0, second=0, microsecond=0)  # pre-market open

    @_rollback_on_error
    def one(t: str) -> int:
        start = (last[t] - OVERLAP) if last.get(t) else day_start
        return write_bars(t, api.minute_bars(t, int(start.timestamp() * 1000), now_ms), update=True)

    rid = start_run(conn, kind, market)
    log.info("sync: %d tickers (market %s)", len(tickers), market or "n/a")
    rows, errors, failed = _fan_out(tickers, one)
    finish_run(conn, rid, len(tickers), rows, errors, ",".join(failed))
    log.info("sync done: %s rows, %d errors", f"{rows:,}", errors)
    return rows


def backfill(api: Massive, years: float) -> int:
    """Load history one time window at a time, newest first, for all tickers, compressing
    each finished window before the next so disk use stays small. Re-running resumes:
    a ticker is skipped for any window it has already covered (raw.ingest_state.backfilled_from)."""
    conn = db()
    tickers = read_universe()
    target = date.today() - timedelta(days=int(365.25 * years))
    rid = start_run(conn, "backfill")
    log.info("backfill: %d tickers back to %s", len(tickers), target)
    total = total_err = 0
    failed: set[str] = set()

    end = date.today() + timedelta(days=1)
    while end > target:
        start = max(target, end - timedelta(days=BACKFILL_WINDOW_DAYS))
        done = dict(conn.execute("SELECT ticker, backfilled_from FROM raw.ingest_state").fetchall())
        conn.commit()
        todo = [t for t in tickers if not (done.get(t) and done[t] <= start)]
        s_ms = int(datetime.combine(start, datetime.min.time(), ET).timestamp() * 1000)
        e_ms = int(datetime.combine(end, datetime.min.time(), ET).timestamp() * 1000) - 1

        @_rollback_on_error
        def one(t: str) -> int:
            n = write_bars(t, api.minute_bars(t, s_ms, e_ms), update=False)
            c = db()
            c.execute("""INSERT INTO raw.ingest_state (ticker, backfilled_from) VALUES (%s, %s)
                         ON CONFLICT (ticker) DO UPDATE SET backfilled_from =
                             LEAST(COALESCE(raw.ingest_state.backfilled_from, EXCLUDED.backfilled_from),
                                   EXCLUDED.backfilled_from), updated_at = now()""", (t, start))
            c.commit()
            return n

        log.info("window %s to %s: %d tickers", start, end - timedelta(days=1), len(todo))
        rows, errors, bad = _fan_out(todo, one) if todo else (0, 0, [])
        total, total_err = total + rows, total_err + errors
        failed.update(bad)
        compressed = conn.execute(
            """SELECT count(compress_chunk(c, if_not_compressed => TRUE))
               FROM show_chunks('raw.minute_bars', older_than => now() - INTERVAL '14 days') c""").fetchone()[0]
        conn.commit()
        log.info("window done: %s rows, %d errors, %d chunks compressed", f"{rows:,}", errors, compressed)
        end = start

    finish_run(conn, rid, len(tickers), total, total_err, ",".join(sorted(failed)))
    log.info("backfill done: %s rows, %d errors%s", f"{total:,}", total_err,
             " (re-run to retry the failed tickers)" if total_err else "")
    return total


def refresh_splits(api: Massive, years: float = 6) -> int:
    conn = db()
    rid = start_run(conn, "splits")
    n = 0
    with conn.cursor() as cur:
        for s in api.splits(date.today() - timedelta(days=int(365.25 * years))):
            cur.execute("""INSERT INTO raw.splits (id, ticker, execution_date, split_from, split_to)
                           VALUES (%s, %s, %s, %s, %s)
                           ON CONFLICT (id) DO UPDATE SET split_from=EXCLUDED.split_from,
                               split_to=EXCLUDED.split_to, fetched_at=now()""",
                        (s.get("id") or f"{s['ticker']}-{s['execution_date']}", s["ticker"],
                         s["execution_date"], s.get("split_from"), s.get("split_to")))
            n += 1
    conn.commit()
    finish_run(conn, rid, 0, n, 0)
    log.info("splits: %d rows", n)
    return n


# --------------------------------------------------------------------------- scheduler
def next_slot(now: datetime) -> datetime:
    now = now.astimezone(ET)
    for day in range(8):
        d = (now + timedelta(days=day)).date()
        if d.weekday() >= 5:
            continue
        for h in SLOT_HOURS:
            slot = datetime(d.year, d.month, d.day, h, SLOT_MINUTE, tzinfo=ET)
            if slot > now:
                return slot
    raise AssertionError("unreachable")


def should_sync(slot_hour: int, market: str) -> bool:
    """Daytime slots need the market open (skips holidays). Close/after-hours sweeps
    always run: on an early-close or holiday they just find few or no new bars."""
    if slot_hour >= 16:
        return True
    return market in ("open", "extended-hours")


def run_forever(api: Massive) -> None:
    log.info("scheduler started; universe %d tickers", len(read_universe()))
    while True:
        slot = next_slot(datetime.now(ET))
        log.info("next run %s", slot.strftime("%a %Y-%m-%d %H:%M %Z"))
        while (wait := (slot - datetime.now(ET)).total_seconds()) > 0:
            time.sleep(min(wait, 300))
        try:
            market = api.market_status()
            if should_sync(slot.hour, market):
                sync(api, "hourly", market)
            else:
                log.info("market %s at %s, skipping", market, slot.strftime("%H:%M"))
                conn = db()
                finish_run(conn, start_run(conn, "hourly", market), 0, 0, 0, "skipped: market closed")
            if slot.hour == SLOT_HOURS[-1]:
                try:
                    refresh_universe(api)
                except Exception:
                    log.exception("universe refresh failed; keeping the current list")
                refresh_splits(api)
                feeds.run_daily(api, db, start_run, finish_run)
        except Exception:
            log.exception("run failed; will try again next slot")
            _local.conn = None          # reconnect next time in case the DB restarted


def _feeds_backfill(api: Massive, years: float) -> None:
    today = datetime.now(ET).date()
    start = today - timedelta(days=int(365.25 * years))
    feeds.run_feeds(api, db, start_run, finish_run, start, today, "backfill", workers=6)


def status() -> None:
    conn = db()
    q = lambda sql: conn.execute(sql).fetchall()
    rows = q("SELECT approximate_row_count('raw.minute_bars')")[0][0]
    size = q("SELECT pg_size_pretty(hypertable_size('raw.minute_bars'))")[0][0]
    rng = q("SELECT min(backfilled_from), max(last_ts), count(*) FROM raw.ingest_state")[0]
    print(f"minute bars: ~{rows:,} rows, {size} on disk")
    print(f"tickers: {rng[2]}  history from: {rng[0]}  newest bar: {rng[1]}")
    print("daily feeds:")
    for t, dc in (("raw.short_volume", "date"), ("raw.short_interest", "settlement_date"),
                  ("raw.news", "published_utc::date"), ("raw.daily_bars", "date"),
                  ("raw.cboe_index_daily", "date")):
        n, lo, hi = q(f"SELECT count(*), min({dc}), max({dc}) FROM {t}")[0]
        print(f"   {t:24} {n:>12,} rows  {lo} .. {hi}")
    print("recent runs:")
    for r in q("SELECT id, kind, started_at AT TIME ZONE 'America/New_York', finished_at - started_at, "
               "market, rows, errors, left(note, 60) FROM raw.collector_runs ORDER BY id DESC LIMIT 10"):
        print("  ", *r)


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run"); sub.add_parser("sync"); sub.add_parser("splits"); sub.add_parser("status")
    sub.add_parser("universe", help="refresh the ticker list now and backfill any new tickers")
    sub.add_parser("daily", help="refresh the daily feeds now (short volume/interest, news, daily bars, Cboe)")
    b = sub.add_parser("backfill")
    b.add_argument("--years", type=float, default=2)
    fb = sub.add_parser("feeds-backfill", help="load history for the daily feeds")
    fb.add_argument("--years", type=float, default=2)
    args = p.parse_args(argv)

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    for attempt in range(30):                 # wait for the database container on first boot
        try:
            apply_schema(db())
            break
        except psycopg.OperationalError:
            _local.conn = None
            time.sleep(2)
    else:
        log.error("database not reachable")
        return 1

    if args.cmd == "status":
        status()
        return 0
    api = Massive(os.environ["MASSIVE_API_KEY"])
    {"run": lambda: run_forever(api),
     "sync": lambda: sync(api),
     "splits": lambda: refresh_splits(api),
     "backfill": lambda: backfill(api, args.years),
     "daily": lambda: feeds.run_daily(api, db, start_run, finish_run),
     "universe": lambda: refresh_universe(api),
     "feeds-backfill": lambda: _feeds_backfill(api, args.years)}[args.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
