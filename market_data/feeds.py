"""Daily feeds stored next to the minute bars.

    short_volume    Massive /stocks/v1/short-volume      all tickers, per trading day
    short_interest  Massive /stocks/v1/short-interest    all tickers, per settlement date
    news            Massive /v2/reference/news           all articles, with per-ticker sentiment
    daily_bars      Massive /v2/aggs/grouped             all US tickers, unadjusted, per day
    cboe            Cboe daily history CSVs              VIX term structure, VVIX, SKEW, VXN

`run_daily` refreshes a recent window of each (re-reading a few days back so late or
corrected data is picked up); `backfill` loads history. Both are idempotent upserts.
"""
from __future__ import annotations

import csv
import io
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import psycopg
import requests
from psycopg.types.json import Jsonb

log = logging.getLogger("feeds")

API_BASE = "https://api.massive.com"
ET = ZoneInfo("America/New_York")
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
CBOE_SYMBOLS = ("VIX", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW", "VXN")

SHORT_VOLUME_COLS = (
    "ticker", "date", "total_volume", "short_volume", "exempt_volume", "non_exempt_volume",
    "short_volume_ratio", "nyse_short_volume", "nyse_short_volume_exempt",
    "nasdaq_carteret_short_volume", "nasdaq_carteret_short_volume_exempt",
    "nasdaq_chicago_short_volume", "nasdaq_chicago_short_volume_exempt",
    "adf_short_volume", "adf_short_volume_exempt")
SHORT_INTEREST_COLS = ("ticker", "settlement_date", "short_interest", "avg_daily_volume", "days_to_cover")
NEWS_COLS = ("id", "published_utc", "title", "author", "description", "article_url",
             "publisher", "tickers", "keywords", "raw")
DAILY_BAR_COLS = ("ticker", "date", "t", "o", "h", "l", "c", "v", "vw", "n")
CBOE_COLS = ("symbol", "date", "open", "high", "low", "close")


# --------------------------------------------------------------------------- storage
def upsert(conn: psycopg.Connection, table: str, cols: tuple[str, ...], key: tuple[str, ...],
           rows: list[tuple]) -> int:
    """COPY rows into a staging table, then INSERT ... ON CONFLICT DO UPDATE."""
    if not rows:
        return 0
    stage = "_stage_" + table.split(".")[-1]
    collist = ", ".join(cols)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in key) + ", fetched_at = now()"
    with conn.cursor() as cur:
        cur.execute(f"CREATE TEMP TABLE IF NOT EXISTS {stage} (LIKE {table} INCLUDING DEFAULTS) "
                    f"ON COMMIT DELETE ROWS")
        with cur.copy(f"COPY {stage} ({collist}) FROM STDIN") as cp:
            for r in rows:
                cp.write_row(r)
        # DISTINCT ON guards against a source repeating a key within one batch.
        cur.execute(f"INSERT INTO {table} ({collist}) "
                    f"SELECT DISTINCT ON ({', '.join(key)}) {collist} FROM {stage} "
                    f"ON CONFLICT ({', '.join(key)}) DO UPDATE SET {updates}")
        n = cur.rowcount
    conn.commit()
    return n


def weekdays(start: date, end: date) -> list[date]:
    """Weekdays from start to end inclusive, newest first. Holidays simply return no rows."""
    out, d = [], end
    while d >= start:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out


# --------------------------------------------------------------------------- fetchers
def fetch_short_volume(api, day: date) -> list[tuple]:
    res = list(api.paged(f"{API_BASE}/stocks/v1/short-volume", {"date": day.isoformat(), "limit": 50_000}))
    return [tuple(r.get(c) for c in SHORT_VOLUME_COLS) for r in res if r.get("ticker")]


def fetch_short_interest(api, since: date) -> list[tuple]:
    res = api.paged(f"{API_BASE}/stocks/v1/short-interest",
                    {"settlement_date.gte": since.isoformat(), "limit": 50_000})
    return [tuple(r.get(c) for c in SHORT_INTEREST_COLS) for r in res if r.get("ticker")]


def fetch_news(api, day: date) -> list[tuple]:
    nxt = day + timedelta(days=1)
    res = api.paged(f"{API_BASE}/v2/reference/news",
                    {"published_utc.gte": f"{day.isoformat()}T00:00:00Z",
                     "published_utc.lt": f"{nxt.isoformat()}T00:00:00Z",
                     "sort": "published_utc", "order": "asc", "limit": 1000})
    rows = []
    for a in res:
        if not a.get("id"):
            continue
        rows.append((a["id"], a.get("published_utc"), a.get("title"), a.get("author"),
                     a.get("description"), a.get("article_url"), (a.get("publisher") or {}).get("name"),
                     a.get("tickers") or [], a.get("keywords") or [], Jsonb(a)))
    return rows


def fetch_daily_bars(api, day: date) -> list[tuple]:
    payload = api.get(f"{API_BASE}/v2/aggs/grouped/locale/us/market/stocks/{day.isoformat()}",
                      {"adjusted": "false"})
    return [(b["T"], day, b.get("t"), b.get("o"), b.get("h"), b.get("l"), b.get("c"),
             b.get("v"), b.get("vw"), b.get("n")) for b in payload.get("results") or [] if b.get("T")]


def fetch_cboe(symbol: str) -> list[tuple]:
    r = requests.get(CBOE_URL.format(symbol), timeout=60)
    r.raise_for_status()
    rows = []
    for rec in csv.DictReader(io.StringIO(r.text)):
        rec = {k.strip().upper(): (v or "").strip() for k, v in rec.items() if k}
        try:
            d = datetime.strptime(rec["DATE"], "%m/%d/%Y").date()
        except (KeyError, ValueError):
            continue
        num = lambda k: float(rec[k]) if rec.get(k) not in (None, "", ".") else None
        close = num("CLOSE") if "CLOSE" in rec else num(symbol)    # VVIX/SKEW: DATE,<SYMBOL>
        rows.append((symbol, d, num("OPEN"), num("HIGH"), num("LOW"), close))
    return rows


# --------------------------------------------------------------------------- jobs
def _per_day(api, db, table, cols, key, fetch, days: list[date], workers: int) -> tuple[int, int]:
    """Fetch one day per task in parallel; each thread writes on its own connection."""
    def task(d: date) -> int:
        try:
            return upsert(db(), table, cols, key, fetch(api, d))
        except Exception:
            db().rollback()          # leave this thread's connection usable for its next day
            raise

    rows = errors = 0
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(task, d): d for d in days}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows += f.result()
            except Exception as e:
                errors += 1
                log.error("%s %s failed: %s", table, futs[f], e)
            if i % 100 == 0:
                log.info("  %s: %d/%d days, %s rows", table, i, len(days), f"{rows:,}")
    return rows, errors


def run_feeds(api, db, start_run, finish_run, start: date, end: date, kind: str,
              short_interest_since: date | None = None, workers: int = 4) -> None:
    """Load every feed for [start, end]."""
    days = weekdays(start, end)
    conn = db()
    jobs = [
        ("short_volume", lambda: _per_day(api, db, "raw.short_volume", SHORT_VOLUME_COLS,
                                          ("ticker", "date"), fetch_short_volume, days, workers)),
        ("daily_bars", lambda: _per_day(api, db, "raw.daily_bars", DAILY_BAR_COLS,
                                        ("ticker", "date"), fetch_daily_bars, days, workers)),
        ("news", lambda: _per_day(api, db, "raw.news", NEWS_COLS, ("id",),
                                  fetch_news, _all_days(start, end), workers)),
        ("short_interest", lambda: (upsert(conn, "raw.short_interest", SHORT_INTEREST_COLS,
                                           ("ticker", "settlement_date"), fetch_short_interest(api, short_interest_since or start)), 0)),
        ("cboe", lambda: _cboe(conn)),
    ]
    for name, job in jobs:
        rid = start_run(conn, f"{kind}:{name}")
        try:
            rows, errors = job()
            finish_run(conn, rid, 0, rows, errors)
            log.info("%s %s: %s rows, %d errors", kind, name, f"{rows:,}", errors)
        except Exception as e:                       # one feed failing must not stop the others
            conn.rollback()
            finish_run(conn, rid, 0, 0, 1, str(e))
            log.exception("%s %s failed", kind, name)


def _all_days(start: date, end: date) -> list[date]:
    """News is published every day, weekends included."""
    return [end - timedelta(days=i) for i in range((end - start).days + 1)]


def _cboe(conn) -> tuple[int, int]:
    rows = errors = 0
    for sym in CBOE_SYMBOLS:
        try:
            rows += upsert(conn, "raw.cboe_index_daily", CBOE_COLS, ("symbol", "date"), fetch_cboe(sym))
        except Exception as e:
            conn.rollback()
            errors += 1
            log.error("cboe %s failed: %s", sym, e)
    return rows, errors


def run_daily(api, db, start_run, finish_run) -> None:
    """Nightly refresh: last 7 days of per-day feeds (late corrections), last 75 days of short
    interest (two settlement cycles plus publication lag), and the full Cboe files."""
    today = datetime.now(ET).date()      # Eastern: the 20:20 ET run is already tomorrow in UTC
    run_feeds(api, db, start_run, finish_run, today - timedelta(days=7), today, "daily",
              short_interest_since=today - timedelta(days=75))
