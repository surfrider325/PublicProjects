"""Which tickers the collector follows.

raw.universe tracks every ticker ever followed. A ticker is collected while it is in
the S&P 500 OR still listed: when one leaves the index it keeps being collected until
Massive reports it no longer active (acquired, delisted, renamed). History is never
deleted. The S&P 500 membership comes from Wikipedia's "List of S&P 500 companies"
table, read nightly.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

log = logging.getLogger("universe")
ET = ZoneInfo("America/New_York")
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_PAGE = "List of S&P 500 companies"
USER_AGENT = "market-data-collector/1.0 (github.com/surfrider325/PublicProjects)"
MIN_MEMBERS = 490          # sanity floor: a smaller parse means the page changed, so keep the old list

SYMBOL_TEMPLATE = re.compile(r"\{\{\s*[A-Za-z]*Symbol\s*\|\s*([A-Za-z][A-Za-z.\-]*)", re.I)
# any other template whose first argument looks like a symbol, e.g. {{BZX link|CBOE}}
SYMBOL_TEMPLATE_ANY = re.compile(r"\{\{\s*[A-Za-z][A-Za-z ]*\|\s*([A-Z][A-Z.\-]{0,6})\s*[|}]")


def sp500_members() -> list[str]:
    r = requests.get(WIKI_API, headers={"User-Agent": USER_AGENT}, timeout=30, params={
        "action": "parse", "page": WIKI_PAGE, "prop": "wikitext", "format": "json", "formatversion": 2})
    r.raise_for_status()
    wt = r.json()["parse"]["wikitext"]
    start = wt.find('id="constituents"')
    start = wt.rfind("{|", 0, start) if start != -1 else wt.find("{|")
    table = wt[start: wt.find("\n|}", start)]
    out = []
    for row in table.split("\n|-")[1:]:              # first chunk is the header
        if row.strip().startswith("!"):
            continue                                 # header row
        m = SYMBOL_TEMPLATE.search(row) or SYMBOL_TEMPLATE_ANY.search(row)
        if not m:
            cells = [c.strip() for c in re.split(r"\|\|", row.split("\n", 1)[-1]) if c.strip()]
            if cells and re.fullmatch(r"[A-Z][A-Z.\-]{0,6}", cells[0]):
                out.append(cells[0])
            elif "[[" in row:
                log.warning("could not read a symbol from row: %s", row[:120].replace("\n", " "))
            continue
        out.append(m.group(1).upper())
    return sorted(set(out))


def ticker_active(api, ticker: str) -> tuple[bool, str | None]:
    """(still listed, name). Massive returns NOT_FOUND for tickers that are no longer active."""
    try:
        j = api.get(f"https://api.massive.com/v3/reference/tickers/{ticker}")
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return False, None
        raise
    res = j.get("results") or {}
    return bool(res.get("active")), res.get("name")


def seed_from_file(conn, path: Path) -> None:
    """First run only: start from the bundled list so nothing already collected is dropped."""
    if conn.execute("SELECT count(*) FROM raw.universe").fetchone()[0]:
        return
    tickers = [t.strip().upper() for t in path.read_text().splitlines() if t.strip() and not t.startswith("#")]
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO raw.universe (ticker, in_sp500, listed) VALUES (%s, TRUE, TRUE) "
                        "ON CONFLICT DO NOTHING", [(t,) for t in tickers])
    conn.commit()
    log.info("universe seeded with %d tickers from %s", len(tickers), path.name)


def active_tickers(conn) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT ticker FROM raw.universe WHERE in_sp500 OR listed ORDER BY ticker").fetchall()]


def refresh(api, conn, seed_file: Path) -> dict:
    """Update membership and listing status. Returns a summary including newly added tickers."""
    seed_from_file(conn, seed_file)
    members = sp500_members()
    if len(members) < MIN_MEMBERS:
        raise RuntimeError(f"only {len(members)} S&P 500 symbols parsed; keeping the existing list")
    today = datetime.now(ET).date()
    before = set(active_tickers(conn))
    known = dict(conn.execute("SELECT ticker, in_sp500 FROM raw.universe").fetchall())

    with conn.cursor() as cur:
        for t in members:                                    # current members
            cur.execute("""INSERT INTO raw.universe (ticker, in_sp500, listed, joined_sp500_at, last_checked)
                           VALUES (%s, TRUE, TRUE, %s, now())
                           ON CONFLICT (ticker) DO UPDATE SET in_sp500 = TRUE, listed = TRUE,
                               left_sp500_at = NULL, delisted_at = NULL, last_checked = now(),
                               joined_sp500_at = CASE WHEN raw.universe.in_sp500 THEN raw.universe.joined_sp500_at
                                                      ELSE EXCLUDED.joined_sp500_at END""", (t, today))
        left = [t for t, inside in known.items() if inside and t not in members]
        for t in left:
            cur.execute("UPDATE raw.universe SET in_sp500 = FALSE, left_sp500_at = %s WHERE ticker = %s",
                        (today, t))
    conn.commit()

    # Former members: keep collecting while still listed.
    former = [r[0] for r in conn.execute(
        "SELECT ticker FROM raw.universe WHERE NOT in_sp500 AND listed").fetchall()]
    delisted = []
    for t in former:
        active, name = ticker_active(api, t)
        conn.execute("UPDATE raw.universe SET listed = %s, name = COALESCE(%s, name), last_checked = now(), "
                     "delisted_at = CASE WHEN %s THEN NULL ELSE %s END WHERE ticker = %s",
                     (active, name, active, today, t))
        if not active:
            delisted.append(t)
    conn.commit()

    after = set(active_tickers(conn))
    summary = {"members": len(members), "collected": len(after),
               "added": sorted(after - before), "left_index": sorted(left),
               "stopped": sorted(before - after), "former_still_listed": sorted(set(former) - set(delisted))}
    log.info("universe: %d in S&P 500, %d collected; added %s; left index %s; stopped %s",
             summary["members"], summary["collected"], summary["added"] or "-",
             summary["left_index"] or "-", summary["stopped"] or "-")
    return summary
