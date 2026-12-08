# market_data: Massive minute bars in Postgres

Saves the raw 1-minute bars from the Massive (formerly Polygon.io) Stocks Starter
subscription for the S&P 500 into PostgreSQL + TimescaleDB on the EC2 server, and
keeps it current every hour while the market is open.

```
Massive API ──► collector (hourly, Mon–Fri) ──► Postgres/TimescaleDB on vol-scanner EC2
                                               └ 127.0.0.1:5432 only (SSH tunnel to reach it)
```

## What is stored

| Table | Contents |
|---|---|
| `raw.minute_bars` | One row per ticker per minute, exactly as Massive returns it (`t o h l c v vw n otc`), **unadjusted** (`adjusted=false`), all sessions 04:00–20:00 ET. Primary key `(ticker, ts)`. Chunks older than 14 days are compressed automatically. |
| `raw.splits` | Stock splits, refreshed nightly, for adjusting prices on read. |
| `raw.universe` | Every ticker followed: S&P 500 membership, still-listed flag, and join/leave/delist dates. |
| `raw.ingest_state` | Newest stored bar and backfill progress per ticker. |
| `raw.collector_runs` | One row per run: when, market status, rows written, errors. |
| `raw.short_volume` | Daily off-exchange short volume and short-volume ratio (%) for every US ticker, by venue (Massive, from FINRA). |
| `raw.short_interest` | Short interest, average daily volume and days to cover, per ticker per twice-monthly settlement date. |
| `raw.news` | Every Massive news article: title, publisher, tickers, keywords, and the full response in `raw` (jsonb). |
| `raw.news_sentiment` | View: one row per article per ticker with Massive's sentiment (`positive` / `neutral` / `negative`) and reasoning. |
| `raw.daily_bars` | Unadjusted daily OHLCV for **every** US ticker (about 11,000 a day), from Massive's grouped daily bars. |
| `raw.cboe_index_daily` | Cboe VIX, VIX9D, VIX3M, VIX6M, VXN (OHLC) and VVIX, SKEW (close only), full history. |

Unadjusted prices are stored so history never shifts after a split. Massive's
`adjusted=true` is relative to *today*, so it changes old bars every time a split happens.

## Schedule

Mon–Fri at :20 past the hour from 10:20 to 16:20 ET, plus 20:20 for after-hours.
Starter data is 15 minutes delayed, so each run collects every bar through :05.
The 20:20 run also refreshes the daily feeds: the last 7 days of short volume, news and
daily bars (to pick up late corrections), the last 75 days of short interest, and the full
Cboe files. Each run starts from the newest stored bar per ticker (minus a 30-minute overlap to pick up
corrections), so a missed run loses nothing. Daytime runs skip market holidays.

## Which tickers

`raw.universe` decides. Every night the collector reads the current S&P 500 list from
Wikipedia's "List of S&P 500 companies". New members are added and backfilled 2 years
automatically. A ticker that leaves the index **keeps being collected while it is still
listed**, and stops only when Massive reports it inactive (acquired or delisted). Its
history stays in the database either way. `universe/sp500.txt` only seeds the very first run.

```sql
SELECT ticker, in_sp500, listed, joined_sp500_at, left_sp500_at, delisted_at
FROM raw.universe WHERE NOT in_sp500 OR joined_sp500_at IS NOT NULL ORDER BY ticker;
```

## Commands (on the server)

```bash
cd /opt/market-data
docker compose logs -f collector                                   # live log
docker compose exec collector python collector.py status           # rows, size, freshness, last runs
docker compose exec collector python collector.py sync             # sync now
docker compose run -d --rm --name md-backfill collector python collector.py backfill --years 2   # resumable; follow with: docker logs -f md-backfill
docker compose exec collector python collector.py daily            # refresh daily feeds now
docker compose run -d --rm --name md-feeds collector python collector.py feeds-backfill --years 2
docker compose exec db psql -U market market                       # SQL shell
```

## Query it from your PC

Open a tunnel, then connect any client (DBeaver, pandas, psql) to `localhost:15432`,
database `market`, user `market`. The password is `POSTGRES_PASSWORD` in
`/opt/market-data/.env` on the server.

```powershell
ssh -i $HOME\.ssh\vol_scanner_deploy -N -L 15432:127.0.0.1:5432 ubuntu@18.221.202.94
```

```python
import pandas as pd, sqlalchemy as sa
eng = sa.create_engine("postgresql+psycopg://market:<password>@localhost:15432/market")
df = pd.read_sql("""
    SELECT ts, o, h, l, c, v FROM raw.minute_bars
    WHERE ticker = 'AAPL' AND ts >= now() - interval '5 days' ORDER BY ts""", eng)
```

Hourly bars, regular session only:

```sql
SELECT time_bucket('1 hour', ts, 'America/New_York') AS hour,
       first(o, ts) AS o, max(h) AS h, min(l) AS l, last(c, ts) AS c, sum(v) AS v
FROM raw.minute_bars
WHERE ticker = 'AAPL'
  AND (ts AT TIME ZONE 'America/New_York')::time >= '09:30'
  AND (ts AT TIME ZONE 'America/New_York')::time <  '16:00'
GROUP BY 1 ORDER BY 1;
```

VIX term structure (contango when VIX3M > VIX) and an S&P 500 stock's short-volume ratio:

```sql
SELECT v.date, v.close AS vix, m.close AS vix3m, m.close / v.close - 1 AS contango
FROM raw.cboe_index_daily v JOIN raw.cboe_index_daily m ON m.date = v.date AND m.symbol = 'VIX3M'
WHERE v.symbol = 'VIX' ORDER BY v.date DESC LIMIT 20;

SELECT date, short_volume_ratio FROM raw.short_volume WHERE ticker = 'TSLA' ORDER BY date DESC LIMIT 20;

SELECT published_utc, sentiment, title FROM raw.news_sentiment
WHERE ticker = 'NVDA' ORDER BY published_utc DESC LIMIT 20;
```

## Install or update

From your PC, copy this folder to the server and run the deploy script:

```powershell
scp -i $HOME\.ssh\vol_scanner_deploy -r market_data ubuntu@18.221.202.94:~/
ssh -i $HOME\.ssh\vol_scanner_deploy ubuntu@18.221.202.94 "bash ~/market_data/deploy.sh"
```

The first run creates `/opt/market-data/.env`. It reuses the Massive key in
`/opt/vol-scanner/.env` and generates a random database password. Data lives in the
`market-data_pgdata` Docker volume on the server's disk.

## Cost and size

No new AWS resources: it runs on the existing t3.medium. Two years of S&P 500 minute
bars is roughly 150 million rows, a few GB once compressed. The server has 30 GB of disk.
