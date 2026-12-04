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
| `raw.ingest_state` | Newest stored bar and backfill progress per ticker. |
| `raw.collector_runs` | One row per run: when, market status, rows written, errors. |

Unadjusted prices are stored so history never shifts after a split. Massive's
`adjusted=true` is relative to *today*, so it changes old bars every time a split happens.

## Schedule

Mon–Fri at :20 past the hour from 10:20 to 16:20 ET, plus 20:20 for after-hours.
Starter data is 15 minutes delayed, so each run collects every bar through :05.
Each run starts from the newest stored bar per ticker (minus a 30-minute overlap to pick up
corrections), so a missed run loses nothing. Daytime runs skip market holidays. The ticker
list is `universe/sp500.txt`.

## Commands (on the server)

```bash
cd /opt/market-data
docker compose logs -f collector                                   # live log
docker compose exec collector python collector.py status           # rows, size, freshness, last runs
docker compose exec collector python collector.py sync             # sync now
docker compose run -d --rm --name md-backfill collector python collector.py backfill --years 2   # resumable; follow with: docker logs -f md-backfill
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
