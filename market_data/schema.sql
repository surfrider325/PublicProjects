-- Market data store for the Massive (formerly Polygon.io) Stocks Starter feed.
-- Applied automatically by `collector.py` on every start; safe to re-run.
--
-- raw.minute_bars holds bars exactly as Massive returns them from
-- /v2/aggs/ticker/{ticker}/range/1/minute with adjusted=false: unadjusted prices,
-- all sessions (pre-market, regular, after-hours). Split adjustments can be
-- derived later from raw.splits, so stored history never changes underneath you.

CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.minute_bars (
    ticker      text             NOT NULL,
    ts          timestamptz      NOT NULL,   -- bar start, from t
    t           bigint           NOT NULL,   -- Massive field t: Unix ms, as returned
    o           double precision,
    h           double precision,
    l           double precision,
    c           double precision,
    v           double precision,
    vw          double precision,
    n           bigint,
    otc         boolean,
    fetched_at  timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, ts)
);

SELECT create_hypertable('raw.minute_bars', by_range('ts', INTERVAL '7 days'), if_not_exists => TRUE);

DO $$
BEGIN
    IF NOT (SELECT compression_enabled FROM timescaledb_information.hypertables
            WHERE hypertable_schema = 'raw' AND hypertable_name = 'minute_bars') THEN
        ALTER TABLE raw.minute_bars SET (
            timescaledb.compress,
            timescaledb.compress_segmentby = 'ticker',
            timescaledb.compress_orderby   = 'ts'
        );
    END IF;
END $$;
-- Compress chunks once they are 14 days old (about 10x smaller on disk).
SELECT add_compression_policy('raw.minute_bars', INTERVAL '14 days', if_not_exists => TRUE);

-- Stock splits, so unadjusted bars can be adjusted on read.
CREATE TABLE IF NOT EXISTS raw.splits (
    id              text PRIMARY KEY,
    ticker          text NOT NULL,
    execution_date  date NOT NULL,
    split_from      double precision,
    split_to        double precision,
    fetched_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS splits_ticker_date ON raw.splits (ticker, execution_date);

-- Per-ticker progress, so every run picks up exactly where the last one stopped.
CREATE TABLE IF NOT EXISTS raw.ingest_state (
    ticker          text PRIMARY KEY,
    last_ts         timestamptz,     -- newest bar stored
    backfilled_from date,            -- oldest day the backfill has covered
    updated_at      timestamptz NOT NULL DEFAULT now()
);

-- One row per collector run, for monitoring.
CREATE TABLE IF NOT EXISTS raw.collector_runs (
    id           bigserial PRIMARY KEY,
    kind         text NOT NULL,          -- hourly | backfill | splits | manual
    started_at   timestamptz NOT NULL DEFAULT now(),
    finished_at  timestamptz,
    market       text,                   -- Massive market status at start
    tickers      int,
    rows         bigint,
    errors       int,
    note         text
);

-- ---------------------------------------------------------------------------
-- Daily feeds (feeds.py). Refreshed by the 20:20 ET run; history via
-- `collector.py feeds-backfill`. All rows are stored as the source returns them.

-- Massive /stocks/v1/short-volume: FINRA off-exchange short volume, all tickers, per day.
CREATE TABLE IF NOT EXISTS raw.short_volume (
    ticker                              text NOT NULL,
    date                                date NOT NULL,
    total_volume                        double precision,
    short_volume                        double precision,
    exempt_volume                       double precision,
    non_exempt_volume                   double precision,
    short_volume_ratio                  double precision,   -- percent, as returned
    nyse_short_volume                   double precision,
    nyse_short_volume_exempt            double precision,
    nasdaq_carteret_short_volume        double precision,
    nasdaq_carteret_short_volume_exempt double precision,
    nasdaq_chicago_short_volume         double precision,
    nasdaq_chicago_short_volume_exempt  double precision,
    adf_short_volume                    double precision,
    adf_short_volume_exempt             double precision,
    fetched_at                          timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, date)
);
CREATE INDEX IF NOT EXISTS short_volume_date ON raw.short_volume (date);

-- Massive /stocks/v1/short-interest: positions as of each twice-monthly settlement date.
CREATE TABLE IF NOT EXISTS raw.short_interest (
    ticker            text NOT NULL,
    settlement_date   date NOT NULL,
    short_interest    bigint,
    avg_daily_volume  bigint,
    days_to_cover     double precision,
    fetched_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, settlement_date)
);
CREATE INDEX IF NOT EXISTS short_interest_date ON raw.short_interest (settlement_date);

-- Massive /v2/reference/news: one row per article; `raw` keeps the full response
-- (publisher, image, insights). Use raw.news_sentiment for per-ticker sentiment.
CREATE TABLE IF NOT EXISTS raw.news (
    id             text PRIMARY KEY,
    published_utc  timestamptz NOT NULL,
    title          text,
    author         text,
    description    text,
    article_url    text,
    publisher      text,
    tickers        text[],
    keywords       text[],
    raw            jsonb NOT NULL,
    fetched_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS news_published ON raw.news (published_utc);
CREATE INDEX IF NOT EXISTS news_tickers ON raw.news USING gin (tickers);

CREATE OR REPLACE VIEW raw.news_sentiment AS
SELECT n.id AS news_id, n.published_utc, i->>'ticker' AS ticker,
       i->>'sentiment' AS sentiment, i->>'sentiment_reasoning' AS sentiment_reasoning, n.title
FROM raw.news n, jsonb_array_elements(COALESCE(n.raw->'insights', '[]'::jsonb)) i;

-- Massive /v2/aggs/grouped (adjusted=false): one unadjusted daily bar per US ticker per day.
CREATE TABLE IF NOT EXISTS raw.daily_bars (
    ticker      text NOT NULL,
    date        date NOT NULL,
    t           bigint,          -- Massive field t: Unix ms, as returned
    o           double precision,
    h           double precision,
    l           double precision,
    c           double precision,
    v           double precision,
    vw          double precision,
    n           bigint,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, date)
);
CREATE INDEX IF NOT EXISTS daily_bars_date ON raw.daily_bars (date);

-- Cboe volatility indexes (cdn.cboe.com daily history CSVs). VVIX and SKEW publish a close only.
CREATE TABLE IF NOT EXISTS raw.cboe_index_daily (
    symbol      text NOT NULL,   -- VIX, VIX9D, VIX3M, VIX6M, VVIX, SKEW, VXN
    date        date NOT NULL,
    open        double precision,
    high        double precision,
    low         double precision,
    close       double precision,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, date)
);

-- Tickers the collector follows (see universe.py). Collected while in_sp500 OR listed.
CREATE TABLE IF NOT EXISTS raw.universe (
    ticker           text PRIMARY KEY,
    in_sp500         boolean NOT NULL,
    listed           boolean NOT NULL DEFAULT TRUE,
    name             text,
    joined_sp500_at  date,          -- first seen in the index by this collector (NULL = before tracking began)
    left_sp500_at    date,
    delisted_at      date,
    last_checked     timestamptz
);
