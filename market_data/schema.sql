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
