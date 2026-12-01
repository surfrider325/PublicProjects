# Volatility Expansion Scanner

Ranks S&P 500 stocks by how much they are expected to **move** over the next 5 sessions and shows a calibrated price range for each. It makes **no directional call**. That's deliberate: the research below found that technical indicators predict volatility well and direction not at all.

## Run locally

```
pip install -r requirements.txt
streamlit run vol_scanner_app.py        # or launch_vol_scanner.bat (port 8502)
```

The app scores each stock with `models/vol5_lgbm.txt` and shows three tabs:

- **Scanner**: shows the expansion ratio (predicted next-5-day vol ÷ trailing 20-day vol), the expected ±1σ 5-day move, and 68% / 90% price ranges. The table is sortable and downloadable.
- **Ticker detail**: shows a candlestick chart with a 5-session range cone and the stock's out-of-sample track record.
- **Model card**: shows the walk-forward results, a live check of every prediction made after training ended, the decile lift and the feature importance.

### Data sources (`vol_data.py`, set with `DATA_SOURCE`)

| Source | When it's used | Notes |
|---|---|---|
| `massive` | the default whenever `MASSIVE_API_KEY` is set | Massive's grouped-daily endpoint returns every stock's bar in one request. The cache sits in `DATA_DIR/daily_bars.parquet`: the first fill takes about 45 seconds, later refreshes are one call. Splits and reused tickers are handled automatically. Use this in the cloud. |
| `yfinance` | when no Massive key is set | Fine at home. Yahoo often blocks cloud IP addresses. |
| `fixture` | tests and CI | Reads a parquet file named in `VOL_FIXTURE`. |

Other settings: `MODEL_DIR`, `UNIVERSE_FILE` (default `universe/sp500.txt`), `DATA_DIR` (default `./data`).

## Deploy

On every merge to `ray`, GitHub Actions tests the app, builds the Docker image and deploys it to an AWS Lightsail server. See [`deploy/README.md`](deploy/README.md) for the one-time setup.

## Tests

```
pip install -r requirements-dev.txt
pytest -q tests
```

The tests cover:
- **No look-ahead:** features don't change when future bars are altered.
- **Scale-free features:** multiplying all prices by 10 leaves them unchanged.
- **Model contract:** the model and the feature code still match.
- **Data handling:** session dates, parsing, and trimming history for reused tickers.
- **App smoke test:** a full headless run of the app on synthetic data.

## Retrain

```
python vol_model_train.py
```

Retraining needs the local Massive store (`C:\market_data\vol\vol_panel.parquet`) and `massive_feed.py`. It writes `models/vol5_lgbm.txt`, `vol5_meta.json` and `vol5_oos.parquet`. The last file holds the out-of-sample track record (~19 MB) and isn't committed.

## Validation (trained through 2026-09-18, 472 tickers)

| | Rank-IC vs realised 5-day move | 68% range hit rate | 90% range hit rate |
|---|---|---|---|
| Walk-forward test, 2023-07 to 2026-09 | 0.305 (naive trailing vol: 0.247) | 63–74% by block | 87–94% by block |
| Live, after training (2026-09-21 to 11-20, 22k stock-days) | 0.370 (naive: 0.319) | 66.8% | 89.7% |

- **Decile lift:** in the top predicted-expansion decile, realised 5-day moves were 2.4× those in the bottom decile.
- **Validation design:** expanding-window training, 6-month test blocks, and a 20-session purge between train and test. The range multipliers were sized from earlier blocks only.

## Research behind it (`research/`)

- `breakout_app_backtest.py` replicates the old breakout_detector composite and backtests it over about 449k stock-days. It found no directional edge at 1, 5, 10 or 20 days. It also found that the score is 0.994-correlated with 100-day range position, and that the "Strong" labels can never fire.
- `indicator_lab.py` runs 52 technical indicators through a walk-forward LightGBM model with a shuffled-label control:
  - **Direction:** out-of-sample IC +0.006 (t 0.6), no better than the control.
  - **Volatility:** IC 0.43, stable in every half-year.

## Limits

- **No event data:** earnings dates, news and options implied vol aren't inputs, and scheduled events cause the biggest misses.
- **Different data sources:** the model trains on Massive-derived daily bars and the app scores on yfinance bars. The features are scale-free ratios, so this transfers.
- **Survivorship bias:** the universe is today's S&P 500 members. The model hasn't been tested on small caps.
