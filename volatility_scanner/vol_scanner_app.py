"""
Volatility Expansion Scanner — Streamlit app
============================================
Ranks S&P 500 stocks by how much they are expected to MOVE over the next
5 sessions (direction-neutral), using the LightGBM model trained by
vol_model_train.py.

Why direction-neutral: a walk-forward test of 52 technical indicators
(indicator_lab.py) found no out-of-sample skill for direction, but strong,
stable skill for upcoming volatility.

Run:   streamlit run vol_scanner_app.py
Needs: models/vol5_lgbm.txt + models/vol5_meta.json  (python vol_model_train.py)
"""
from __future__ import annotations
import json
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import lightgbm as lgb
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import vol_features as vf

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"
DEFAULT_UNIVERSE = Path(r"C:\Users\rcsch\OneDrive\Documents\massive\sp500.txt")
ET = ZoneInfo("America/New_York")
DARK = dict(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(family="monospace", size=12), margin=dict(l=40, r=20, t=40, b=30))

st.set_page_config(page_title="Volatility Expansion Scanner", page_icon="🌋", layout="wide")


# ───────────────────────── model + data ─────────────────────────
@st.cache_resource
def load_model():
    meta = json.loads((MODEL_DIR / "vol5_meta.json").read_text())
    booster = lgb.Booster(model_file=str(MODEL_DIR / "vol5_lgbm.txt"))
    oos_path = MODEL_DIR / "vol5_oos.parquet"
    oos = pd.read_parquet(oos_path) if oos_path.exists() else None
    return booster, meta, oos


def read_universe(path: str) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()
    return [l.strip().upper() for l in lines if l.strip() and not l.startswith("#")]


def yf_sym(t: str) -> str:
    return t.replace(".", "-")


@st.cache_data(ttl=900, show_spinner=False)
def fetch_bars(tickers: tuple[str, ...], period: str = "2y") -> dict[str, pd.DataFrame]:
    """Batch daily OHLCV from yfinance -> {ticker: frame}. Includes SPY under 'SPY'."""
    syms = sorted({yf_sym(t) for t in tickers} | {"SPY"})
    raw = yf.download(syms, period=period, interval="1d", auto_adjust=True,
                      progress=False, group_by="ticker", threads=True)
    out = {}
    for s in syms:
        try:
            d = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            d.index = pd.to_datetime(d.index).tz_localize(None)
            if len(d):
                out[s] = d
        except KeyError:
            continue
    # yfinance batch downloads sometimes omit the latest session for some symbols; retry those.
    if out:
        newest = max(d.index.max() for d in out.values())
        stale = [s for s in syms if s not in out or out[s].index.max() < newest]
        if stale:
            again = yf.download(stale, period=period, interval="1d", auto_adjust=True,
                                progress=False, group_by="ticker", threads=False)
            for s in stale:
                try:
                    d = again[s] if isinstance(again.columns, pd.MultiIndex) else again
                    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    d.index = pd.to_datetime(d.index).tz_localize(None)
                    if len(d) and (s not in out or d.index.max() > out[s].index.max()):
                        out[s] = d
                except KeyError:
                    continue
    return out


def drop_partial_session(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """During market hours the last bar is incomplete; the model was trained on full sessions."""
    now = datetime.now(ET)
    if now.time() >= dtime(16, 15) or now.weekday() >= 5:
        return bars
    today = pd.Timestamp(now.date())
    return {t: (d[d.index < today]) for t, d in bars.items()}


@st.cache_data(ttl=900, show_spinner=False)
def score_all(tickers: tuple[str, ...], include_partial: bool):
    booster, meta, _ = load_model()
    bars = fetch_bars(tickers)
    if not include_partial:
        bars = drop_partial_session(bars)
    spy = bars.pop("SPY")
    frame = vf.build_frame(bars, spy, with_target=False)
    X = meta["features"]
    frame = frame.dropna(subset=["rms20", "rms120_over_20"])
    frame["pred"] = booster.predict(frame[X])
    frame["sig_d"] = frame["rms20"] * np.exp(frame["pred"])
    frame["sig5"] = frame["sig_d"] * np.sqrt(vf.H)
    return frame, spy


def snapshot(frame: pd.DataFrame, k: dict) -> tuple[pd.DataFrame, pd.Timestamp]:
    last = frame.sort_values("day").groupby("ticker").tail(1).copy()
    # keep names whose latest bar is within 4 calendar days of the newest (drops halted / delisted)
    last = last[last["day"] >= last["day"].max() - pd.Timedelta(days=4)]
    c = last["close"]
    out = pd.DataFrame({
        "Ticker": last["ticker"].values,
        "Bar date": last["day"].dt.date.values,
        "Close": c.values,
        "Vol now (20d, ann.)": (last["rms20"] * np.sqrt(252)).values,
        "Vol next 5d (pred, ann.)": (last["sig_d"] * np.sqrt(252)).values,
        "Expansion ×": np.exp(last["pred"]).values,
        "±1σ 5d move %": (last["sig5"] * 100).values,
        "68% low": (c * np.exp(-k["68"] * last["sig5"])).values,
        "68% high": (c * np.exp(k["68"] * last["sig5"])).values,
        "90% low": (c * np.exp(-k["90"] * last["sig5"])).values,
        "90% high": (c * np.exp(k["90"] * last["sig5"])).values,
        "Squeeze": np.where(last["squeeze_on"] > 0, "●", "").astype(str),
        "Vol pctile (120d)": (last["rms20_pctile_120"] * 100).values,
    })
    out["Expansion rank"] = out["Expansion ×"].rank(pct=True) * 100
    return out, last["day"].max()


def live_validation(frame: pd.DataFrame, trained_through: str, k: dict) -> dict | None:
    """Predictions made AFTER the model's training data ended, scored against what happened."""
    f = frame.sort_values(["ticker", "day"]).copy()
    f["ret5_fwd"] = f.groupby("ticker")["close"].transform(lambda s: np.log(s.shift(-vf.H) / s))
    v = f[(f["day"] > pd.Timestamp(trained_through)) & f["ret5_fwd"].notna()].copy()
    if len(v) < 200:
        return None
    v["z"] = v["ret5_fwd"].abs() / v["sig5"]
    v["naive5"] = v["rms20"] * np.sqrt(vf.H)
    ic = v.groupby("day").apply(lambda g: g["sig5"].corr(g["ret5_fwd"].abs(), method="spearman"))
    icn = v.groupby("day").apply(lambda g: g["naive5"].corr(g["ret5_fwd"].abs(), method="spearman"))
    return {"n": len(v), "days": v["day"].nunique(), "first": v["day"].min(), "last": v["day"].max(),
            "cover68": float((v["z"] <= k["68"]).mean()), "cover90": float((v["z"] <= k["90"]).mean()),
            "ic": float(ic.mean()), "ic_naive": float(icn.mean())}


def cone_chart(tkr: str, bars: pd.DataFrame, row: pd.Series, k: dict) -> go.Figure:
    d = bars.tail(60)
    fig = go.Figure(go.Candlestick(x=list(d.index), open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                   increasing_line_color="#00cc88", decreasing_line_color="#ff4466", name=tkr))
    c0, sd = float(row["close"]), float(row["sig_d"])
    fut = list(pd.bdate_range(d.index[-1], periods=vf.H + 1))
    j = np.arange(vf.H + 1)
    for lvl, col, edge in [("90", "rgba(255,170,0,0.18)", "rgba(255,170,0,0.7)"),
                           ("68", "rgba(100,180,255,0.35)", "rgba(100,180,255,0.9)")]:
        hi = c0 * np.exp(k[lvl] * sd * np.sqrt(j)); lo = c0 * np.exp(-k[lvl] * sd * np.sqrt(j))
        fig.add_trace(go.Scatter(x=fut + fut[::-1], y=list(hi) + list(lo[::-1]), mode="lines",
                                 fill="toself", fillcolor=col, line=dict(width=1, color=edge),
                                 name=f"{lvl}% range: ${lo[-1]:,.2f} – ${hi[-1]:,.2f}"))
    fig.add_trace(go.Scatter(x=[fut[0], fut[-1]], y=[c0, c0], mode="lines",
                             line=dict(color="#888", dash="dot", width=1), name=f"last close ${c0:,.2f}"))
    fig.update_layout(**DARK, height=520, xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=-0.12),
                      title=f"{tkr} — expected 5-session range (direction-neutral)")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])],
                     range=[d.index[0] - pd.Timedelta(days=1), fut[-1] + pd.Timedelta(hours=18)])
    return fig


def track_record_chart(tkr: str, oos: pd.DataFrame, frame: pd.DataFrame, trained_through: str) -> go.Figure | None:
    """Predicted ±1σ 5d move vs the realised |5d move| — walk-forward OOS history + live period."""
    hist = oos[oos["ticker"].isin([tkr, tkr.replace("-", ".")])][["day", "sig5", "absret5"]] if oos is not None else pd.DataFrame()
    f = frame[frame["ticker"] == tkr].sort_values("day").copy()
    f["absret5"] = np.log(f["close"].shift(-vf.H) / f["close"]).abs()
    live = f[f["day"] > pd.Timestamp(trained_through)][["day", "sig5", "absret5"]]
    h = pd.concat([hist, live]).sort_values("day")
    if h.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["day"], y=h["absret5"] * 100, mode="markers", name="realised |5d move| %",
                             marker=dict(size=4, color="#bb88ff", opacity=0.6)))
    fig.add_trace(go.Scatter(x=h["day"], y=h["sig5"] * 100, name="predicted ±1σ %", line=dict(color="#ffcc00", width=1.5)))
    fig.add_vline(x=pd.Timestamp(trained_through), line=dict(color="#888", dash="dash"))
    fig.update_layout(**DARK, height=320, title="Track record — out-of-sample only (dashed line = end of training data)")
    return fig


# ───────────────────────── UI ─────────────────────────
st.title("🌋 Volatility Expansion Scanner")
st.caption("Which stocks are likely to MOVE over the next 5 sessions — not which way. "
           "Direction showed no out-of-sample skill; volatility did.")

if not (MODEL_DIR / "vol5_lgbm.txt").exists():
    st.error("No model found. Run `python vol_model_train.py` first.")
    st.stop()
booster, meta, oos = load_model()
K = meta["range_multipliers"]

with st.sidebar:
    st.header("⚙️ Settings")
    src = st.radio("Universe", ["S&P 500 list file", "Custom tickers"])
    if src == "S&P 500 list file":
        upath = st.text_input("List file", str(DEFAULT_UNIVERSE))
        universe = read_universe(upath)
        if not universe:
            st.warning("List file not found — enter tickers instead.")
    else:
        universe = [t.strip().upper() for t in st.text_area("Tickers (comma/space separated)",
                    "AAPL MSFT NVDA AMZN META TSLA JPM XOM").replace(",", " ").split() if t.strip()]
    include_partial = st.toggle("Use today's partial session", False,
                                help="Off = score on the last COMPLETED session (what the model was trained on).")
    min_price = st.number_input("Min price ($)", 0.0, 10000.0, 5.0, 1.0)
    sort_by = st.selectbox("Rank by", ["Expansion ×", "±1σ 5d move %", "Vol next 5d (pred, ann.)"])
    top_n = st.slider("Show top N", 10, 500, 50, 10)
    if st.button("🔄 Refresh data"):
        fetch_bars.clear(); score_all.clear()
    st.markdown("---")
    st.caption(f"Model trained through **{meta['trained_through']}** on {meta['tickers']} tickers. "
               f"OOS rank-IC vs realised move: **{meta['overall']['ic_move_size']:.2f}** "
               f"(naive trailing vol: {meta['overall']['ic_move_size_naive']:.2f}).")

if not universe:
    st.stop()

with st.spinner(f"Downloading {len(universe)} tickers and scoring…"):
    frame, spy = score_all(tuple(universe), include_partial)
snap, asof = snapshot(frame, K)
snap = snap[snap["Close"] >= min_price]

tab_scan, tab_detail, tab_model = st.tabs(["📋 Scanner", "🔎 Ticker detail", "🧪 Model card"])

# ── Scanner
with tab_scan:
    spy_r = np.log(spy["Close"]).diff()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("As of (session close)", str(pd.Timestamp(asof).date()))
    c2.metric("Tickers scored", f"{len(snap)}")
    c3.metric("Median expansion ×", f"{snap['Expansion ×'].median():.2f}")
    c4.metric("Expanding (×>1.2)", f"{(snap['Expansion ×'] > 1.2).sum()}")
    c5.metric("SPY 20d vol (ann.)", f"{vf.rms(spy_r, 20).iloc[-1] * np.sqrt(252) * 100:.1f}%")

    view = snap.sort_values(sort_by, ascending=False).head(top_n).reset_index(drop=True)
    fmt = {"Close": "${:,.2f}", "Vol now (20d, ann.)": "{:.1%}", "Vol next 5d (pred, ann.)": "{:.1%}",
           "Expansion ×": "{:.2f}", "±1σ 5d move %": "{:.2f}%", "68% low": "${:,.2f}", "68% high": "${:,.2f}",
           "90% low": "${:,.2f}", "90% high": "${:,.2f}", "Vol pctile (120d)": "{:.0f}", "Expansion rank": "{:.0f}"}
    st.dataframe(view.style.format(fmt).background_gradient(subset=["Expansion ×"], cmap="YlOrRd", vmin=0.6, vmax=1.6),
                 width="stretch", height=560)
    st.download_button("⬇️ Download full table (CSV)", snap.to_csv(index=False), f"vol_scan_{pd.Timestamp(asof).date()}.csv")

    top = view.head(25).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["Expansion ×"], y=top["Ticker"], orientation="h",
                           marker_color=np.where(top["Expansion ×"] > 1, "#ff7744", "#44bb88")))
    fig.add_vline(x=1.0, line=dict(color="#888", dash="dash"))
    fig.update_layout(**DARK, height=620, title="Predicted vol next 5d ÷ trailing 20d vol (top 25)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Expansion × > 1: the model expects the next 5 sessions to be more volatile than the last 20. "
               "Ranges assume no directional view and are calibrated on out-of-sample history. "
               "Earnings dates are NOT an input — check the calendar for names near the top.")

# ── Ticker detail
with tab_detail:
    choices = snap.sort_values("Expansion ×", ascending=False)["Ticker"].tolist()
    tkr = st.selectbox("Ticker", choices)
    if tkr:
        row = frame[frame["ticker"] == tkr].sort_values("day").iloc[-1]
        s = snap.set_index("Ticker").loc[tkr]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Close", f"${s['Close']:,.2f}")
        m2.metric("Expansion ×", f"{s['Expansion ×']:.2f}", f"rank {s['Expansion rank']:.0f}/100")
        m3.metric("±1σ 5d move", f"{s['±1σ 5d move %']:.2f}%")
        m4.metric("90% range (5d)", f"\\${s['90% low']:,.2f} – \\${s['90% high']:,.2f}")
        bars = fetch_bars(tuple(universe))[tkr]
        if not include_partial:
            bars = drop_partial_session({tkr: bars})[tkr]
        st.plotly_chart(cone_chart(tkr, bars, row, K), width="stretch")
        tr = track_record_chart(tkr, oos, frame, meta["trained_through"])
        if tr is not None:
            st.plotly_chart(tr, width="stretch")
        drv = {f: float(row[f]) for f in ["rms5_over_20", "rms120_over_20", "atr_over_rms", "rms20_pctile_120",
                                          "bb_width_pctile", "squeeze_on", "vol_5_20", "days_since_big_move",
                                          "drawdown_100", "spy_rms5_over_20"]}
        with st.expander("Feature values driving this prediction"):
            st.json({k: round(v, 3) for k, v in drv.items()})

# ── Model card
with tab_model:
    ov = meta["overall"]
    a, b, c, d = st.columns(4)
    a.metric("OOS rank-IC: vol ratio", f"{ov['ic_vol_ratio']:.3f}", f"t = {ov['ic_vol_ratio_t']:.0f}")
    b.metric("OOS rank-IC: move size", f"{ov['ic_move_size']:.3f}", f"naive {ov['ic_move_size_naive']:.3f}")
    c.metric("68% range multiplier", f"{K['68']:.2f} σ")
    d.metric("90% range multiplier", f"{K['90']:.2f} σ")

    st.subheader("Walk-forward results (each block predicted by a model that never saw it)")
    fd = pd.DataFrame(meta["folds"]).rename(columns={
        "block": "Test block start", "ic_vol_ratio": "IC vol ratio", "ic_move_size": "IC move size",
        "ic_move_size_naive": "IC naive", "r2_log_ratio": "R² (log ratio)",
        "cover_50": "Inside 50% range", "cover_68": "Inside 68% range", "cover_90": "Inside 90% range"})
    st.dataframe(fd.style.format({c: "{:.3f}" for c in fd.columns if c not in ("Test block start", "n")}),
                 width="stretch")

    lv = live_validation(frame, meta["trained_through"], K)
    st.subheader("Live check — predictions made after training ended")
    if lv:
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Ticker-days scored", f"{lv['n']:,}", f"{lv['first'].date()} → {lv['last'].date()}")
        l2.metric("Inside 68% range", f"{lv['cover68']:.1%}", f"{(lv['cover68']-0.68)*100:+.1f} pts vs target")
        l3.metric("Inside 90% range", f"{lv['cover90']:.1%}", f"{(lv['cover90']-0.90)*100:+.1f} pts vs target")
        l4.metric("Rank-IC move size", f"{lv['ic']:.3f}", f"naive {lv['ic_naive']:.3f}")
    else:
        st.info("Not enough post-training sessions with a completed 5-day outcome yet.")

    lift = meta["overall"]["realised_move_vs_naive_by_decile"]
    g1, g2 = st.columns(2)
    fig = go.Figure(go.Bar(x=[f"D{int(k)+1}" for k in lift], y=list(lift.values()), marker_color="#ff7744"))
    fig.update_layout(**DARK, height=360, title="Median realised |5d move| ÷ naive σ, by predicted-expansion decile")
    g1.plotly_chart(fig, width="stretch")
    imp = pd.Series(meta["importance"]).head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#64b4ff"))
    fig.update_layout(**DARK, height=360, title="Top features (share of gain)")
    g2.plotly_chart(fig, width="stretch")

    st.markdown("""
**What this model is — and isn't**
- Predicts the *size* of the next 5-session move relative to each stock's own recent volatility. It makes **no directional call**.
- Validated walk-forward from 2023-07 with a 20-session purge between train and test; ranges are sized from earlier blocks only.
- Not inputs: earnings dates, news, options implied vol. Scheduled events are the largest source of misses — check the calendar.
- Trained on Massive-derived daily bars; the app scores on yfinance daily bars. Features are scale-free ratios, so this transfers, but small differences are possible.
- Universe is current S&P 500 members (survivorship); not tested on small caps.
""")
