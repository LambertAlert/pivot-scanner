import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import pricing, ui  # noqa: E402

s = ui.setup_page("Options", "Study guide Part IV: binomial trees, Black-Scholes and how volatility scales with time.")

st.subheader("Binomial explorer")
c = st.columns(6)
S = c[0].number_input("Spot", value=100.0, step=1.0)
K = c[1].number_input("Strike", value=100.0, step=1.0)
T = c[2].number_input("Years", value=0.5, step=0.05, min_value=0.01)
r = c[3].number_input("Rate", value=0.04, step=0.005, format="%.3f")
sig = c[4].number_input("Vol", value=0.30, step=0.01, min_value=0.01)
n = c[5].slider("Steps", 2, 500, 25)

bs = pricing.black_scholes(S, K, T, r, sig)
crr_v = pricing.crr(S, K, T, r, sig, n)
lr_v = pricing.leisen_reimer(S, K, T, r, sig, n if n % 2 else n + 1)
am_put = pricing.leisen_reimer(S, K, T, r, sig, 201, call=False, american=True)
eu_put = pricing.black_scholes(S, K, T, r, sig, call=False)
ui.kpi_row([
    ("Black-Scholes call", f"{bs:.4f}", "closed form"),
    (f"CRR {n}", f"{crr_v:.4f}", f"error {crr_v - bs:+.4f}"),
    (f"Leisen-Reimer {n if n % 2 else n + 1}", f"{lr_v:.4f}", f"error {lr_v - bs:+.4f}"),
    ("American put (LR 201)", f"{am_put:.4f}", f"early-exercise premium {am_put - eu_put:.4f}"),
])

tab = pricing.convergence_table(S, K, T, r, sig, steps=tuple(range(5, 205, 3)))
fig = go.Figure()
fig.add_trace(go.Scatter(x=tab["steps"], y=tab["crr_err"], name="CRR error", line=dict(color=C.AMBER)))
fig.add_trace(go.Scatter(x=tab["steps"], y=tab["lr_err"], name="Leisen-Reimer error", line=dict(color=C.LONG)))
fig.add_hline(y=0, line_color=C.MUTED)
lim = float(tab["crr_err"].abs().iloc[3:].max() * 1.2)
fig.update_yaxes(range=[-lim, lim], title="price error vs Black-Scholes")
fig.update_xaxes(title="steps")
st.plotly_chart(ui.style_fig(fig, 300), width="stretch")
st.caption("CRR zig-zags as the strike falls between nodes (odd/even steps); Leisen-Reimer centres the tree on "
           "the strike and converges at O(1/n²).")

st.subheader("Volatility for a ticker")
ticker = st.selectbox("Ticker", sorted(s.feat["ticker"].unique()))
g = s.feat[s.feat["ticker"] == ticker]
lc = np.log(g["close"]).reset_index(drop=True)
cone = pricing.vol_cone(lc)
fig = go.Figure()
fig.add_trace(go.Scatter(x=cone["window"], y=cone["p90"], name="90th pct", line=dict(color=C.SHORT, dash="dot")))
fig.add_trace(go.Scatter(x=cone["window"], y=cone["p50"], name="median", line=dict(color=C.MUTED)))
fig.add_trace(go.Scatter(x=cone["window"], y=cone["p10"], name="10th pct", line=dict(color=C.LONG, dash="dot")))
fig.add_trace(go.Scatter(x=cone["window"], y=cone["current"], name="current", mode="lines+markers",
                         line=dict(color=C.AMBER, width=2.5)))
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(title="window (sessions)")

rv = lc.diff().abs() * np.sqrt(252)
har = pricing.har_forecast(rv.rolling(5).mean())
hurst = float(s.scaling.set_index("ticker").loc[ticker, "hurst"])
price = float(g["close"].iloc[-1])
sig_now = float(g["yz_vol_20"].iloc[-1])
days = np.array([1, 5, 10, 21, 42, 63])
moves = pd.DataFrame({"days": days, "sqrt(T) move": [pricing.sqrt_t_move(price, sig_now, d) for d in days],
                      f"T^{hurst:.2f} move": [pricing.sqrt_t_move(price, sig_now, d, hurst) for d in days]})
har_txt, yz_txt = f"{har:.1%}", f"{sig_now:.1%}"
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(ui.style_fig(fig, 320), width="stretch")
with c2:
    st.metric("HAR next-day vol (5d smoothed)", har_txt)
    st.metric("Yang-Zhang 20d vol", yz_txt)
    st.dataframe(moves.round(2), hide_index=True, width="stretch")
st.caption("If Hurst > 0.5 the √T rule understates multi-week moves (trend); below 0.5 it overstates them.")
