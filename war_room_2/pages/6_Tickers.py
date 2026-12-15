import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import funnel, ui  # noqa: E402
from wr2.features import FEATURE_META  # noqa: E402
from wr2.features.transforms import cs_rank  # noqa: E402
from wr2.models import COMPOSITE_SIGNS  # noqa: E402

s = ui.setup_page("Tickers", "Everything about one name that passed the funnel.")
regime = ui.regime_picker(s)
stages, board = funnel.run(s.feat, regime, size_mult=float(s.regime["size_mult"].iloc[-1]))
passed = board["ticker"].tolist() if not board.empty else []
all_t = sorted(s.feat["ticker"].unique())
options = passed + [t for t in all_t if t not in passed]
ticker = st.sidebar.selectbox("Ticker", options, help="Names that passed the funnel are listed first")

g = s.feat[s.feat["ticker"] == ticker].tail(160)
row = board[board["ticker"] == ticker].iloc[0] if ticker in passed else None
last = g.iloc[-1]
sc = s.scaling.set_index("ticker").loc[ticker]

if row is not None:
    ui.kpi_row([
        ("Setup", str(row["setup"]), f"{row['side']} · score {row['score']} · {row['grade']}"),
        ("Entry", f"{row['entry']:.2f}", ""), ("Stop", f"{row['stop']:.2f}", f"{row['risk_pct_stop']:.1%}"),
        ("Target", f"{row['target']:.2f}", ""), ("Shares", f"{int(row['shares']):,}", ""),
    ])
else:
    st.warning(f"{ticker} did not pass the funnel in {C.PLAYBOOK[regime]['label']}. Showing it for study.")

ui.kpi_row([
    ("RS rating", f"{last['ibd_rs']:.0f}", "1 to 99"), ("Trend template", f"{last['trend_template']:.0f}/8", ""),
    ("Stage", f"{last['weinstein_stage']:.0f}", "Weinstein"), ("RVOL", f"{last['rvol_50']:.2f}x", "vs 50d"),
    ("Growth", str(sc["growth"]).replace("SUPER_EXPONENTIAL", "SUPER-EXP").title(), f"Hurst {sc['hurst']:.2f}"),
    ("YZ vol", f"{last['yz_vol_20']:.0%}", "20d annualised"),
])

# ── Chart ────────────────────────────────────────────────────────────────────
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
fig.add_trace(go.Candlestick(x=g["date"], open=g["open"], high=g["high"], low=g["low"], close=g["close"],
                             increasing_line_color=C.LONG, decreasing_line_color=C.SHORT, name=ticker), 1, 1)
full = s.feat[s.feat["ticker"] == ticker]["close"]
for n, color, kind in [(10, C.AMBER, "ema"), (21, C.COPPER, "ema"), (50, C.MUTED, "sma")]:
    line = full.ewm(span=n, adjust=False).mean() if kind == "ema" else full.rolling(n).mean()
    fig.add_trace(go.Scatter(x=g["date"], y=line.loc[g.index], name=f"{n} {kind.upper()}",
                             line=dict(color=color, width=1.2)), 1, 1)
if row is not None:
    for y, color, name in [(row["entry"], C.TEXT, "entry"), (row["stop"], C.SHORT, "stop"), (row["target"], C.LONG, "target")]:
        fig.add_hline(y=y, line_dash="dot", line_color=color, annotation_text=name, row=1, col=1)
fig.add_trace(go.Bar(x=g["date"], y=g["volume"], marker_color=C.GREY, name="volume"), 2, 1)
fig.update_layout(xaxis_rangeslider_visible=False)
fig.update_yaxes(type="log", row=1, col=1)
st.plotly_chart(ui.style_fig(fig, 520), width="stretch")

# ── Contributions and heat strip ─────────────────────────────────────────────
c1, c2 = st.columns(2)
today = s.feat[s.feat["date"] == s.feat["date"].max()]
contrib = {c: float(cs_rank(today, today[c] * sgn).loc[today["ticker"] == ticker].iloc[0] - 0.5)
           for c, sgn in COMPOSITE_SIGNS.items() if c in today}
order = sorted(contrib.items(), key=lambda t: t[1])
fig_c = go.Figure(go.Bar(x=[v for _, v in order], y=[k for k, _ in order], orientation="h",
                         marker_color=[C.LONG if v > 0 else C.SHORT for _, v in order]))
heat_cols = list(COMPOSITE_SIGNS)
last20 = s.feat[s.feat["date"].isin(s.feat["date"].unique()[-20:])]
ranks = pd.concat([cs_rank(last20, last20[c] * COMPOSITE_SIGNS[c]) for c in heat_cols], axis=1).set_axis(heat_cols, axis=1)
mine = ranks[last20["ticker"] == ticker]
fig_h = go.Figure(go.Heatmap(z=mine.T.to_numpy(), x=last20.loc[mine.index, "date"], y=heat_cols, zmin=0, zmax=1,
                             colorscale=[[0, C.SHORT], [0.5, C.PANEL], [1, C.LONG]]))
with c1:
    st.subheader("Composite contributions")
    st.plotly_chart(ui.style_fig(fig_c, 380), width="stretch")
with c2:
    st.subheader("20-session signal heat")
    st.plotly_chart(ui.style_fig(fig_h, 380), width="stretch")

# ── Feature snapshot ─────────────────────────────────────────────────────────
st.subheader("Feature snapshot")
snap = pd.DataFrame([{"feature": k, "family": v["family"], "tag": v["tag"], "value": float(last[k]),
                      "universe pct": float(cs_rank(today, k).loc[today["ticker"] == ticker].iloc[0])}
                     for k, v in FEATURE_META.items() if k in last.index and pd.notna(last[k])])
st.dataframe(snap, hide_index=True, width="stretch",
             column_config={"value": st.column_config.NumberColumn(format="%.3f"),
                            "universe pct": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

st.subheader("Scaling diagnostics")
st.dataframe(pd.DataFrame([sc]).round(3), width="stretch")
