import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import regimes, ui  # noqa: E402
from wr2.config import PLAYBOOK, REGIMES  # noqa: E402

s = ui.setup_page("Regimes", "Study guide Part III: measure the regime, then let it choose the trade type.")
regime = ui.regime_picker(s)
R = s.regime

st.subheader("Regime history")
fig = go.Figure()
fig.add_trace(go.Scatter(x=R["date"], y=R["close"], mode="lines", line=dict(color=C.TEXT, width=1.3), name="Index"))
for r in REGIMES:
    m = R["regime"] == r
    fig.add_trace(go.Scatter(x=R.loc[m, "date"], y=R.loc[m, "close"], mode="markers", name=PLAYBOOK[r]["label"],
                             marker=dict(color=C.REGIME_COLORS[r], size=4)))
fig.update_yaxes(type="log")
st.plotly_chart(ui.style_fig(fig, 340), width="stretch")

st.subheader("Odds over time")
fig = go.Figure()
for r in REGIMES:
    fig.add_trace(go.Scatter(x=R["date"], y=R[f"p_{r}"], stackgroup="one", name=PLAYBOOK[r]["label"],
                             line=dict(width=0), fillcolor=C.REGIME_COLORS[r]))
fig.add_trace(go.Scatter(x=R["date"], y=R["size_mult"], name="Blended size", line=dict(color=C.TEXT, width=1.5,
                                                                                         dash="dot")))
fig.update_yaxes(range=[0, 1])
st.plotly_chart(ui.style_fig(fig, 300), width="stretch")

st.subheader("Detectors (latest)")
last = R.iloc[-1]
ui.kpi_row([
    ("Trend vs 50d", f"{last['trend_50']:+.2%}", "log distance"),
    ("Trend vs 200d", f"{last['trend_200']:+.2%}", "log distance"),
    ("20d momentum", f"{last['mom_20']:+.2%}", "log return"),
    ("Drawdown", f"{last['drawdown']:.1%}", "from peak"),
    ("RV percentile", f"{last['rv_pct']:.0%}", "1-year rank"),
    ("Acceleration", f"{last['accel']:+.2%}", "10d minus half of 20d"),
])

st.subheader(f"Playbook · {PLAYBOOK[regime]['label']}")
spec = PLAYBOOK[regime]
c1, c2 = st.columns(2)
left_html = ui.card([("Size", f"{spec['size']:.2f}x"), ("Grade cap", spec["grade_cap"]), ("Side", spec["side"]),
                     ("Allowed setups", ", ".join(spec["allowed"])), ("Posture", spec["posture"]),
                     ("Entry mode", spec["entry_mode"])])
right_html = ui.card([("Entry", spec["entry"]), ("Stop", spec["stop"]), ("Exit", spec["exit"]),
                      ("Time stop", spec["time_stop"]), ("Avoid", spec["avoid"])])
c1.markdown(left_html, unsafe_allow_html=True)
c2.markdown(right_html, unsafe_allow_html=True)

st.subheader("What works where")
st.dataframe(pd.DataFrame([{"regime": PLAYBOOK[r]["label"], "size": PLAYBOOK[r]["size"],
                            "grade cap": PLAYBOOK[r]["grade_cap"], "side": PLAYBOOK[r]["side"],
                            "allowed": ", ".join(PLAYBOOK[r]["allowed"]), "posture": PLAYBOOK[r]["posture"],
                            "entry mode": PLAYBOOK[r]["entry_mode"]} for r in REGIMES]),
             hide_index=True, width="stretch")

st.subheader("Transitions")
tm = regimes.transition_matrix(R["regime"])
fig = go.Figure(go.Heatmap(z=tm.to_numpy(), x=[PLAYBOOK[r]["label"] for r in tm.columns],
                           y=[PLAYBOOK[r]["label"] for r in tm.index], colorscale=[[0, C.PANEL], [1, C.AMBER]],
                           text=tm.round(2).to_numpy(), texttemplate="%{text}"))
fig.update_yaxes(autorange="reversed", title="from")
fig.update_xaxes(title="to")
st.plotly_chart(ui.style_fig(fig, 340), width="stretch")
st.caption("Hysteresis (a challenger must lead by 10 points) and a 5-session minimum dwell keep the label from "
           "flip-flopping; size still moves smoothly through the blended odds.")
