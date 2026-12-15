import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import ui  # noqa: E402
from wr2.features import FEATURE_META  # noqa: E402
from wr2.features.cross_asset import pair_board  # noqa: E402
from wr2.market import wide  # noqa: E402
from wr2.features.transforms import ema_lag, lwma_lag, sma_lag  # noqa: E402
from wr2.validation import ic_decay  # noqa: E402

s = ui.setup_page("Signals", "Study guide Part II: families A-H and X, their tags, lead windows and decay.")

st.subheader("Lead/lag horizon map")
fam = list(C.FAMILIES.items())
fig = go.Figure()
for i, (k, v) in enumerate(fam):
    lo, hi = v["lead"]
    color = C.AMBER if hi <= 21 and hi > 1 else C.COPPER if hi > 21 else C.GREY
    fig.add_trace(go.Scatter(x=[lo, hi], y=[f"{k} · {v['name']}"] * 2, mode="lines",
                             line=dict(color=color, width=12), showlegend=False,
                             hovertext=v["horizon"], hoverinfo="text"))
fig.update_xaxes(type="log", tickvals=[0.003, 0.05, 1, 5, 21, 63, 252],
                 ticktext=["1 min", "20 min", "1 d", "1 wk", "1 mo", "3 mo", "1 yr"], title="lead window (sessions)")
fig.update_yaxes(autorange="reversed")
st.plotly_chart(ui.style_fig(fig, 360), width="stretch")

st.subheader("Feature catalogue")
meta = pd.DataFrame([{"feature": k, **v} for k, v in FEATURE_META.items()])
fam_pick = st.multiselect("Families", list(C.FAMILIES), default=list(C.FAMILIES)[:8],
                          format_func=lambda k: f"{k} · {C.FAMILIES[k]['name']}")
st.dataframe(meta[meta["family"].isin(fam_pick)], hide_index=True, width="stretch")

st.subheader("IC decay")
feat_pick = st.selectbox("Signal", meta["feature"].tolist(), index=meta["feature"].tolist().index("rev_5d"))
recent = s.feat[s.feat["date"] >= s.feat["date"].unique()[-260]]


@st.cache_data(show_spinner=False)
def _decay(name: str) -> pd.DataFrame:
    return ic_decay(recent, recent[name])


dec = _decay(feat_pick)
fig = go.Figure(go.Bar(x=[f"{h}d" for h in dec["horizon"]], y=dec["mean_ic"],
                       marker_color=[C.LONG if v > 0 else C.SHORT for v in dec["mean_ic"]],
                       text=[f"t={t:.1f}" for t in dec["nw_t"]], textposition="outside"))
st.plotly_chart(ui.style_fig(fig, 280), width="stretch")
st.caption("Mean daily Spearman IC against forward log returns, Newey-West t above each bar. Where the bars "
           "fade is the signal's useful window.")

st.subheader("Indicator lag")
ns = [5, 10, 20, 50, 100, 200]
st.dataframe(pd.DataFrame({"length": ns, "SMA lag": [sma_lag(n) for n in ns], "EMA lag": [ema_lag(n) for n in ns],
                           "linear-decay lag": [lwma_lag(n) for n in ns]}), hide_index=True)

st.subheader("Growth types and Hurst")
c1, c2 = st.columns(2)
counts = s.scaling["growth"].value_counts()
fig1 = ui.style_fig(go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=C.COPPER)), 280)
fig2 = ui.style_fig(go.Figure(go.Histogram(x=s.scaling["hurst"], nbinsx=25, marker_color=C.AMBER)), 280)
fig2.add_vline(x=0.5, line_dash="dot", line_color=C.TEXT)
with c1:
    st.plotly_chart(fig1, width="stretch")
with c2:
    st.plotly_chart(fig2, width="stretch")

st.subheader("Cross-asset leadership (X)")
st.dataframe(pair_board(wide(s.etfs)), hide_index=True, width="stretch",
             column_config={"ratio_mom_20d": st.column_config.NumberColumn(format="%.3f"),
                            "ratio_mom_60d": st.column_config.NumberColumn(format="%.3f")})
