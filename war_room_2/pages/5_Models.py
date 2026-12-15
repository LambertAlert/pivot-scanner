import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import ui  # noqa: E402
from wr2.models import COMPOSITE_SIGNS, rank_composite, ridge_fit, walk_forward_ridge  # noqa: E402
from wr2.features.transforms import cs_rank  # noqa: E402
from wr2.validation import ic_summary, information_coefficient  # noqa: E402

s = ui.setup_page("Models", "Study guide Part VI: a model ladder where each rung must beat the one below out of sample.")

LADDER = pd.DataFrame([
    {"rung": 0, "model": "Rank composite", "status": "LIVE", "target": "5d fwd log return",
     "why": "No fitting, no overfitting; the bar everything else must clear"},
    {"rung": 1, "model": "Ridge ranker", "status": "LIVE", "target": "5d fwd log return",
     "why": "Linear, shrunk, purged walk-forward"},
    {"rung": 2, "model": "Gradient boosting ranker", "status": "NEXT", "target": "5d fwd log return",
     "why": "Interactions (e.g. RVOL only matters near a pivot)"},
    {"rung": 3, "model": "Breakout classifier", "status": "EXPERIMENT", "target": "triple barrier +20% / -7%",
     "why": "Meta-label: should I take this breakout?"},
    {"rung": 4, "model": "Bayesian expectancy", "status": "EXPERIMENT", "target": "R multiple per setup x regime",
     "why": "Partial pooling for thin setup x regime cells"},
])
st.subheader("Model ladder")
st.dataframe(LADDER, hide_index=True, width="stretch")

feat = s.feat
cols = [c for c in COMPOSITE_SIGNS if c in feat]


@st.cache_data(show_spinner="Running purged walk-forward…")
def _wf(n_folds: int):
    pred, folds = walk_forward_ridge(feat, cols, "fwd_5", n_folds=n_folds)
    comp = rank_composite(feat)
    oos = pred.notna()
    ic_r = information_coefficient(feat.loc[oos, "date"], pred[oos], feat.loc[oos, "fwd_5"])
    ic_c = information_coefficient(feat.loc[oos, "date"], comp[oos], feat.loc[oos, "fwd_5"])
    return folds, ic_r, ic_c


n_folds = st.sidebar.slider("Walk-forward folds", 3, 6, 4)
folds, ic_r, ic_c = _wf(n_folds)
sr, sc = ic_summary(ic_r, 5), ic_summary(ic_c, 5)
ui.kpi_row([
    ("Ridge OOS IC", f"{sr['mean_ic']:.3f}", f"NW t {sr['nw_t']:.2f}"),
    ("Composite OOS IC", f"{sc['mean_ic']:.3f}", f"NW t {sc['nw_t']:.2f}"),
    ("Ridge beats composite", "YES" if sr["mean_ic"] > sc["mean_ic"] else "NO", "same test dates"),
    ("Folds", str(len(folds)), "purge 5d, embargo 5d"),
])

st.subheader("Cumulative IC, out of sample")
fig = go.Figure()
fig.add_trace(go.Scatter(x=ic_r.index, y=ic_r.cumsum(), name="Ridge", line=dict(color=C.AMBER)))
fig.add_trace(go.Scatter(x=ic_c.index, y=ic_c.cumsum(), name="Composite", line=dict(color=C.LONG)))
st.plotly_chart(ui.style_fig(fig, 300), width="stretch")

st.subheader("Per-fold results")
st.dataframe(folds, hide_index=True, width="stretch")

st.subheader("Ridge coefficients (full sample, for reading only)")
X = pd.concat([cs_rank(feat, feat[c]) - 0.5 for c in cols], axis=1).set_axis(cols, axis=1)
m = X.notna().all(axis=1) & feat["fwd_5"].notna()
beta = ridge_fit(X[m].to_numpy(), feat.loc[m, "fwd_5"].to_numpy())[1:]
order = sorted(zip(cols, beta), key=lambda t: t[1])
fig = go.Figure(go.Bar(x=[b for _, b in order], y=[c for c, _ in order], orientation="h",
                       marker_color=[C.LONG if b > 0 else C.SHORT for _, b in order]))
st.plotly_chart(ui.style_fig(fig, 360), width="stretch")
st.caption("Never trade off in-sample coefficients; they are here to check signs make sense.")

st.subheader("Experiment tracker")
EXP = pd.DataFrame([
    {"id": "E1", "question": "Does the rank composite have positive 5d IC after costs?", "status": "template"},
    {"id": "E2", "question": "Does ridge beat the composite on the same purged folds?", "status": "template"},
    {"id": "E3", "question": "Which families carry IC by regime?", "status": "template"},
    {"id": "E4", "question": "Does a meta-label raise breakout win rate without cutting expectancy?", "status": "template"},
    {"id": "E5", "question": "Does Hurst/growth type separate winners from failed breakouts?", "status": "template"},
    {"id": "E6", "question": "Does vol targeting by blended size improve Sharpe and drawdown?", "status": "template"},
    {"id": "E7", "question": "Are the 101 alphas that are not scale-invariant hurt by adjustment anchors?", "status": "template"},
    {"id": "E8", "question": "Does the deflated Sharpe survive the number of trials run?", "status": "template"},
])
st.dataframe(EXP, hide_index=True, width="stretch")
st.caption("Each experiment has a template in docs/experiments/.")
