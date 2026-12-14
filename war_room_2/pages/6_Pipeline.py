import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import ui  # noqa: E402
from wr2.features import FEATURE_META  # noqa: E402
from wr2.labels import triple_barrier  # noqa: E402
from wr2.validation import (benjamini_hochberg, ic_summary, information_coefficient,  # noqa: E402
                            purged_walk_forward)

s = ui.setup_page("Pipeline", "Study guide Part VI: data -> features -> labels -> validation -> gate.")

st.subheader("Stages")
st.dataframe(pd.DataFrame([
    {"stage": 1, "name": "Ingest", "module": "wr2.data.massive (grouped daily bars, cached) / wr2.data.demo",
     "output": "whole-market OHLCV + VWAP"},
    {"stage": 1.5, "name": "Universe", "module": "wr2.universe (universe.toml)", "output": "screened tickers, funnel, sectors"},
    {"stage": 2, "name": "Quality", "module": "wr2.data.quality", "output": "flagged rows"},
    {"stage": 3, "name": "Features", "module": "wr2.features", "output": f"{len(FEATURE_META)} columns, families A-H"},
    {"stage": 4, "name": "Labels", "module": "wr2.labels", "output": "forward returns, triple barrier, weights"},
    {"stage": 5, "name": "Regimes", "module": "wr2.regimes", "output": "odds, label, blended size"},
    {"stage": 6, "name": "Validate", "module": "wr2.validation", "output": "IC, NW t, BH q, deflated Sharpe"},
    {"stage": 7, "name": "Funnel and plan", "module": "wr2.funnel", "output": "board with entry/stop/target/size"},
]), hide_index=True, width="stretch")

st.subheader("Data quality")
st.dataframe(s.quality, hide_index=True, width="stretch")

st.subheader("Features by family")
fam = pd.Series({k: v["family"] for k, v in FEATURE_META.items()}).value_counts().reindex(list(C.FAMILIES)).fillna(0)
fig = go.Figure(go.Bar(x=[f"{k} · {C.FAMILIES[k]['name']}" for k in fam.index], y=fam.values, marker_color=C.COPPER))
st.plotly_chart(ui.style_fig(fig, 260), width="stretch")

st.subheader("Triple-barrier labels (+20% before -7%, 60 sessions)")


@st.cache_data(show_spinner="Labelling…")
def _labels() -> pd.Series:
    sub = s.panel[s.panel["ticker"].isin(sorted(s.panel["ticker"].unique())[:30])].reset_index(drop=True)
    return triple_barrier(sub)["label"].value_counts().rename({1.0: "+1 target", -1.0: "-1 stop", 0.0: "0 time"})


lab = _labels()
fig = go.Figure(go.Bar(x=lab.index.astype(str), y=lab.values,
                       marker_color=[C.LONG if "+" in str(i) else C.SHORT if "-" in str(i) else C.GREY for i in lab.index]))
st.plotly_chart(ui.style_fig(fig, 240), width="stretch")
st.caption("Computed on 30 demo names. The class balance matters: a model that always says 'stop' can look accurate.")

st.subheader("Purged walk-forward folds")
dates = pd.Series(s.feat["date"].unique())
fig = go.Figure()
for k, (tr, te) in enumerate(purged_walk_forward(dates, 5, 5, 5)):
    d_tr, d_te = dates[tr], dates[te]
    fig.add_trace(go.Scatter(x=[d_tr.min(), d_tr.max()], y=[f"fold {k + 1}"] * 2, mode="lines",
                             line=dict(color=C.AMBER, width=10), showlegend=k == 0, name="train"))
    fig.add_trace(go.Scatter(x=[d_te.min(), d_te.max()], y=[f"fold {k + 1}"] * 2, mode="lines",
                             line=dict(color=C.LONG, width=10), showlegend=k == 0, name="test"))
fig.update_yaxes(autorange="reversed")
st.plotly_chart(ui.style_fig(fig, 260), width="stretch")
st.caption("Gaps between amber and teal are the purge (labels that overlap the test block) and the embargo.")

st.subheader("Validation gate")


@st.cache_data(show_spinner="Testing every feature…")
def _gate() -> pd.DataFrame:
    f = s.feat[s.feat["date"] >= s.feat["date"].unique()[-200]]
    rows = []
    for name in FEATURE_META:
        ic = information_coefficient(f["date"], f[name], f["fwd_5"])
        sm = ic_summary(ic, 5)
        rows.append({"feature": name, "family": FEATURE_META[name]["family"], "mean_ic": sm["mean_ic"],
                     "nw_t": sm["nw_t"]})
    out = pd.DataFrame(rows)
    from scipy.stats import norm
    out["p"] = 2 * (1 - norm.cdf(np.abs(out["nw_t"].fillna(0))))
    out["q_bh"] = benjamini_hochberg(out["p"].to_numpy())
    out["passes"] = out["q_bh"] < 0.10
    return out.sort_values("q_bh")


gate = _gate()
ui.kpi_row([("Features tested", str(len(gate)), "last 200 sessions"),
            ("Pass at q < 0.10", str(int(gate["passes"].sum())), "Benjamini-Hochberg"),
            ("Expected on random data", "0", "the demo is a noise test")])
st.dataframe(gate, hide_index=True, width="stretch",
             column_config={"mean_ic": st.column_config.NumberColumn(format="%.4f"),
                            "nw_t": st.column_config.NumberColumn(format="%.2f"),
                            "p": st.column_config.NumberColumn(format="%.3f"),
                            "q_bh": st.column_config.NumberColumn(format="%.3f")})

st.subheader("Checklist before a signal goes live")
st.markdown("""
1. Point-in-time universe (delisted names kept)
2. Adjustment anchor frozen and recorded
3. Feature uses only data at or before the close (tests/test_no_lookahead.py)
4. IC positive at the intended horizon with Newey-West |t| > 2
5. Survives Benjamini-Hochberg across everything tried
6. Holds in at least two of the three most recent folds
7. Holds in the regimes where the playbook will use it
8. Net of costs (half-spread plus square-root impact)
9. Deflated Sharpe above 0.95 given the number of trials
""")
