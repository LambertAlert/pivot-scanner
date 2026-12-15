"""War Room 2.0 home: regime -> funnel -> setup board -> top trade plan.

Run:  streamlit run war_room_2/Home.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import funnel, ui  # noqa: E402
from wr2.config import PLAYBOOK, REGIMES  # noqa: E402

s = ui.setup_page("Home", "Regime sets the rules, the funnel finds the names, the plan sizes the trade.")
regime = ui.regime_picker(s)
spec = PLAYBOOK[regime]
last = s.regime.iloc[-1]

# ── Regime strip ─────────────────────────────────────────────────────────────
odds = {r: float(last[f"p_{r}"]) for r in REGIMES}
model_label = PLAYBOOK[last["regime"]]["label"]
ui.kpi_row([
    ("Regime (what-if)", spec["label"], f"model: {model_label}"),
    ("Blended size", f"{last['size_mult']:.2f}x", "sum of odds x playbook size"),
    ("Drawdown", f"{last['drawdown']:.1%}", "index from peak"),
    ("Realized vol 20d", f"{last['rv_20']:.1%}", f"{last['rv_pct']:.0%} percentile"),
    ("Posture", spec["posture"], spec["entry_mode"]),
])

from wr2 import market as MK  # noqa: E402

_woe = MK.weight_of_evidence(MK.wide(s.etfs), s.breadth).iloc[-1]
_vc = {"RISK-ON": C.LONG, "MIXED": C.AMBER, "RISK-OFF": C.SHORT}[_woe["view"]]
_mv = (f"<div class='wr-card' style='border-color:{_vc}66;display:flex;flex-wrap:wrap;gap:18px;align-items:baseline'>"
       f"<span class='k'>Market view</span><span style='font-family:Orbitron,sans-serif;font-size:20px;color:{_vc}'>"
       f"{_woe['view']}</span><span class='v' style='margin:0'>weight of the evidence {_woe['score']:+.2f} · "
       f"{s.breadth['pct_above_50'].iloc[-1]:.0f}% of stocks above their 50-day · McClellan "
       f"{s.breadth['mcclellan'].iloc[-1]:+.0f}</span></div>")
st.markdown(_mv, unsafe_allow_html=True)
st.page_link("pages/1_Market.py", label="Open the market view →")

pills = "".join(ui.pill(a, C.REGIME_COLORS[regime]) for a in spec["allowed"])
st.markdown(f"<div style='margin:10px 0 4px'><span class='wr-demo'>ALLOWED SETUPS</span> {pills}</div>",
            unsafe_allow_html=True)

left, right = st.columns([3, 2])
plan_html = ui.card([("Entry", spec["entry"]), ("Stop", spec["stop"]), ("Exit", spec["exit"]),
                     ("Time stop", spec["time_stop"]), ("Avoid", spec["avoid"])])
with left:
    st.subheader("Regime odds")
    fig = go.Figure(go.Bar(x=[PLAYBOOK[r]["label"] for r in REGIMES], y=list(odds.values()),
                           marker_color=[C.REGIME_COLORS[r] for r in REGIMES]))
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(ui.style_fig(fig, 260), width="stretch")
with right:
    st.subheader("Playbook")
    st.markdown(plan_html, unsafe_allow_html=True)

# ── Funnel ───────────────────────────────────────────────────────────────────
stages, board = funnel.run(s.feat, regime, size_mult=float(last["size_mult"]))
st.subheader("Funnel")
fig = go.Figure(go.Funnel(y=[n for n, _ in stages], x=[max(c, 0.5) for _, c in stages],
                          text=[str(c) for _, c in stages], textinfo="text",
                          marker=dict(color=[C.AMBER, C.AMBER, C.COPPER, C.COPPER, C.LONG, C.LONG][:len(stages)])))
st.plotly_chart(ui.style_fig(fig, 300), width="stretch")

# ── Setup board ──────────────────────────────────────────────────────────────
st.subheader("Setup board")
if board.empty:
    st.info(f"No names pass in {spec['label']}. In this regime the playbook says: {spec['avoid']}.")
else:
    st.session_state["board"] = board
    st.dataframe(
        board, hide_index=True, width="stretch",
        column_config={
            "close": st.column_config.NumberColumn(format="%.2f"),
            "entry": st.column_config.NumberColumn(format="%.2f"),
            "stop": st.column_config.NumberColumn(format="%.2f"),
            "target": st.column_config.NumberColumn(format="%.2f"),
            "risk_pct_stop": st.column_config.NumberColumn("risk to stop", format="%.1f%%"),
            "ibd_rs": st.column_config.ProgressColumn("RS", min_value=1, max_value=99, format="%d"),
            "rvol_50": st.column_config.NumberColumn("RVOL", format="%.2f"),
            "vcp_ratio": st.column_config.NumberColumn("VCP", format="%.2f"),
            "alpha_101": st.column_config.NumberColumn("#101", format="%.2f"),
        },
    )
    top = board.iloc[0]
    st.subheader(f"Top name · {top['ticker']}")
    r_risk = abs(top["entry"] - top["stop"])
    ui.kpi_row([
        ("Setup", str(top["setup"]), f"{top['side']} · grade {top['grade']}"),
        ("Entry", f"{top['entry']:.2f}", ""),
        ("Stop", f"{top['stop']:.2f}", f"{top['risk_pct_stop']:.1%} away"),
        ("Target", f"{top['target']:.2f}", f"{abs(top['target'] - top['entry']) / r_risk:.1f}R"),
        ("Shares", f"{int(top['shares']):,}", "0.5% risk x blended size"),
    ])
    st.page_link("pages/6_Tickers.py", label="Open in Tickers →")

# ── Model health ─────────────────────────────────────────────────────────────
st.subheader("Model health")
from wr2.models import rank_composite  # noqa: E402
from wr2.validation import ic_summary, information_coefficient  # noqa: E402

recent = s.feat[s.feat["date"] >= s.feat["date"].unique()[-130]]
comp = rank_composite(recent)
ic = information_coefficient(recent["date"], comp, recent["fwd_5"])
summ = ic_summary(ic, 5)
ui.kpi_row([
    ("Composite IC (5d)", f"{summ['mean_ic']:.3f}", "last ~125 sessions"),
    ("IC IR", f"{summ['ic_ir']:.2f}", "mean / std"),
    ("Newey-West t", f"{summ['nw_t']:.2f}", "|t| > 2 to trust"),
    ("Hit rate", f"{summ['hit_rate']:.0%}", f"{summ['days']} days"),
])
st.caption("Demo data is random, so expect an IC near zero. That is the honest baseline the real data must beat.")
