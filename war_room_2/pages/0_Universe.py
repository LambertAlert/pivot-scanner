import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import ui  # noqa: E402
from wr2.universe import UniverseParams, dump_params, load_params  # noqa: E402

s = ui.setup_page("Universe", "Screened from the whole US market on Massive's daily bars, from the parameters below. "
                              "No CSV to maintain.")
p = ui.current_params()
u = s.universe

# ── Parameters ───────────────────────────────────────────────────────────────
with st.form("universe_form"):
    st.subheader("Parameters")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Liquidity**")
        min_price = st.number_input("Min price ($)", 0.0, 10_000.0, float(p.min_price), 1.0)
        max_price = st.number_input("Max price ($, 0 = none)", 0.0, 100_000.0, float(p.max_price), 10.0)
        min_vol = st.number_input("Min avg volume (K shares)", 0.0, 100_000.0, float(p.min_avg_volume) / 1e3, 50.0)
        min_dv = st.number_input("Min avg $ volume ($M)", 0.0, 100_000.0, float(p.min_avg_dollar_volume) / 1e6, 5.0)
        avg_window = st.number_input("Averaging window (sessions)", 5, 120, int(p.avg_window), 5)
    with c2:
        st.markdown("**Size and history**")
        min_cap = st.number_input("Min market cap ($M, 0 = off)", 0.0, 5_000_000.0, float(p.min_market_cap) / 1e6, 100.0)
        min_hist = st.number_input("Min history (sessions)", 20, 1_000, int(p.min_history), 21)
        hist = st.number_input("Sessions to pull", 120, 1_260, int(p.history_sessions), 20,
                               help="One Massive call per session the first time, then one a day (cached).")
        types = st.multiselect("Types", ["CS", "ADRC", "ADRP", "PFD", "UNIT", "ETF"], p.types)
        exchanges = st.multiselect("Exchanges", ["XNYS", "XNAS", "XASE", "ARCX", "BATS"], p.exchanges,
                                   help="Leave empty for any exchange.")
    with c3:
        st.markdown("**Trend (optional)**")
        min_rs = st.slider("Min RS rating (0 = off)", 0, 99, int(p.min_rs_rating))
        above50 = st.checkbox("Above the 50-day", p.above_sma50)
        above200 = st.checkbox("Above the 200-day", p.above_sma200)
        off_hi = st.slider("Within % of 52-week high (0 = off)", 0, 80, int(round(p.max_off_52w_high * 100)), 5)
        min_adr = st.number_input("Min ADR % (0 = off)", 0.0, 30.0, float(p.min_adr_pct), 0.5)
    with c4:
        st.markdown("**List**")
        max_names = st.number_input("Keep top N by $ volume (0 = all)", 0, 10_000, int(p.max_names), 50)
        include = st.text_area("Always include", ", ".join(p.always_include), height=80)
        exclude = st.text_area("Exclude", ", ".join(p.exclude), height=80)
    a, b, _ = st.columns([1, 1, 4])
    apply = a.form_submit_button("Apply and rescreen", type="primary")
    reset = b.form_submit_button("Reset to universe.toml")

if apply:
    new = UniverseParams(
        types=types or ["CS"], exchanges=exchanges, min_price=min_price, max_price=max_price, avg_window=int(avg_window),
        min_avg_volume=min_vol * 1e3, min_avg_dollar_volume=min_dv * 1e6, min_history=int(min_hist),
        min_market_cap=min_cap * 1e6, min_rs_rating=int(min_rs), above_sma50=above50, above_sma200=above200,
        max_off_52w_high=off_hi / 100, min_adr_pct=min_adr, max_names=int(max_names),
        always_include=[t.strip().upper() for t in include.replace("\n", ",").split(",") if t.strip()],
        exclude=[t.strip().upper() for t in exclude.replace("\n", ",").split(",") if t.strip()],
        history_sessions=int(hist))
    st.session_state["universe_params"] = new.to_dict()
    st.rerun()
if reset:
    st.session_state.pop("universe_params", None)
    st.rerun()

if u is None:
    st.info("No universe yet.")
    st.stop()

# ── Result ───────────────────────────────────────────────────────────────────
uni = u.universe
ui.kpi_row([
    ("Names", f"{len(uni):,}", f"as of {u.asof}"),
    ("Source", u.source.upper(), "Massive grouped daily bars" if u.source == "massive" else "synthetic market"),
    ("Median $ volume", f"${uni['avg_dollar_volume'].median() / 1e6:,.0f}M", f"{p.avg_window}-session average"),
    ("Median RS", f"{uni['rs_rating'].median():.0f}" if uni["rs_rating"].notna().any() else "—", "1 to 99"),
    ("Sectors", str(uni["sector"].nunique()), "from SIC codes" if u.source == "massive" else "demo labels"),
])

left, right = st.columns([3, 2])
stages = u.funnel
fig = go.Figure(go.Bar(y=[n for n, _ in stages], x=[max(c, 1) for _, c in stages], orientation="h",
                       text=[f"{c:,}" for _, c in stages], textposition="outside",
                       marker_color=[C.GREY] + [C.COPPER] * (len(stages) - 2) + [C.AMBER]))
fig.update_xaxes(type="log", title="names (log scale)")
fig.update_yaxes(autorange="reversed")
sec = uni["sector"].value_counts()
fig2 = go.Figure(go.Bar(x=sec.values, y=sec.index, orientation="h", marker_color=C.AMBER))
fig2.update_yaxes(autorange="reversed")
with left:
    st.subheader("Screen funnel")
    st.plotly_chart(ui.style_fig(fig, 40 + 34 * len(stages)), width="stretch")
with right:
    st.subheader("By sector")
    st.plotly_chart(ui.style_fig(fig2, 40 + 34 * len(stages)), width="stretch")

st.subheader("The universe")
cols = [c for c in ["ticker", "name", "sector", "close", "avg_volume", "avg_dollar_volume", "market_cap", "rs_rating",
                    "off_52w_high", "adr_pct", "sessions", "reason"] if c in uni]
view = uni[cols].copy()
if "off_52w_high" in view:
    view["off_52w_high"] = view["off_52w_high"] * 100
st.dataframe(
    view.sort_values("avg_dollar_volume", ascending=False), hide_index=True, width="stretch", height=480,
    column_config={
        "close": st.column_config.NumberColumn(format="$%.2f"),
        "avg_volume": st.column_config.NumberColumn("avg volume", format="%,.0f"),
        "avg_dollar_volume": st.column_config.NumberColumn("avg $ volume", format="$%,.0f"),
        "market_cap": st.column_config.NumberColumn("market cap", format="$%,.0f"),
        "rs_rating": st.column_config.ProgressColumn("RS", min_value=1, max_value=99, format="%d"),
        "off_52w_high": st.column_config.NumberColumn("vs 52w high", format="%.1f%%"),
        "adr_pct": st.column_config.NumberColumn("ADR %", format="%.2f"),
    })

d1, d2, d3 = st.columns(3)
d1.download_button("Tickers (.txt)", "\n".join(u.tickers()) + "\n", "tickers.txt")
d2.download_button("Universe (.csv)", uni.to_csv(index=False), f"universe_{u.asof}.csv")
d3.download_button("These parameters (universe.toml)", dump_params(p), "universe.toml",
                   help="Commit this file to make the parameters the default for everyone.")
changed = p != load_params()
if changed:
    st.caption("These parameters differ from universe.toml and last only for this browser session. "
               "Download the file and commit it to make them the default.")
_ = (np, pd)
