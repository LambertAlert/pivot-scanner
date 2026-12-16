import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import html  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import market as MK  # noqa: E402
from wr2 import rotation as R  # noqa: E402
from wr2 import ui  # noqa: E402

s = ui.setup_page("Rotation", "Which sectors, sub-sectors and industry groups are improving fastest: rate of change, "
                              "relative strength and how quickly it is climbing, acceleration, rotation, volume and breadth.")
closes = MK.wide(s.etfs)
if "SPY" not in closes:
    st.error("No SPY bars in this pull, so relative strength cannot be measured.")
    st.stop()


@st.cache_data(show_spinner=False)
def _boards(_etfs: pd.DataFrame, _panel: pd.DataFrame, key: str, by: str, min_members: int):
    eb, eh = R.etf_board(_etfs)
    gb, gh = R.industry_board(_panel, MK.wide(_etfs)["SPY"], by=by, min_members=min_members)
    return eb, eh, gb, gh


u = s.universe
key = f"{s.mode}-{u.asof if u else ''}-{hash(tuple(sorted(s.panel['ticker'].unique())))}"
by = st.sidebar.radio("Group stocks by", ["industry", "sector"], format_func=lambda x: "Industry (SIC)" if x == "industry" else "Sector")
min_members = st.sidebar.slider("Minimum stocks per group", 2, 20, 3)
eb, eh, gb, gh = _boards(s.etfs, s.panel, key, by, min_members)
missing = [t for t in list(MK.SECTORS) + list(MK.SUBSECTORS) if t not in closes]
if missing:
    st.caption(f"Not in this pull, so left out: {', '.join(missing)}")

STATUS_COLOR = {"LEADING": C.LONG, "EMERGING": "#7fb3e0", "FADING": C.AMBER, "LAGGING": C.SHORT, "NEUTRAL": C.GREY}


def card(r: pd.Series, title: str, sub: str) -> str:
    col = STATUS_COLOR[r["status"]]
    move = f"{r['quadrant_before']} → {r['quadrant']}" if r["quadrant_before"] != r["quadrant"] else f"{r['quadrant']}"
    return (f"<div class='wr-card' style='border-color:{col}66;min-height:190px'>"
            f"<div class='k'>{html.escape(sub)}</div>"
            f"<div style='font-family:Orbitron,sans-serif;font-size:17px;color:#e8e6e3'>{html.escape(title)}</div>"
            f"<div style='display:flex;gap:10px;align-items:baseline;margin:6px 0'>"
            f"<span style='font-family:Fira Code,monospace;font-size:26px;color:{col}'>{r['improvement']:.0f}</span>"
            f"<span class='wr-pill' style='background:{col}22;color:{col};border:1px solid {col}66'>{r['status']}</span></div>"
            f"<div class='v' style='font-family:Fira Code,monospace;margin:0'>21d {r['roc_21']:+.1f}% · vs SPY {r['rs_21']:+.1f}%</div>"
            f"<div class='v' style='font-family:Fira Code,monospace;margin:0'>RS rank {r['rank_63']:.0f} "
            f"({r['rank_chg_21']:+.0f} in a month)</div>"
            f"<div class='v' style='margin:2px 0 0'>{html.escape(move)} · {html.escape(r['drivers'])}</div></div>")


# ── 1 · Best improving now ───────────────────────────────────────────────────
st.subheader("1 · Best improving sectors and sub-sectors")
top = eb.head(6)
cards = [card(r, f"{r['ticker']} · {r['name']}", f"{r['level']}" + (f" of {r['parent']}" if r["level"] == "Sub-sector" else ""))
         for _, r in top.iterrows()]


def card_grid(blocks: list[str], per_row: int = 3) -> None:
    for i in range(0, len(blocks), per_row):
        row = st.columns(per_row)
        for c, h in zip(row, blocks[i:i + per_row]):
            c.markdown(h, unsafe_allow_html=True)


card_grid(cards)

ui.page_link("pages/3_Movers.py", "See which groups are throwing 4% breakouts and breakdowns →")

# ── 2 · Strength vs improvement ──────────────────────────────────────────────
st.subheader("2 · Strength against improvement")
left, right = st.columns([3, 2])
fig = go.Figure()
for x0, x1, y0, y1, label, col in [(60, 100, 60, 100, "LEADING", C.LONG), (0, 60, 60, 100, "EMERGING", "#7fb3e0"),
                                   (60, 100, 0, 40, "FADING", C.AMBER), (0, 40, 0, 40, "LAGGING", C.SHORT)]:
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=col, opacity=0.07, line_width=0)
    fig.add_annotation(x=x0 + 2 if x0 == 0 else x1 - 2, y=y1 - 3 if y1 == 100 else y0 + 3, text=label, showarrow=False,
                       xanchor="left" if x0 == 0 else "right", font=dict(color=col, size=11))
for lvl, sym, size in [("Sector", "diamond", 14), ("Sub-sector", "circle", 10)]:
    d = eb[eb["level"] == lvl]
    fig.add_trace(go.Scatter(x=d["rank_63"], y=d["improvement"], mode="markers+text", text=d["ticker"], textposition="top center",
                             textfont=dict(size=10, color=C.TEXT), name=lvl,
                             marker=dict(symbol=sym, size=size, color=[STATUS_COLOR[x] for x in d["status"]],
                                         line=dict(color="#09090e", width=1)),
                             customdata=np.stack([d["name"], d["roc_21"], d["rank_chg_21"]], axis=1),
                             hovertemplate="%{text} · %{customdata[0]}<br>RS rank %{x:.0f} · improvement %{y:.0f}"
                                           "<br>21d %{customdata[1]:+.1f}% · rank %{customdata[2]:+.0f}<extra></extra>"))
fig.update_xaxes(range=[-4, 104], title="Strength: 63-day relative-strength rank")
fig.update_yaxes(range=[-4, 106], title="Improvement score")
fig.update_layout(showlegend=False)
with left:
    st.plotly_chart(ui.style_fig(fig, 520), width="stretch")
with right:
    st.markdown("**How to read it.** Right is strong, up is improving. **Emerging** (top left) is where new leadership "
                "usually shows first: still weak over three months but climbing fast. **Fading** (bottom right) is "
                "old leadership losing its grip. Diamonds are the 11 SPDR sectors, dots are sub-sectors.")
    counts = eb["status"].value_counts().reindex(list(STATUS_COLOR)).fillna(0).astype(int)
    ui.kpi_row([(k.title(), str(counts[k]), "") for k in ("LEADING", "EMERGING")])
    ui.kpi_row([(k.title(), str(counts[k]), "") for k in ("FADING", "LAGGING")])

# ── 3 · The climb ────────────────────────────────────────────────────────────
st.subheader("3 · The climb: relative-strength rank, week by week")
order = eb["ticker"].tolist()
hm = eh.reindex(order)
labels = [f"{t} · {eb.set_index('ticker').at[t, 'name']}" for t in hm.index]
fig = go.Figure(go.Heatmap(z=hm.to_numpy(), x=[d.strftime("%b %d") for d in hm.columns], y=labels, zmin=0, zmax=100,
                           colorscale=[[0, C.SHORT], [0.5, "#2a2a35"], [1, C.LONG]], text=np.round(hm.to_numpy()),
                           texttemplate="%{text:.0f}", textfont=dict(size=9), colorbar=dict(title="rank", thickness=10)))
fig.update_yaxes(autorange="reversed")
st.plotly_chart(ui.style_fig(fig, 26 * len(hm) + 80), width="stretch")
st.caption("Sorted by today's improvement score. Each cell is the 63-day relative-strength percentile against SPY at that "
           "week's close; a row turning from red to green is a group rotating into leadership.")

# ── 4 · Leaderboard ──────────────────────────────────────────────────────────
st.subheader("4 · Leaderboard")
f1, f2 = st.columns([1, 3])
lvl = f1.radio("Show", ["All", "Sectors", "Sub-sectors"], horizontal=True)
parents = sorted(eb["parent"].unique())
pick = f2.multiselect("Parent sector", parents, default=parents)
view = eb[eb["parent"].isin(pick)]
if lvl != "All":
    view = view[view["level"] == lvl[:-1]]
spark = {t: (closes[t] / closes["SPY"]).dropna().tail(60).round(4).tolist() for t in view["ticker"]}
view = view.assign(**{"vs SPY, 60 days": view["ticker"].map(spark), "rotation": view["quadrant_before"] + " → " + view["quadrant"]})
cols_show = ["ticker", "name", "parent", "status", "improvement", "rank_63", "rank_chg_21", "vs SPY, 60 days", "roc_5", "roc_21",
             "roc_63", "roc_126", "rs_21", "accel", "vol_adj_63", "rotation", "ud_vol_20", "vs_50", "off_high", "drivers"]
PCT = st.column_config.NumberColumn(format="%+.1f%%")
st.dataframe(view[[c for c in cols_show if c in view]], hide_index=True, width="stretch", height=min(40 + 35 * len(view), 720),
             column_config={
                 "improvement": st.column_config.ProgressColumn("improvement", min_value=0, max_value=100, format="%d"),
                 "rank_63": st.column_config.ProgressColumn("RS rank", min_value=0, max_value=100, format="%d"),
                 "rank_chg_21": st.column_config.NumberColumn("rank Δ 1m", format="%+.0f"),
                 "vs SPY, 60 days": st.column_config.LineChartColumn(width="small"),
                 "roc_5": PCT, "roc_21": PCT, "roc_63": PCT, "roc_126": PCT, "rs_21": PCT,
                 "accel": st.column_config.NumberColumn("accel", format="%+.1f", help="21-day ROC now minus a month ago"),
                 "vol_adj_63": st.column_config.NumberColumn("ROC / vol", format="%.2f"),
                 "ud_vol_20": st.column_config.NumberColumn("up/down vol (log)", format="%+.2f"),
                 "vs_50": PCT, "off_high": PCT})

# ── 5 · Momentum ladder ──────────────────────────────────────────────────────
st.subheader("5 · Momentum ladder: is the pace picking up?")
t10 = eb.head(10)
fig = go.Figure()
for n, col in [(126, "#4a4452"), (63, C.COPPER), (21, C.AMBER), (5, C.LONG)]:
    fig.add_trace(go.Bar(x=t10["ticker"], y=t10[f"roc_{n}"] * 21 / n, name=f"{n}-day pace", marker_color=col))
fig.update_yaxes(title="return per month at that pace (%)")
fig.update_layout(barmode="group")
st.plotly_chart(ui.style_fig(fig, 360), width="stretch")
st.caption("Each rate of change scaled to a one-month pace. Bars that grow from grey to teal mean the group is moving "
           "faster now than over the last six months: acceleration, not just strength.")

# ── 6 · Industry groups from the stock universe ──────────────────────────────
st.subheader(f"6 · {'Industry groups' if by == 'industry' else 'Sectors'} built from your universe")
if gb.empty:
    st.info("Not enough stocks per group. Lower the minimum in the sidebar.")
else:
    st.caption(f"{len(gb)} groups with at least {min_members} stocks, each an equal-weight index of its members "
               f"({'SIC industry from Massive' if s.mode == 'massive' else 'demo industries'}). Breadth = share of members "
               "above their 50-day; its 10-day change replaces volume in the score.")
    gcards = [card(r, str(r["group"]), f"{r['sector']} · {int(r['members'])} stocks") for _, r in gb.head(6).iterrows()]
    card_grid(gcards)
    gview = gb.assign(rotation=gb["quadrant_before"] + " → " + gb["quadrant"])
    st.dataframe(gview[["group", "sector", "members", "status", "improvement", "rank_63", "rank_chg_21", "roc_5", "roc_21",
                        "roc_63", "rs_21", "accel", "breadth_50", "breadth_chg_10", "near_highs", "rotation", "top_names",
                        "drivers"]], hide_index=True, width="stretch", height=min(40 + 35 * len(gview), 720),
                 column_config={
                     "improvement": st.column_config.ProgressColumn("improvement", min_value=0, max_value=100, format="%d"),
                     "rank_63": st.column_config.ProgressColumn("RS rank", min_value=0, max_value=100, format="%d"),
                     "rank_chg_21": st.column_config.NumberColumn("rank Δ 1m", format="%+.0f"),
                     "roc_5": PCT, "roc_21": PCT, "roc_63": PCT, "rs_21": PCT,
                     "accel": st.column_config.NumberColumn("accel", format="%+.1f"),
                     "breadth_50": st.column_config.NumberColumn("% > 50-day", format="%.0f%%"),
                     "breadth_chg_10": st.column_config.NumberColumn("breadth Δ 10d", format="%+.0f"),
                     "near_highs": st.column_config.NumberColumn("near 52w high", format="%d"),
                     "top_names": st.column_config.TextColumn("best 3 this month")})
    if not gh.empty:
        gtop = gb.head(15)["group"].tolist()
        ghm = gh.reindex(gtop)
        fig = go.Figure(go.Heatmap(z=ghm.to_numpy(), x=[d.strftime("%b %d") for d in ghm.columns], y=ghm.index, zmin=0, zmax=100,
                                   colorscale=[[0, C.SHORT], [0.5, "#2a2a35"], [1, C.LONG]], text=np.round(ghm.to_numpy()),
                                   texttemplate="%{text:.0f}", textfont=dict(size=9), colorbar=dict(title="rank", thickness=10)))
        fig.update_yaxes(autorange="reversed")
        st.markdown("**The climb for the 15 most improved groups**")
        st.plotly_chart(ui.style_fig(fig, 26 * len(ghm) + 80), width="stretch")

# ── 7 · Method ───────────────────────────────────────────────────────────────
with st.expander("How the improvement score works"):
    st.markdown("""
| Input | Weight | What it measures |
| --- | --- | --- |
| RS rank change, 1 month | 25% | How far the group's 63-day relative-strength percentile has climbed in 21 sessions |
| Acceleration | 20% | 21-day rate of change now minus a month ago |
| Rotation momentum | 20% | RRG-style RS-Momentum above or below 100 |
| 21-day excess return | 15% | Return over the month minus SPY's |
| Up/down volume, or breadth change for groups | 10% | Up-day vs down-day volume; for groups, the 10-day change in % above the 50-day |
| Trend | 10% | Distance above the 50-day average |

Each input is z-scored across all groups (capped at ±2.5), weighted and summed; the score is that sum's percentile, 0 to 100.
**Status** pairs it with strength (the 63-day RS rank): Leading ≥ 60 on both; Emerging = improvement ≥ 60 with strength
under 60; Fading = strength ≥ 60 with improvement under 40; Lagging = both under 40.

**Why weight the last month:** Moskowitz and Grinblatt (1999) found industry momentum strongest at short horizons and,
unlike single stocks, not reversing at one month. The weights are a reasoned starting point, not fitted: test them with
the IC tools on the Signals page before leaning on them.
""")
