import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import movers as MV  # noqa: E402
from wr2 import ui  # noqa: E402

s = ui.setup_page("4% movers", "Breakouts (up 4%+ on rising volume) against breakdowns (down 4%+ on rising volume), by sector "
                               "and industry, with the names behind every count.")


@st.cache_data(show_spinner=False)
def _moves(_panel: pd.DataFrame, key: str) -> pd.DataFrame:
    return MV.daily_moves(_panel)


@st.cache_data(show_spinner=False)
def _emas(_panel: pd.DataFrame, key: str):
    return MV.ema_frames(_panel)


key = f"{s.mode}-{s.universe.asof if s.universe else ''}-{hash(tuple(sorted(s.panel['ticker'].unique())))}"
mv = _moves(s.panel, key)
members = s.panel.groupby("ticker")[["sector", "industry"]].first().reset_index()
uni = s.universe.universe.set_index("ticker") if s.universe is not None else pd.DataFrame()
days = MV.sessions(mv)

# ── Controls ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns([1.2, 1.4, 1.2, 1, 1])
thr = c1.slider("Move threshold (%)", 3.0, 10.0, 4.0, 0.5) / 100
window = c2.radio("Window", [1, 5, 10], format_func=lambda n: "Last session" if n == 1 else f"Last {n} sessions", horizontal=True)
asof = c3.selectbox("As of", list(reversed(days[-30:])), format_func=lambda d: pd.Timestamp(d).strftime("%a %b %d, %Y"))
need_vol = c4.checkbox("Volume up", True, help="Stockbee's rule: volume above the prior day. Untick to count every 4% close.")
min_vol = c5.number_input("Min volume (K shares)", 0, 10_000, 100, 50) * 1_000

ev = MV.events(mv, asof, window, thr, need_vol, min_vol)
ev = ev.merge(members, on="ticker", how="left", suffixes=("_x", ""))
ev = ev.drop(columns=[c for c in ev.columns if c.endswith("_x")])
tot = MV.totals(mv[mv["date"] <= asof], thr, need_vol, min_vol)
n_up, n_dn = int((ev["side"] == 1).sum()), int((ev["side"] == -1).sum())
day_s = pd.Timestamp(asof).strftime("%b %d")
label = f"on {day_s}" if window == 1 else f"in the {window} sessions to {day_s}"
pct = f"{thr * 100:g}%"

# ── 1 · The count ────────────────────────────────────────────────────────────
r5, r10 = tot["ratio_5d"].iloc[-1], tot["ratio_10d"].iloc[-1]
ui.kpi_row([
    (f"+{pct} breakouts", str(n_up), label),
    (f"−{pct} breakdowns", str(n_dn), label),
    ("Net", f"{n_up - n_dn:+d}", f"of {len(members):,} names in the universe"),
    ("5-day ratio", f"{r5:.2f}" if pd.notna(r5) else "—", "breakouts ÷ breakdowns"),
    ("10-day ratio", f"{r10:.2f}" if pd.notna(r10) else "—", "Stockbee: above 2 strong, below 0.5 weak"),
])
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06,
                    subplot_titles=[f"Daily +{pct} and −{pct} movers", "10-day ratio"])
fig.add_trace(go.Bar(x=tot.index, y=tot["up"], marker_color=C.LONG, name="breakouts"), 1, 1)
fig.add_trace(go.Bar(x=tot.index, y=-tot["down"], marker_color=C.SHORT, name="breakdowns"), 1, 1)
fig.add_trace(go.Scatter(x=tot.index, y=tot["ratio_10d"], line=dict(color=C.AMBER, width=1.8), name="10-day ratio"), 2, 1)
for y in (0.5, 2):
    fig.add_hline(y=y, line_dash="dot", line_color=C.GREY, row=2, col=1)
fig.update_layout(barmode="relative", showlegend=False)
fig.update_annotations(font_color=C.AMBER, font_size=12, x=0, xanchor="left")
st.plotly_chart(ui.style_fig(fig, 380), width="stretch")
st.caption(f"Counted across your screened universe ({len(members):,} names, {s.mode} data). Loosen the price or liquidity "
           "filters on the Universe page to count more of the market.")


def names_list(df: pd.DataFrame, side: int, k: int = 8) -> str:
    d = df[df["side"] == side].sort_values("chg", ascending=side < 0)
    t = d.drop_duplicates("ticker")["ticker"].tolist()
    return ", ".join(t[:k]) + (f" +{len(t) - k}" if len(t) > k else "")


def diverging(tab: pd.DataFrame, col: str, height: int) -> go.Figure:
    t = tab.iloc[::-1]
    f = go.Figure()
    f.add_trace(go.Bar(y=t[col], x=-t["down"], orientation="h", marker_color=C.SHORT, name="breakdowns",
                       text=[str(v) if v else "" for v in t["down"]], textposition="outside",
                       hovertemplate="%{y}: %{text} breakdowns<extra></extra>"))
    f.add_trace(go.Bar(y=t[col], x=t["up"], orientation="h", marker_color=C.LONG, name="breakouts",
                       text=[str(v) if v else "" for v in t["up"]], textposition="outside",
                       hovertemplate="%{y}: %{text} breakouts<extra></extra>"))
    lim = max(1, int(max(t["up"].max(), t["down"].max()))) * 1.25
    f.update_layout(barmode="relative", showlegend=False)
    f.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=C.MUTED, title="← breakdowns · breakouts →")
    return ui.style_fig(f, height)


TABLE_CFG = {
    "members": st.column_config.NumberColumn("names", format="%d"),
    "up": st.column_config.NumberColumn("▲ breakouts", format="%d"),
    "down": st.column_config.NumberColumn("▼ breakdowns", format="%d"),
    "net": st.column_config.NumberColumn("net", format="%+d"),
    "ratio": st.column_config.TextColumn("up ÷ down"),
    "pct_moving": st.column_config.ProgressColumn("% of group moving", min_value=0, max_value=100, format="%.0f%%"),
    "net_pct": st.column_config.NumberColumn("net % of group", format="%+.0f%%"),
    "breakout names": st.column_config.TextColumn(width="medium"),
    "breakdown names": st.column_config.TextColumn(width="medium"),
}

# ── 2 · By sector ────────────────────────────────────────────────────────────
st.subheader("2 · By sector")
sec = MV.by_group(ev, members, "sector")
sec["ratio"] = [f"{r:.2f}" if pd.notna(r) else ("all up" if u else "—") for r, u in zip(sec["ratio"], sec["up"])]
sec["breakout names"] = [names_list(ev[ev["sector"] == g], 1) for g in sec["sector"]]
sec["breakdown names"] = [names_list(ev[ev["sector"] == g], -1) for g in sec["sector"]]
left, right = st.columns([2, 3])
with left:
    st.plotly_chart(diverging(sec, "sector", 60 + 34 * len(sec)), width="stretch")
with right:
    st.dataframe(sec[["sector", "members", "up", "down", "net", "ratio", "pct_moving", "breakout names", "breakdown names"]],
                 hide_index=True, width="stretch", column_config=TABLE_CFG, height=min(60 + 35 * len(sec), 520))
hist = MV.net_history(mv[mv["date"] <= asof], members, "sector", 15, thr, need_vol, min_vol).reindex(sec["sector"])
lim = max(1, int(np.abs(hist.to_numpy()).max()))
fig = go.Figure(go.Heatmap(z=hist.to_numpy(), x=[pd.Timestamp(d).strftime("%b %d") for d in hist.columns], y=hist.index,
                           zmin=-lim, zmax=lim, colorscale=[[0, C.SHORT], [0.5, "#1d1d26"], [1, C.LONG]],
                           text=hist.to_numpy(), texttemplate="%{text:+d}", colorbar=dict(title="net", thickness=10)))
fig.update_yaxes(autorange="reversed")
st.markdown("**Net movers by sector, session by session** (breakouts minus breakdowns)")
st.plotly_chart(ui.style_fig(fig, 60 + 30 * len(hist)), width="stretch")

# ── 3 · By industry ──────────────────────────────────────────────────────────
st.subheader("3 · By industry (sub-sector)")
pick_sec = st.selectbox("Sector", ["All sectors"] + sec["sector"].tolist())
mem_i = members if pick_sec == "All sectors" else members[members["sector"] == pick_sec]
ev_i = ev if pick_sec == "All sectors" else ev[ev["sector"] == pick_sec]
ind = MV.by_group(ev_i, mem_i, "industry")
ind = ind.merge(mem_i.groupby("industry")["sector"].agg(lambda x: x.mode().iat[0]).rename("sector"), on="industry", how="left")
active = ind[(ind["up"] + ind["down"]) > 0]
if active.empty:
    st.info(f"No {pct} movers in {pick_sec.lower()} {label}.")
else:
    top_active = active.assign(act=active["up"] + active["down"]).sort_values(["act", "net"], ascending=False).head(25)
    top_active = top_active.sort_values(["net", "up"], ascending=False)
    top_active["breakout names"] = [names_list(ev_i[ev_i["industry"] == g], 1) for g in top_active["industry"]]
    top_active["breakdown names"] = [names_list(ev_i[ev_i["industry"] == g], -1) for g in top_active["industry"]]
    left, right = st.columns([2, 3])
    with left:
        st.plotly_chart(diverging(top_active, "industry", 60 + 30 * len(top_active)), width="stretch")
    with right:
        st.dataframe(top_active[["industry", "sector", "members", "up", "down", "net", "pct_moving", "breakout names",
                                 "breakdown names"]], hide_index=True, width="stretch", column_config=TABLE_CFG,
                     height=min(60 + 35 * len(top_active), 720))
    st.caption(f"The {len(top_active)} most active of {len(ind)} industries. A cluster of breakouts in one industry, "
               "with few breakdowns, is the group move Stockbee looks for.")

# ── 4 · The names ────────────────────────────────────────────────────────────
st.subheader("4 · The names")
n1, n2, n3 = st.columns([1, 2, 2])
side = n1.radio("Show", ["Both", "Breakouts", "Breakdowns"], horizontal=False)
secs = n2.multiselect("Sectors", sorted(ev["sector"].dropna().unique()), placeholder="All sectors")
inds_avail = sorted(ev[ev["sector"].isin(secs)]["industry"].dropna().unique()) if secs else sorted(ev["industry"].dropna().unique())
inds = n3.multiselect("Industries", inds_avail, placeholder="All industries")
names = ev.copy()
if side != "Both":
    names = names[names["side"] == (1 if side == "Breakouts" else -1)]
if secs:
    names = names[names["sector"].isin(secs)]
if inds:
    names = names[names["industry"].isin(inds)]
if not uni.empty:
    for col in ("name", "rs_rating", "off_52w_high"):
        if col in uni:
            names[col] = names["ticker"].map(uni[col])
rc = MV.repeat_counts(mv, asof, 31, thr, need_vol, min_vol).set_index("ticker")
names["x31"] = names["ticker"].map(rc["up"].astype(str) + " ▲ / " + rc["down"].astype(str) + " ▼")
names["move"] = np.where(names["side"] == 1, "▲ breakout", "▼ breakdown")
names["chg"] = 100 * names["chg"]
if "off_52w_high" in names:
    names["off_52w_high"] = 100 * names["off_52w_high"]
cols = [c for c in ["date", "ticker", "name", "move", "chg", "x31", "sector", "industry", "close", "vol_vs_prev", "rvol_50",
                    "dollar_volume", "rs_rating", "off_52w_high"] if c in names]
st.dataframe(names[cols].sort_values(["date", "chg"], ascending=[False, False]), hide_index=True, width="stretch",
             height=min(60 + 35 * len(names), 640),
             column_config={"date": st.column_config.DateColumn(format="MMM DD"),
                            "chg": st.column_config.NumberColumn("% change", format="%+.1f%%"),
                            "x31": st.column_config.TextColumn("last 31 days", help="Breakouts / breakdowns, 31 days to the as-of date"),
                            "close": st.column_config.NumberColumn(format="$%.2f"),
                            "vol_vs_prev": st.column_config.NumberColumn("vol ÷ prior day", format="%.1fx"),
                            "rvol_50": st.column_config.NumberColumn("RVOL 50", format="%.1fx"),
                            "dollar_volume": st.column_config.NumberColumn("$ volume", format="$%,.0f"),
                            "rs_rating": st.column_config.ProgressColumn("RS", min_value=1, max_value=99, format="%d"),
                            "off_52w_high": st.column_config.NumberColumn("vs 52w high", format="%.1f%%")})
st.download_button("Download these names (.csv)", names[cols].to_csv(index=False), f"movers_{pd.Timestamp(asof).date()}.csv")
st.caption(f"{len(names)} moves shown. In a multi-session window a name appears once for each day it moved.")

# ── 5 · 31-day counter ───────────────────────────────────────────────────────
st.subheader("5 · 31-day counter")
start31 = (pd.Timestamp(asof) - pd.Timedelta(days=30)).strftime("%b %d")
rep = MV.repeat_counts(mv, asof, 31, thr, need_vol, min_vol)
rep = rep.merge(members, on="ticker", how="left")
if not uni.empty and "name" in uni:
    rep["name"] = rep["ticker"].map(uni["name"])
if not uni.empty and "rs_rating" in uni:
    rep["rs_rating"] = rep["ticker"].map(uni["rs_rating"])
multi_up, multi_dn = rep[rep["up"] >= 2], rep[rep["down"] >= 2]
both = rep[(rep["up"] >= 1) & (rep["down"] >= 1)]
sessions31 = int(rep["sessions"].iat[0]) if len(rep) else 0
ui.kpi_row([
    ("Names that moved", str(len(rep)), f"{start31} – {day_s} · {sessions31} sessions"),
    ("2+ breakouts", str(len(multi_up)), ", ".join(multi_up.sort_values("up", ascending=False)["ticker"].head(4)) or "none"),
    ("2+ breakdowns", str(len(multi_dn)), ", ".join(multi_dn.sort_values("down", ascending=False)["ticker"].head(4)) or "none"),
    ("On both lists", str(len(both)), "broke out and broke down in the window"),
])
f1, f2, f3 = st.columns([1.3, 1, 2])
min_hits = f1.radio("Show names with", [2, 3, 1], format_func=lambda k: f"{k}+ moves" if k > 1 else "any move", horizontal=True)
which = f2.radio("List", ["Either", "Breakouts", "Breakdowns"], horizontal=True)
secs31 = f3.multiselect("Sectors ", sorted(rep["sector"].dropna().unique()), placeholder="All sectors")
view = rep
if which == "Breakouts":
    view = view[view["up"] >= min_hits]
elif which == "Breakdowns":
    view = view[view["down"] >= min_hits]
else:
    view = view[(view["up"] >= min_hits) | (view["down"] >= min_hits)]
if secs31:
    view = view[view["sector"].isin(secs31)]
view = view.assign(last_move=np.where(view["last_side"] == 1, "▲ ", "▼ ") + view["last"].dt.strftime("%b %d"),
                   last_chg=100 * view["last_chg"], window_chg=100 * view["window_chg"])
if which == "Breakdowns":
    view = view.sort_values(["down", "last"], ascending=[False, False])
elif which == "Breakouts":
    view = view.sort_values(["up", "last"], ascending=[False, False])
closes_w, emas_w = _emas(s.panel, key)
ema_now = MV.ema_status(closes_w, emas_w, asof)


def ema_marks(t: str) -> str:
    if t not in ema_now.index:
        return ""
    r = ema_now.loc[t]
    return "  ".join(f"{n}{'·' if pd.isna(r[f'above_{n}']) else ('✓' if bool(r[f'above_{n}']) else '✗')}" for n in MV.EMA_SPANS)


view = view.assign(emas=view["ticker"].map(ema_marks), dist_21=view["ticker"].map(ema_now["dist_21"]))
cols31 = [c for c in ["ticker", "name", "up", "down", "net", "last_move", "last_chg", "window_chg", "emas", "dist_21",
                      "sector", "industry", "rs_rating", "dates_up", "dates_down"] if c in view]
if view.empty:
    st.info("No names match. Try 'any move' or widen the filters.")
else:
    st.dataframe(view[cols31], hide_index=True, width="stretch", height=min(60 + 35 * len(view), 640),
                 column_config={"up": st.column_config.NumberColumn("▲ breakouts", format="%d"),
                                "down": st.column_config.NumberColumn("▼ breakdowns", format="%d"),
                                "net": st.column_config.NumberColumn(format="%+d"),
                                "last_move": st.column_config.TextColumn("last move"),
                                "last_chg": st.column_config.NumberColumn("last move %", format="%+.1f%%"),
                                "window_chg": st.column_config.NumberColumn("31-day % change", format="%+.1f%%"),
                                "emas": st.column_config.TextColumn("above EMA 10 · 21 · 50", help="✓ close above the EMA, ✗ below"),
                                "dist_21": st.column_config.NumberColumn("vs 21 EMA", format="%+.1f%%"),
                                "rs_rating": st.column_config.ProgressColumn("RS", min_value=1, max_value=99, format="%d"),
                                "dates_up": st.column_config.TextColumn("breakout dates", width="medium"),
                                "dates_down": st.column_config.TextColumn("breakdown dates", width="medium")})
    st.download_button("Download the 31-day counter (.csv)", view[cols31].to_csv(index=False),
                       f"movers_31d_{pd.Timestamp(asof).date()}.csv")
# EMA health of the repeat movers
rep_f = rep[rep["sector"].isin(secs31)] if secs31 else rep
hits = max(min_hits, 1)
hits_label = "any" if hits == 1 else f"{hits}+"
sets = {f"{hits_label} breakouts": rep_f.loc[rep_f["up"] >= hits, "ticker"].tolist(),
        f"{hits_label} breakdowns": rep_f.loc[rep_f["down"] >= hits, "ticker"].tolist(),
        "whole universe": members["ticker"].tolist()}
SET_COLOR = {0: C.LONG, 1: C.SHORT, 2: C.GREY}
st.markdown(f"**Above the 10, 21 and 50-day EMA** (as of {day_s}; the repeat names against the whole universe)")


def pct_now(tickers: list[str]) -> dict[int, float]:
    st_ = ema_now.reindex(tickers)
    return {n: 100 * st_[f"above_{n}"].dropna().astype(bool).mean() if st_[f"above_{n}"].notna().any() else np.nan
            for n in MV.EMA_SPANS}


now = {k: pct_now(v) for k, v in sets.items()}
tiles = []
for n in MV.EMA_SPANS:
    a, b, u = (now[k][n] for k in sets)
    fmt = (lambda v: "—" if pd.isna(v) else f"{v:.0f}%")
    tiles.append((f"Above {n}-day EMA", f"{fmt(a)} ▲ · {fmt(b)} ▼", f"repeat breakouts · breakdowns; universe {fmt(u)}"))
ui.kpi_row(tiles)
e1, e2 = st.columns([2, 3])
with e1:
    fig = go.Figure()
    for i, (k, v) in enumerate(now.items()):
        fig.add_trace(go.Bar(y=[f"{n} EMA" for n in MV.EMA_SPANS], x=[v[n] for n in MV.EMA_SPANS], orientation="h",
                             name=f"{k} ({len(sets[k])})",
                             marker_color=SET_COLOR[i], text=[("" if pd.isna(v[n]) else f"{v[n]:.0f}%") for n in MV.EMA_SPANS],
                             textposition="outside", hovertemplate="%{y}: %{x:.0f}% above<extra>" + k + "</extra>"))
    fig.add_vline(x=50, line_dash="dot", line_color=C.MUTED)
    fig.update_layout(barmode="group")
    fig.update_xaxes(range=[0, 112], title="% of names above")
    fig.update_yaxes(autorange="reversed")
    ui.style_fig(fig, 360).update_layout(legend=dict(orientation="h", y=-0.22, x=0, yanchor="top"), margin=dict(b=70))
    st.plotly_chart(fig, width="stretch")
with e2:
    start_ts = pd.Timestamp(asof) - pd.Timedelta(days=30)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=list(sets)[:2], horizontal_spacing=0.04)
    dash = {10: "dot", 21: "dash", 50: "solid"}
    for j, k in enumerate(list(sets)[:2]):
        h = MV.pct_above(closes_w, emas_w, sets[k], start_ts, asof)
        for n in MV.EMA_SPANS:
            fig.add_trace(go.Scatter(x=h.index, y=h[f"ema_{n}"], name=f"{n} EMA", showlegend=j == 0,
                                     line=dict(color=SET_COLOR[j], dash=dash[n], width=2 if n == 21 else 1.5),
                                     hovertemplate=f"{n} EMA" + ": %{y:.0f}%<extra></extra>"), 1, j + 1)
    fig.add_hline(y=50, line_dash="dot", line_color=C.MUTED)
    fig.update_yaxes(range=[0, 100], title_text="% above", row=1, col=1)
    fig.update_xaxes(nticks=5)
    fig.update_annotations(font_color=C.AMBER, font_size=12)
    ui.style_fig(fig, 360).update_layout(legend=dict(orientation="h", y=-0.2, x=0, yanchor="top"), margin=dict(b=80, t=40))
    st.plotly_chart(fig, width="stretch")
st.caption("Right: the same shares day by day across the 31-day window, for today's repeat names (dotted 10, dashed 21, "
           "solid 50). Repeat breakouts holding above the 21 EMA are still being bought; repeat breakdowns back above it "
           "may be basing.")

# Where the repeat movers come from: sector → industry
SECTOR_PALETTE = ["#f5a524", "#57c4a6", "#7aa2f7", "#c8733a", "#bb9af7", "#e0af68", "#2ac3de", "#ef7d62", "#9ece6a",
                  "#f7768e", "#a9b1d6", "#73daca", "#ff9e64", "#b4f9f8"]
sector_color = {sct: SECTOR_PALETTE[i % len(SECTOR_PALETTE)] for i, sct in enumerate(sorted(members["sector"].dropna().unique()))}
sector_color["Unknown"] = C.GREY


def sunburst(g: pd.DataFrame, title: str) -> go.Figure:
    sec_tot = g.groupby("sector").agg(names=("names", "sum"), moves=("moves", "sum")).reset_index()
    total = int(sec_tot["names"].sum())
    ids = ["root"] + sec_tot["sector"].tolist() + (g["sector"] + "/" + g["industry"]).tolist()
    labels = [f"{total} names"] + sec_tot["sector"].tolist() + g["industry"].tolist()
    parents = [""] + ["root"] * len(sec_tot) + g["sector"].tolist()
    values = [total] + sec_tot["names"].tolist() + g["names"].tolist()
    colors = [C.PANEL] + [sector_color.get(x, C.GREY) for x in sec_tot["sector"]] + [sector_color.get(x, C.GREY) for x in g["sector"]]
    hover = ([title] + [f"{n} names · {m} moves" for n, m in zip(sec_tot["names"], sec_tot["moves"])]
             + [f"{n} names · {m} moves<br>{t}" for n, m, t in zip(g["names"], g["moves"], g["tickers"])])
    f = go.Figure(go.Sunburst(ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
                              marker=dict(colors=colors, line=dict(color=C.BG, width=1.5)), customdata=hover,
                              hovertemplate="<b>%{label}</b><br>%{customdata}<extra></extra>",
                              insidetextorientation="radial", textfont=dict(size=11), maxdepth=3))
    f.update_layout(title=dict(text=title, font=dict(color=C.AMBER, size=13), x=0.01), margin=dict(l=5, r=5, t=36, b=5))
    return ui.style_fig(f, 430)


st.markdown(f"**Which sectors and industries the repeat movers come from** ({hits_label} moves; inner ring sector, outer "
            "ring industry, sized by number of names; hover for the tickers)")
g_up, g_dn = MV.repeat_groups(rep_f, 1, hits), MV.repeat_groups(rep_f, -1, hits)
sb1, sb2 = st.columns(2)
with sb1:
    if g_up.empty:
        st.info(f"No names with {hits_label} breakouts.")
    else:
        st.plotly_chart(sunburst(g_up, f"▲ {hits_label} breakouts"), width="stretch")
with sb2:
    if g_dn.empty:
        st.info(f"No names with {hits_label} breakdowns.")
    else:
        st.plotly_chart(sunburst(g_dn, f"▼ {hits_label} breakdowns"), width="stretch")

# Head to head: repeat breakout names against repeat breakdown names, by sector and by industry
lvl = st.radio("Compare by", ["sector", "industry"], horizontal=True, key="rep_level")
cmp_ = pd.concat([g_up.groupby(lvl)["names"].sum().rename("up"), g_dn.groupby(lvl)["names"].sum().rename("down")], axis=1).fillna(0)
if not cmp_.empty:
    cmp_ = cmp_.astype(int).assign(net=lambda d: d["up"] - d["down"], act=lambda d: d["up"] + d["down"])
    cmp_ = cmp_.sort_values("act", ascending=False).head(15).sort_values(["net", "up"])
    lab = cmp_.index.tolist()
    fig = go.Figure()
    fig.add_trace(go.Bar(y=lab, x=-cmp_["down"], orientation="h", marker_color=C.SHORT, name="repeat breakdowns",
                         text=[str(v) if v else "" for v in cmp_["down"]], textposition="outside",
                         hovertemplate="%{y}: %{text} names with repeat breakdowns<extra></extra>"))
    fig.add_trace(go.Bar(y=lab, x=cmp_["up"], orientation="h", marker_color=C.LONG, name="repeat breakouts",
                         text=[str(v) if v else "" for v in cmp_["up"]], textposition="outside",
                         hovertemplate="%{y}: %{text} names with repeat breakouts<extra></extra>"))
    fig.add_trace(go.Scatter(y=lab, x=cmp_["net"], mode="markers", marker=dict(color=C.AMBER, size=9, symbol="diamond"),
                             name="net", hovertemplate="%{y}: net %{x:+d}<extra></extra>"))
    lim = max(1, int(cmp_[["up", "down"]].to_numpy().max())) * 1.3
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.1, x=0))
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=C.MUTED, title="← repeat breakdowns · repeat breakouts → (names)")
    st.plotly_chart(ui.style_fig(fig, 80 + 30 * len(cmp_)), width="stretch")
    st.caption("Leaders sit at the top (most net repeat breakouts), laggards at the bottom. The amber diamond is the net.")

with st.expander("Industry table"):
    grp = rep_f.groupby(["sector", "industry"]).agg(names=("ticker", "nunique"), up=("up", "sum"), down=("down", "sum"),
                                                     repeaters=("total", lambda t: int((t >= 2).sum()))).reset_index()
    grp = grp[grp["repeaters"] > 0].sort_values(["repeaters", "up"], ascending=False)
    st.dataframe(grp, hide_index=True, width="stretch",
                 column_config={"names": st.column_config.NumberColumn("names that moved"),
                                "up": st.column_config.NumberColumn("▲ breakouts"),
                                "down": st.column_config.NumberColumn("▼ breakdowns"),
                                "repeaters": st.column_config.NumberColumn("names with 2+ moves")})
st.caption(f"Rolling count of the 31 calendar days ending {day_s}, using the same threshold and volume rule as above. "
           "Change the as-of date to roll the window back. A name with 2+ breakouts is showing repeated momentum bursts; "
           "2+ breakdowns is repeated distribution.")
