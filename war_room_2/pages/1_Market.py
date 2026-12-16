import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import html  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from wr2 import config as C  # noqa: E402
from wr2 import market as MK  # noqa: E402
from wr2 import ui  # noqa: E402
from wr2.features.cross_asset import pair_board  # noqa: E402

s = ui.setup_page("Market view", "Top down before bottom up: trend, breadth, participation, rotation, style and stress, "
                                 "weighed together the way the CMT curriculum teaches.")
closes = MK.wide(s.etfs)
br = s.breadth
if "SPY" not in closes or br.empty:
    st.error("The data pull has no SPY bars or no breadth, so the market view cannot be drawn.")
    st.stop()
gone = [t for t in MK.MARKET_ETFS if t not in closes]
if gone:
    st.caption(f"Not in this pull, so left out: {', '.join(gone)}")
woe = MK.weight_of_evidence(closes, br)
VIEW_COLOR = {"RISK-ON": C.LONG, "MIXED": C.AMBER, "RISK-OFF": C.SHORT}

# ── 1 · Weight of the evidence ───────────────────────────────────────────────
last = woe.iloc[-1]
checks = [c for c in woe.columns if c not in ("score", "checks", "view")]
chips = []
for c in checks:
    v = last[c]
    mark, col = ("▲", C.LONG) if v > 0 else (("▼", C.SHORT) if v < 0 else ("■", C.GREY))
    chips.append(f"<div style='display:flex;gap:8px;align-items:center;padding:5px 0;border-bottom:1px solid #1d1d26'>"
                 f"<span style='color:{col};font-family:Fira Code,monospace;width:14px'>{mark}</span>"
                 f"<span style='color:#c9c5cc;font-size:13px'>{html.escape(c)}</span></div>")
vc = VIEW_COLOR[last["view"]]
n_bull, n_bear = int((last[checks] > 0).sum()), int((last[checks] < 0).sum())
hero = (f"<div class='wr-card' style='border-color:{vc}66'>"
        f"<div class='k'>Market view · {html.escape(str(woe.index[-1].date()))}</div>"
        f"<div style='font-family:Orbitron,sans-serif;font-size:34px;color:{vc};letter-spacing:.06em'>{last['view']}</div>"
        f"<div class='v' style='font-family:Fira Code,monospace'>score {last['score']:+.2f} · {n_bull} bullish · {n_bear} bearish · "
        f"{len(checks) - n_bull - n_bear} neutral</div>"
        f"<div class='v'>Risk-on at +0.35 and above, risk-off at −0.35 and below. Each check is +1, 0 or −1.</div></div>")
checks_html = "<div class='wr-card'>" + "".join(chips) + "</div>"

h = woe.tail(250)
spy = closes["SPY"].reindex(h.index)
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.04)
fig.add_trace(go.Scatter(x=spy.index, y=spy, line=dict(color=C.TEXT, width=1.4), name="SPY"), 1, 1)
for view, col in VIEW_COLOR.items():
    m = h["view"] == view
    fig.add_trace(go.Scatter(x=spy.index[m], y=spy[m], mode="markers", marker=dict(color=col, size=4), name=view), 1, 1)
fig.add_trace(go.Bar(x=h.index, y=h["score"], marker_color=[VIEW_COLOR[v] for v in h["view"]], name="score",
                     showlegend=False), 2, 1)
for y in (0.35, -0.35):
    fig.add_hline(y=y, line_dash="dot", line_color=C.GREY, row=2, col=1)
fig.update_yaxes(type="log", row=1, col=1)
fig.update_yaxes(range=[-1, 1], title="evidence", row=2, col=1)

st.subheader("1 · Weight of the evidence")
a, b, c = st.columns([1.1, 1.2, 2.4])
with a:
    st.markdown(hero, unsafe_allow_html=True)
with b:
    st.markdown(checks_html, unsafe_allow_html=True)
with c:
    st.plotly_chart(ui.style_fig(fig, 420), width="stretch")

# ── 2 · Index tape ───────────────────────────────────────────────────────────
st.subheader("2 · Index tape")


def tape_table(names: dict) -> pd.DataFrame:
    rows = []
    for t, name in names.items():
        if t not in closes:
            continue
        r = MK.trend_row(closes[t])
        rows.append({"ticker": t, "name": name if isinstance(name, str) else " ".join(name),
                     "last 60 days": closes[t].dropna().tail(60).round(2).tolist(), **r})
    return pd.DataFrame(rows)


PCT = st.column_config.NumberColumn(format="%.1f%%")


def show_tape(df: pd.DataFrame) -> None:
    view = df.copy()
    for col in ["chg_1d", "chg_1m", "chg_3m", "vs_21ema", "vs_50", "vs_200", "off_high"]:
        view[col] = view[col] * 100
    st.dataframe(view[["ticker", "name", "last 60 days", "last", "chg_1d", "chg_1m", "chg_3m", "vs_21ema", "vs_50", "vs_200",
                       "off_high", "stage", "rsi14"]], hide_index=True, width="stretch",
                 column_config={"last 60 days": st.column_config.LineChartColumn(width="medium"),
                                "last": st.column_config.NumberColumn(format="%.2f"), "chg_1d": PCT, "chg_1m": PCT,
                                "chg_3m": PCT, "vs_21ema": PCT, "vs_50": PCT, "vs_200": PCT, "off_high": PCT,
                                "rsi14": st.column_config.ProgressColumn("RSI 14", min_value=0, max_value=100, format="%.0f")})


show_tape(tape_table(MK.INDICES))

# ── 3 · Participation and ratios ─────────────────────────────────────────────
st.subheader("3 · Participation and intermarket ratios")
ratios = [r for r in MK.RATIOS if r[0] in closes and r[1] in closes]
fig = make_subplots(rows=2, cols=5, subplot_titles=[f"{a}/{b}" for a, b, _ in ratios], vertical_spacing=0.14,
                    horizontal_spacing=0.045)
notes = []
for i, (num, den, meaning) in enumerate(ratios):
    r = (closes[num] / closes[den]).dropna().tail(250)
    r = 100 * r / r.iloc[0]
    up = r.iloc[-1] > r.iloc[-21]
    col = C.LONG if up else C.SHORT
    fig.add_trace(go.Scatter(x=r.index, y=r, line=dict(color=col, width=1.5), showlegend=False), i // 5 + 1, i % 5 + 1)
    fig.add_trace(go.Scatter(x=r.index, y=r.rolling(50).mean(), line=dict(color=C.GREY, width=1, dash="dot"),
                             showlegend=False), i // 5 + 1, i % 5 + 1)
    notes.append({"ratio": f"{num}/{den}", "20-day trend": "rising" if up else "falling", "a rising line means": meaning})
fig.update_annotations(font_size=12, font_color=C.AMBER)
fig.update_xaxes(nticks=3, tickformat="%b", tickangle=0)
fig.update_xaxes(showticklabels=False, row=1)
st.plotly_chart(ui.style_fig(fig, 430), width="stretch")
st.dataframe(pd.DataFrame(notes), hide_index=True, width="stretch")

# ── 4 · Breadth ──────────────────────────────────────────────────────────────
st.subheader("4 · Breadth")
bl = br.iloc[-1]
src = "the whole market (common stocks and ADRs over $3 and $1M a day)" if s.mode == "massive" else "the demo market"
ui.kpi_row([
    ("% above 50-day", f"{bl['pct_above_50']:.0f}%", "above 60 healthy, below 40 weak"),
    ("% above 200-day", f"{bl['pct_above_200']:.0f}%", "the primary-trend breadth"),
    ("T2108-style (% above 40-day)", f"{bl['pct_above_40']:.0f}%", "Worden's; under 20 is washed out"),
    ("McClellan", f"{bl['mcclellan']:+.0f}", f"summation {bl['mcclellan_sum']:+,.0f}"),
    ("New highs − lows", f"{int(bl['nh_nl']):+d}", f"{int(bl['new_highs'])} highs · {int(bl['new_lows'])} lows"),
    ("4% days, 10-day ratio", f"{bl['ratio_4pct_10d']:.2f}" if pd.notna(bl["ratio_4pct_10d"]) else "—",
     "Stockbee: above 2 strong, below 0.5 weak"),
])
b2 = br.tail(250)
spy = closes["SPY"].reindex(b2.index)
fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.3, 0.25, 0.22, 0.23],
                    subplot_titles=["SPY (left) and the advance/decline line (right, rebased)", "% of stocks above 50 and 200-day",
                                    "McClellan oscillator", "New 52-week highs and lows"],
                    specs=[[{"secondary_y": True}], [{}], [{}], [{}]])
fig.add_trace(go.Scatter(x=spy.index, y=spy, line=dict(color=C.TEXT, width=1.3), name="SPY"), 1, 1)
fig.add_trace(go.Scatter(x=b2.index, y=b2["ad_line"] - b2["ad_line"].iloc[0], line=dict(color=C.AMBER, width=1.6),
                         name="A/D line"), 1, 1, secondary_y=True)
fig.add_trace(go.Scatter(x=b2.index, y=b2["pct_above_50"], line=dict(color=C.AMBER, width=1.5), name="% > 50-day"), 2, 1)
fig.add_trace(go.Scatter(x=b2.index, y=b2["pct_above_200"], line=dict(color=C.COPPER, width=1.5), name="% > 200-day"), 2, 1)
for y in (40, 60):
    fig.add_hline(y=y, line_dash="dot", line_color=C.GREY, row=2, col=1)
fig.add_trace(go.Bar(x=b2.index, y=b2["mcclellan"], marker_color=np.where(b2["mcclellan"] >= 0, C.LONG, C.SHORT),
                     name="McClellan", showlegend=False), 3, 1)
fig.add_trace(go.Bar(x=b2.index, y=b2["new_highs"], marker_color=C.LONG, name="new highs"), 4, 1)
fig.add_trace(go.Bar(x=b2.index, y=-b2["new_lows"], marker_color=C.SHORT, name="new lows"), 4, 1)
fig.update_layout(barmode="relative")
fig.update_annotations(font_size=12, font_color=C.AMBER, x=0, xanchor="left")
st.plotly_chart(ui.style_fig(fig, 760), width="stretch")
ui.page_link("pages/3_Movers.py", "Open 4% movers by sector and industry, with the names →")
st.caption(f"Breadth counts every name in {src}. A rising A/D line with SPY confirms the advance; SPY at highs with a "
           "falling A/D line is the classic narrowing warning.")

# ── 5 · Sector rotation ──────────────────────────────────────────────────────
st.subheader("5 · Sector rotation")
rr = MK.rrg(closes[[t for t in list(MK.SECTORS) + ["SPY"] if t in closes]])
left, right = st.columns([3, 2])
fig = go.Figure()
lim_x = max(abs(rr["ratio"] - 100).max(), 2) * 1.15
lim_y = max(abs(rr["momentum"] - 100).max(), 2) * 1.15
for q, (x0, x1, y0, y1, col) in {"Leading": (100, 100 + lim_x, 100, 100 + lim_y, C.LONG),
                                 "Weakening": (100, 100 + lim_x, 100 - lim_y, 100, C.AMBER),
                                 "Lagging": (100 - lim_x, 100, 100 - lim_y, 100, C.SHORT),
                                 "Improving": (100 - lim_x, 100, 100, 100 + lim_y, "#7fb3e0")}.items():
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=col, opacity=0.06, line_width=0)
    fig.add_annotation(x=(x0 + x1) / 2, y=y1 if y1 > 100 else y0, text=q.upper(), showarrow=False,
                       font=dict(color=col, size=11), yshift=-10 if y1 > 100 else 10)
palette = ["#f5a524", "#57c4a6", "#ef7d62", "#7fb3e0", "#a98ad6", "#c8733a", "#e0a374", "#9a96a0", "#ffd27a", "#6fbf73", "#d4573f"]
for i, (t, g) in enumerate(rr.groupby("ticker", sort=False)):
    col = palette[i % len(palette)]
    fig.add_trace(go.Scatter(x=g["ratio"], y=g["momentum"], mode="lines+markers", line=dict(color=col, width=1.5),
                             marker=dict(size=[4] * (len(g) - 1) + [11], color=col), name=f"{t} {MK.SECTORS.get(t, '')}",
                             hovertemplate=t + " · RS-Ratio %{x:.1f} · RS-Mom %{y:.1f}<extra></extra>"))
    lastp = g.iloc[-1]
    fig.add_annotation(x=lastp["ratio"], y=lastp["momentum"], text=t, showarrow=False, font=dict(color=col, size=11), yshift=12)
fig.update_xaxes(range=[100 - lim_x, 100 + lim_x], title="RS-Ratio (trend of relative strength)")
fig.update_yaxes(range=[100 - lim_y, 100 + lim_y], title="RS-Momentum")
fig.update_layout(showlegend=False)
sec = tape_table(MK.SECTORS)
quad = rr[rr["step"] == rr["step"].max()].set_index("ticker")["quadrant"]
sec["quadrant"] = sec["ticker"].map(quad)
sec_view = sec[["ticker", "name", "quadrant", "chg_1m", "chg_3m", "vs_50", "stage"]].copy()
for col in ["chg_1m", "chg_3m", "vs_50"]:
    sec_view[col] = sec_view[col] * 100
with left:
    st.plotly_chart(ui.style_fig(fig, 520), width="stretch")
with right:
    st.dataframe(sec_view.sort_values("chg_1m", ascending=False), hide_index=True, width="stretch", height=430,
                 column_config={"chg_1m": PCT, "chg_3m": PCT, "vs_50": PCT})
    st.caption("Tails show the last 8 weeks; the big dot is today. Rotation usually runs clockwise: "
               "Improving → Leading → Weakening → Lagging. RRG-style maths (de Kempenaer's exact formula is proprietary).")

st.markdown("**Best improving right now** (sectors and sub-sectors, by improvement score)")
from wr2 import rotation as R  # noqa: E402

_eb, _ = R.etf_board(s.etfs)
_top = _eb.head(5)[["ticker", "name", "level", "status", "improvement", "roc_21", "rank_chg_21", "drivers"]]
st.dataframe(_top, hide_index=True, width="stretch",
             column_config={"improvement": st.column_config.ProgressColumn("improvement", min_value=0, max_value=100, format="%d"),
                            "roc_21": st.column_config.NumberColumn("21-day", format="%+.1f%%"),
                            "rank_chg_21": st.column_config.NumberColumn("RS rank Δ 1m", format="%+.0f")})
ui.page_link("pages/2_Rotation.py", "Open Rotation for sub-sectors and industry groups →")

# ── 6 · Style box and stress tape ────────────────────────────────────────────
left, right = st.columns([2, 3])
z = np.full((3, 2), np.nan)
txt = [["", ""], ["", ""], ["", ""]]
for t, (size, style) in MK.STYLE.items():
    if t in closes:
        i, j = ["Large", "Mid", "Small"].index(size), ["Value", "Growth"].index(style)
        c1 = closes[t].dropna()
        z[i, j] = 100 * (c1.iloc[-1] / c1.iloc[-22] - 1)
        txt[i][j] = f"{t}<br>{z[i, j]:+.1f}%"
lim = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1
fig = go.Figure(go.Heatmap(z=z, x=["Value", "Growth"], y=["Large", "Mid", "Small"], text=txt, texttemplate="%{text}",
                           zmin=-lim, zmax=lim, colorscale=[[0, C.SHORT], [0.5, C.PANEL], [1, C.LONG]], showscale=False))
fig.update_yaxes(autorange="reversed")
with left:
    st.subheader("6 · Style box (1 month)")
    st.plotly_chart(ui.style_fig(fig, 330), width="stretch")
with right:
    st.subheader("7 · Cross-asset and stress tape")
    show_tape(tape_table(MK.CROSS))

# ── 8 · Leadership pairs ─────────────────────────────────────────────────────
st.subheader("8 · Leadership pairs")
pb = pair_board(closes)
st.dataframe(pb, hide_index=True, width="stretch",
             column_config={"ratio_mom_20d": st.column_config.NumberColumn("20-day", format="%+.3f"),
                            "ratio_mom_60d": st.column_config.NumberColumn("60-day", format="%+.3f")})
st.caption("Log change in each ratio. LEADING = the first leg beats the second over both windows.")
