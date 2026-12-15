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

s = ui.setup_page("CMT", "The Chartered Market Technician toolkit on today's tape: Dow theory, trend and momentum, "
                         "intermarket, the business cycle, relative strength and seasonality, each with its evidence.")
closes = MK.wide(s.etfs)
missing = [t for t in ("SPY", "DIA", "IYT", "TLT", "DBC", "UUP") if t not in closes]
if missing:
    st.error(f"These ETFs are missing from the data pull: {', '.join(missing)}. The CMT pages need them.")
    st.stop()
tabs = st.tabs(["Dow theory", "Trend and momentum", "Intermarket", "Business cycle", "Relative strength", "Seasonality",
                "Evidence"])

# ── Dow theory ───────────────────────────────────────────────────────────────
with tabs[0]:
    d = MK.dow_theory(closes["DIA"], closes["IYT"])
    vc = C.LONG if d["verdict"] == "CONFIRMED UP" else C.SHORT if d["verdict"] == "CONFIRMED DOWN" else C.AMBER
    card = (f"<div class='wr-card' style='border-color:{vc}66'><div class='k'>Dow theory · primary trend</div>"
            f"<div style='font-family:Orbitron,sans-serif;font-size:28px;color:{vc}'>{html.escape(d['verdict'])}</div>"
            f"<div class='v'>Industrials (DIA): {d['industrials']} · {d['ind_off_high']:+.1%} from 52-week high</div>"
            f"<div class='v'>Transports (IYT): {d['transports']} · {d['trn_off_high']:+.1%} from 52-week high</div></div>")
    rules = ("<div class='wr-card'><div class='k'>The rules used</div>"
             "<div class='v'>A trend is UP when the last two confirmed swing highs and lows both rise (DOWN when both fall), "
             "or when price has already broken the last swing high (low). A swing point is confirmed 10 sessions after it "
             "forms, so nothing here looks ahead.</div>"
             "<div class='v'>The averages must agree. A new high in one that the other does not match is a "
             "non-confirmation: the old warning that the move is narrowing.</div></div>")
    a, b = st.columns([1, 2])
    with a:
        st.markdown(card, unsafe_allow_html=True)
        st.markdown(rules, unsafe_allow_html=True)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=["Industrials (DIA)",
                                                                                                   "Transports (IYT)"])
    for i, t in enumerate(["DIA", "IYT"]):
        c = closes[t].dropna().tail(260)
        sw = MK.swings(c)
        fig.add_trace(go.Scatter(x=c.index, y=c, line=dict(color=C.TEXT, width=1.3), name=t), i + 1, 1)
        for kind, col, sym in [("high", C.LONG, "triangle-down"), ("low", C.SHORT, "triangle-up")]:
            k = sw[sw["kind"] == kind]
            fig.add_trace(go.Scatter(x=k["date"], y=k["price"], mode="markers", marker=dict(color=col, size=9, symbol=sym),
                                     name=f"swing {kind}", showlegend=i == 0), i + 1, 1)
    fig.update_annotations(font_color=C.AMBER, font_size=12, x=0, xanchor="left")
    fig.update_layout(showlegend=False)
    with b:
        st.plotly_chart(ui.style_fig(fig, 520), width="stretch")
        st.caption("▼ teal = confirmed swing high · ▲ coral = confirmed swing low")

# ── Trend and momentum ───────────────────────────────────────────────────────
with tabs[1]:
    choices = {**MK.INDICES, **MK.SECTORS, **MK.CROSS}
    t = st.selectbox("Instrument", [x for x in choices if x in closes], format_func=lambda x: f"{x} · {choices[x]}")
    c = closes[t].dropna().tail(300)
    k, r, m = MK.kst(c), MK.rsi(c), MK.macd(c)
    tr = MK.trend_row(c)
    hi63 = c.iloc[-1] >= c.tail(63).max() * 0.995
    rsi_hi = r.iloc[-1] >= r.tail(63).max() - 1
    lo63 = c.iloc[-1] <= c.tail(63).min() * 1.005
    rsi_lo = r.iloc[-1] <= r.tail(63).min() + 1
    div = ("Bearish divergence: price near a 3-month high, RSI is not" if hi63 and not rsi_hi else
           "Bullish divergence: price near a 3-month low, RSI is not" if lo63 and not rsi_lo else "No divergence")
    ui.kpi_row([("Stage", tr["stage"], "Weinstein, 30-week line"), ("vs 50-day", f"{tr['vs_50']:+.1%}", ""),
                ("vs 200-day", f"{tr['vs_200']:+.1%}", ""), ("KST", f"{k['kst'].iloc[-1]:+.1f}",
                 "above signal" if k["kst"].iloc[-1] > k["signal"].iloc[-1] else "below signal"),
                ("RSI 14", f"{r.iloc[-1]:.0f}", div)])
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.4, 0.2, 0.2, 0.2],
                        subplot_titles=[f"{t} with 50 and 200-day", "Pring KST and signal", "RSI 14", "MACD 12/26/9"])
    fig.add_trace(go.Scatter(x=c.index, y=c, line=dict(color=C.TEXT, width=1.4), name=t), 1, 1)
    fig.add_trace(go.Scatter(x=c.index, y=c.rolling(50).mean(), line=dict(color=C.AMBER, width=1.2), name="50-day"), 1, 1)
    fig.add_trace(go.Scatter(x=c.index, y=c.rolling(200, min_periods=120).mean(), line=dict(color=C.COPPER, width=1.2),
                             name="200-day"), 1, 1)
    fig.add_trace(go.Scatter(x=k.index, y=k["kst"], line=dict(color=C.AMBER, width=1.4), name="KST"), 2, 1)
    fig.add_trace(go.Scatter(x=k.index, y=k["signal"], line=dict(color=C.GREY, width=1.2, dash="dot"), name="signal"), 2, 1)
    fig.add_trace(go.Scatter(x=r.index, y=r, line=dict(color="#7fb3e0", width=1.4), name="RSI"), 3, 1)
    for y in (30, 70):
        fig.add_hline(y=y, line_dash="dot", line_color=C.GREY, row=3, col=1)
    fig.add_trace(go.Bar(x=m.index, y=m["hist"], marker_color=np.where(m["hist"] >= 0, C.LONG, C.SHORT), name="MACD hist"), 4, 1)
    fig.add_trace(go.Scatter(x=m.index, y=m["macd"], line=dict(color=C.AMBER, width=1.2), name="MACD"), 4, 1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_annotations(font_color=C.AMBER, font_size=12, x=0, xanchor="left")
    st.plotly_chart(ui.style_fig(fig, 800), width="stretch")
    st.caption("KST (Pring): rates of change over 10, 15, 20 and 30 days, smoothed and weighted 1 to 4. Crosses of its "
               "signal line mark momentum turns; they work best in the direction of the 200-day.")

# ── Intermarket ──────────────────────────────────────────────────────────────
with tabs[2]:
    mt = MK.murphy(closes)
    st.markdown("**Murphy's four markets.** Bonds usually turn before stocks, commodities move against bonds, and the "
                "dollar moves against commodities. The correlation columns show whether those links hold today.")
    view = mt.copy()
    view["chg_3m"] *= 100
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"chg_3m": st.column_config.NumberColumn("3-month", format="%+.1f%%"),
                                "corr_with_stocks": st.column_config.NumberColumn("63-day corr with SPY", format="%+.2f"),
                                "usual_corr": st.column_config.NumberColumn("usual (median)", format="%+.2f")})
    a, b = st.columns(2)
    four = closes[["SPY", "TLT", "DBC", "UUP"]].dropna().tail(260)
    fig = go.Figure()
    for t, col in zip(four.columns, [C.TEXT, "#7fb3e0", C.AMBER, C.LONG]):
        fig.add_trace(go.Scatter(x=four.index, y=100 * four[t] / four[t].iloc[0], line=dict(color=col, width=1.5), name=t))
    fig.update_yaxes(title="rebased to 100")
    lr = np.log(closes).diff()
    fig2 = go.Figure()
    for t, col in zip(["TLT", "DBC", "UUP"], ["#7fb3e0", C.AMBER, C.LONG]):
        fig2.add_trace(go.Scatter(x=lr.index, y=lr[t].rolling(63).corr(lr["SPY"]), line=dict(color=col, width=1.5), name=t))
    fig2.add_hline(y=0, line_color=C.GREY)
    fig2.update_yaxes(range=[-1, 1], title="63-day correlation with SPY")
    with a:
        st.plotly_chart(ui.style_fig(fig, 360), width="stretch")
    with b:
        st.plotly_chart(ui.style_fig(fig2, 360), width="stretch")
    st.caption("When the stock-bond correlation turns positive (bonds falling with stocks), bonds stop hedging: the "
               "2022 pattern. Murphy's rules of thumb assume the older, negative regime.")

# ── Business cycle ───────────────────────────────────────────────────────────
with tabs[3]:
    ps = MK.pring_stages(closes)
    now = ps["stage"].iloc[-1]
    since = ps.index[-1]
    for dt in ps.index[::-1]:
        if ps.at[dt, "stage"] != now:
            break
        since = dt
    arrow = lambda b: "▲ rising" if b else "▼ falling"  # noqa: E731
    card = (f"<div class='wr-card'><div class='k'>Pring stage · since {since.date()}</div>"
            f"<div style='font-family:Orbitron,sans-serif;font-size:42px;color:{C.AMBER}'>{html.escape(now)}</div>"
            f"<div class='v'>{html.escape(MK.PRING_NOTES[now])}</div>"
            f"<div class='v' style='font-family:Fira Code,monospace'>bonds {arrow(ps['bonds_up'].iloc[-1])} · "
            f"stocks {arrow(ps['stocks_up'].iloc[-1])} · commodities {arrow(ps['commodities_up'].iloc[-1])}</div></div>")
    table = pd.DataFrame([{"stage": k, "bonds": "▲" if b else "▼", "stocks": "▲" if st_ else "▼", "commodities": "▲" if c else "▼",
                           "playbook": MK.PRING_NOTES[k]} for (b, st_, c), k in MK.PRING.items()])
    a, b = st.columns([1, 2])
    with a:
        st.markdown(card, unsafe_allow_html=True)
    with b:
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"stage": st.column_config.TextColumn(width="small"),
                                    "bonds": st.column_config.TextColumn(width="small"),
                                    "stocks": st.column_config.TextColumn(width="small"),
                                    "commodities": st.column_config.TextColumn(width="small"),
                                    "playbook": st.column_config.TextColumn(width="large")})
    order = ["I", "II", "III", "IV", "V", "VI", "—"]
    cols = {"I": "#7fb3e0", "II": C.LONG, "III": "#9fd8a8", "IV": C.AMBER, "V": C.COPPER, "VI": C.SHORT, "—": C.GREY}
    fig = go.Figure()
    for k in order:
        m = ps["stage"] == k
        if m.any():
            fig.add_trace(go.Scatter(x=ps.index[m], y=[order.index(k)] * int(m.sum()), mode="markers",
                                     marker=dict(color=cols[k], size=7, symbol="square"), name=f"Stage {k}"))
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=[f"Stage {k}" for k in order], autorange="reversed")
    st.plotly_chart(ui.style_fig(fig, 320), width="stretch")
    st.caption("Each asset is 'rising' when above its 200-day average (a daily stand-in for Pring's smoothed trends). "
               "TLT for bonds, SPY for stocks, DBC for commodities.")

# ── Relative strength ────────────────────────────────────────────────────────
with tabs[4]:
    groups = {"Sectors": list(MK.SECTORS), "Style": list(MK.STYLE), "Cross-asset": [t for t in MK.CROSS if t != "VIXY"],
              "Leadership legs": MK.PAIR_LEGS, "Indices": [t for t in MK.INDICES if t != "SPY"]}
    g = st.radio("Group", list(groups), horizontal=True)
    tick = [t for t in groups[g] if t in closes]
    rr = MK.rrg(closes[tick + ["SPY"]])
    fig = go.Figure()
    fig.add_hline(y=100, line_color=C.GREY)
    fig.add_vline(x=100, line_color=C.GREY)
    palette = ["#f5a524", "#57c4a6", "#ef7d62", "#7fb3e0", "#a98ad6", "#c8733a", "#e0a374", "#9a96a0", "#ffd27a", "#6fbf73",
               "#d4573f", "#b0c4de", "#e8a0bf", "#8fd3c7"]
    for i, (t, gg) in enumerate(rr.groupby("ticker", sort=False)):
        col = palette[i % len(palette)]
        fig.add_trace(go.Scatter(x=gg["ratio"], y=gg["momentum"], mode="lines+markers", line=dict(color=col, width=1.4),
                                 marker=dict(size=[4] * (len(gg) - 1) + [10], color=col), name=t))
        fig.add_annotation(x=gg["ratio"].iloc[-1], y=gg["momentum"].iloc[-1], text=t, showarrow=False,
                           font=dict(color=col, size=11), yshift=12)
    fig.update_xaxes(title="RS-Ratio")
    fig.update_yaxes(title="RS-Momentum")
    fig.update_layout(showlegend=False)
    a, b = st.columns([3, 2])
    with a:
        st.plotly_chart(ui.style_fig(fig, 520), width="stretch")
    with b:
        pick = st.selectbox("Ratio line vs SPY", tick)
        ratio = (closes[pick] / closes["SPY"]).dropna().tail(260)
        f2 = go.Figure(go.Scatter(x=ratio.index, y=ratio / ratio.iloc[0] * 100, line=dict(color=C.AMBER, width=1.6)))
        f2.add_trace(go.Scatter(x=ratio.index, y=(ratio / ratio.iloc[0] * 100).rolling(50).mean(),
                                line=dict(color=C.GREY, dash="dot")))
        f2.update_layout(showlegend=False)
        st.plotly_chart(ui.style_fig(f2, 300), width="stretch")
        q = rr[rr["step"] == rr["step"].max()][["ticker", "quadrant", "ratio", "momentum"]].sort_values("ratio", ascending=False)
        st.dataframe(q.round(1), hide_index=True, width="stretch")

# ── Seasonality ──────────────────────────────────────────────────────────────
with tabs[5]:
    se = MK.seasonality(closes["SPY"])
    bm = se["by_month"]
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = go.Figure(go.Bar(x=names, y=100 * bm["avg_return"], marker_color=[C.LONG if v >= 0 else C.SHORT for v in bm["avg_return"]],
                           text=[f"n={int(n)}" if pd.notna(n) else "" for n in bm["years"]], textposition="outside"))
    fig.update_yaxes(title="average SPY return in the month (%)")
    a, b = st.columns([3, 2])
    with a:
        st.plotly_chart(ui.style_fig(fig, 360), width="stretch")
    with b:
        ui.kpi_row([("Turn of month", f"{1e4 * se['tom_avg']:+.1f} bp/day", f"{se['tom_days']} days"),
                    ("Other days", f"{1e4 * se['rest_avg']:+.1f} bp/day", f"{se['rest_days']} days")])
    st.warning(f"Only {se['months']} months of history are loaded, so each month above rests on one or two years. "
               "Treat it as a check against the long-run studies, not as evidence: Bouman and Jacobsen (2002) found "
               "November to April beat May to October in 36 of 37 markets; Lakonishok and Smidt (1988) found returns over "
               "the last and first three days of each month well above other days in 90 years of Dow data.")

# ── Evidence ─────────────────────────────────────────────────────────────────
with tabs[6]:
    st.markdown("Which parts of the CMT curriculum earn a place here, and on what evidence. "
                "**Live** = on these pages; **Context** = shown but not scored; **Later** = needs our own test first; "
                "**Skip** = no testable edge.")
    st.dataframe(MK.CMT_EVIDENCE, hide_index=True, width="stretch", height=470)
