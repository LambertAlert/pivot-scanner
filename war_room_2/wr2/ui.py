"""Streamlit helpers: theme, cached state, KPI tiles, plotly styling.

House rule: never build HTML with f-strings inside a `with col:` block. Build the
string first (these helpers return strings), then render it in the column.
"""

from __future__ import annotations

import html
import json
import os

import plotly.graph_objects as go
import streamlit as st

from . import config as C
from . import state
from .universe import UniverseParams, load_params

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Fira+Code:wght@400;500&family=Inter:wght@400;500;600&display=swap');
.stApp { background: #09090e; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Orbitron', sans-serif !important; letter-spacing: 0.04em; color: #f5a524 !important; }
h1 { font-size: 1.6rem !important; } h2 { font-size: 1.15rem !important; } h3 { font-size: 0.95rem !important; }
code, .mono { font-family: 'Fira Code', monospace; }
.wr-kpi { background: #111118; border: 1px solid #24242e; border-radius: 8px; padding: 10px 14px; min-height: 92px; }
.wr-kpi .lbl { color: #9a96a0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; }
.wr-kpi .val { color: #e8e6e3; font-family: 'Fira Code', monospace; font-size: 20px; margin-top: 2px;
                white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.wr-kpi .sub { color: #9a96a0; font-size: 11px; margin-top: 2px; }
.wr-pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 11px; font-weight: 600;
           letter-spacing: 0.06em; margin-right: 6px; }
.wr-card { background: #111118; border: 1px solid #24242e; border-radius: 8px; padding: 12px 16px; margin-bottom: 8px; }
.wr-card .k { color: #9a96a0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; }
.wr-card .v { color: #e8e6e3; font-size: 13px; margin-bottom: 6px; }
.wr-demo { color: #c8733a; font-size: 11px; letter-spacing: 0.08em; }
section[data-testid="stSidebar"] { background: #0d0d14; border-right: 1px solid #24242e; }
</style>
"""


def _secrets_to_env() -> None:
    """On Streamlit Cloud the key lives in st.secrets; the data layer reads the environment."""
    try:
        for k in ("MASSIVE_API_KEY", "WR2_DATA"):
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:  # noqa: BLE001  (no secrets file locally)
        pass


def current_params() -> UniverseParams:
    d = st.session_state.get("universe_params")
    return UniverseParams.from_dict(d) if d else load_params()


def setup_page(title: str, subtitle: str = "") -> state.State:
    st.set_page_config(page_title=f"War Room 2.0 · {title}", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    _secrets_to_env()
    s = get_state(json.dumps(current_params().to_dict(), sort_keys=True))
    u = s.universe
    src = f"{s.mode.upper()} DATA" + (f" · {len(u.universe):,} NAMES AS OF {u.asof}" if u is not None else "")
    head = f"<div class='wr-demo'>WAR ROOM 2.0 · {html.escape(src)}</div>"
    st.markdown(head, unsafe_allow_html=True)
    if s.notice:
        st.warning(s.notice)
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    return s


@st.cache_resource(show_spinner="Screening the universe and building features (the first Massive pull takes a few minutes)…",
                   max_entries=4)
def get_state(params_json: str) -> state.State:
    return state.load(UniverseParams.from_dict(json.loads(params_json)))


def kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f"<div class='sub'>{html.escape(sub)}</div>" if sub else ""
    return (f"<div class='wr-kpi'><div class='lbl'>{html.escape(label)}</div>"
            f"<div class='val'>{html.escape(value)}</div>{sub_html}</div>")


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    blocks = [kpi(*it) for it in items]
    cols = st.columns(len(blocks))
    for col, block in zip(cols, blocks):
        col.markdown(block, unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return (f"<span class='wr-pill' style='background:{color}22;color:{color};border:1px solid {color}66'>"
            f"{html.escape(text)}</span>")


def card(pairs: list[tuple[str, str]]) -> str:
    body = "".join(f"<div class='k'>{html.escape(k)}</div><div class='v'>{html.escape(v)}</div>" for k, v in pairs)
    return f"<div class='wr-card'>{body}</div>"


def regime_picker(s: state.State, key: str = "regime") -> str:
    """Sidebar regime selector, defaulting to the model's current label. Shared across pages."""
    current = s.regime["regime"].iloc[-1]
    if key not in st.session_state:
        st.session_state[key] = current
    labels = {r: C.PLAYBOOK[r]["label"] for r in C.REGIMES}
    st.sidebar.markdown("### Regime")
    choice = st.sidebar.radio("What-if regime", C.REGIMES, format_func=lambda r: labels[r], key=key)
    st.sidebar.caption(f"Model says: {labels[current]}")
    return choice


def style_fig(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=C.PANEL, plot_bgcolor=C.PANEL,
        font=dict(family="Inter, sans-serif", color=C.TEXT, size=12), legend=dict(orientation="h", y=1.08, x=0),
        xaxis=dict(gridcolor=C.BORDER, zerolinecolor=C.BORDER), yaxis=dict(gridcolor=C.BORDER, zerolinecolor=C.BORDER),
    )
    return fig


def page_link(page: str, label: str) -> None:
    """st.page_link that degrades to a hint when the page is run on its own (tests, or `streamlit run pages/x.py`)."""
    try:
        st.page_link(page, label=label)
    except Exception:  # noqa: BLE001  (StreamlitPageNotFoundError outside the multipage app)
        st.caption(label.replace("Open ", "See the ").rstrip(" →") + " page.")
