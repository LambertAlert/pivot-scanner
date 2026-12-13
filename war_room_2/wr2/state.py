"""Builds everything the dashboard needs from one panel.

Demo mode (default) uses wr2.data.demo. Set WR2_DATA=massive with MASSIVE_API_KEY to
switch once the loader is wired. Pages call load() through st.cache_data so this
runs once per session.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd

from . import regimes, scaling
from .data import demo, quality
from .features import build_features
from .labels import forward_log_return


@dataclass
class State:
    panel: pd.DataFrame
    market: pd.DataFrame
    feat: pd.DataFrame
    regime: pd.DataFrame
    scaling: pd.DataFrame
    quality: pd.DataFrame
    mode: str


def load(n_tickers: int = 120, n_days: int = 600) -> State:
    mode = os.environ.get("WR2_DATA", "demo")
    if mode == "massive":
        raise NotImplementedError("Massive mode needs wr2.data.massive.load_daily_panel wired; run in demo mode")
    panel = demo.make_panel(n_tickers=n_tickers, n_days=n_days)
    market = demo.make_market(n_days=n_days)
    feat = build_features(panel)
    feat["fwd_5"] = forward_log_return(feat, 5)
    reg = regimes.run(market)
    return State(panel=panel, market=market, feat=feat, regime=reg, scaling=scaling.diagnose(panel),
                 quality=quality.run_all(panel), mode=mode)
