"""Builds everything the dashboard needs: universe screen, panel, features, regimes.

Data source (WR2_DATA):
    auto     (default) Massive when MASSIVE_API_KEY is set, otherwise the synthetic demo market
    massive  Massive only (falls back to demo with a notice if the pull fails)
    demo     synthetic market, no key needed

The universe comes from the parameters in universe.toml (or the Universe page), not from a CSV.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from . import regimes, scaling
from .data import demo, quality
from .features import build_features
from .labels import forward_log_return
from .universe import ScreenResult, UniverseParams, build_demo, build_massive, load_params


@dataclass
class State:
    panel: pd.DataFrame
    market: pd.DataFrame
    feat: pd.DataFrame
    regime: pd.DataFrame
    scaling: pd.DataFrame
    quality: pd.DataFrame
    mode: str
    universe: ScreenResult | None = None
    notice: str = ""
    params: UniverseParams = field(default_factory=UniverseParams)
    etfs: pd.DataFrame = field(default_factory=pd.DataFrame)       # market-view ETF bars (same pull)
    breadth: pd.DataFrame = field(default_factory=pd.DataFrame)    # whole-market daily breadth
    monitor: pd.DataFrame = field(default_factory=pd.DataFrame)    # Stockbee Market Monitor (whole market)


def data_mode() -> str:
    from .data.massive import api_key

    mode = os.environ.get("WR2_DATA", "auto").lower()
    if mode == "auto":
        return "massive" if api_key() else "demo"
    return mode


def load(params: UniverseParams | None = None, n_tickers: int = 120, n_days: int = 600,
         progress: Callable[[str, int, int], None] | None = None) -> State:
    params = params or load_params()
    mode, notice = data_mode(), ""
    res = None
    if mode == "massive":
        try:
            res, panel, spy = build_massive(params, progress=progress)
            market = spy[["date", "ticker", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
            if len(market) < 60:
                raise RuntimeError("too little SPY history for the regime model")
        except Exception as e:  # noqa: BLE001  (show the reason, keep the dashboard up)
            notice = f"Massive pull failed ({type(e).__name__}: {str(e)[:160]}). Showing the demo market instead."
            mode, res = "demo", None
    if mode != "massive":
        res, full, market = build_demo(params, n_tickers=n_tickers, n_days=n_days)
        panel = full[full["ticker"].isin(set(res.tickers()))].reset_index(drop=True)
        market = demo.make_market(n_days=n_days)
        mode = "demo"
    tape = res.tape
    for col in ("sector", "industry"):
        if col not in panel:
            panel[col] = "Unknown"
        panel[col] = panel[col].fillna("Unknown")
    feat = build_features(panel)
    feat["fwd_5"] = forward_log_return(feat, 5)
    reg = regimes.run(market)
    return State(panel=panel, market=market, feat=feat, regime=reg, scaling=scaling.diagnose(panel),
                 quality=quality.run_all(panel), mode=mode, universe=res, notice=notice, params=params,
                 etfs=tape.etfs if tape else pd.DataFrame(), breadth=tape.breadth if tape else pd.DataFrame(),
                 monitor=tape.monitor if tape else pd.DataFrame())
