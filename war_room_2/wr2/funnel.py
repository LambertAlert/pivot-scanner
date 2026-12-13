"""The funnel: universe -> tradeable -> trend -> setup -> regime-allowed -> plan.

Mirrors the home page of the War Room 2.0 mockup. Every stage keeps a count so the
dashboard can draw the funnel, and every surviving row carries the reason it passed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GRADES, PLAYBOOK

GRADE_R = {"SINGLE": 1.5, "DOUBLE": 2.5, "TRIPLE": 4.0, "HOME_RUN": 6.0}


def classify_setups(last: pd.DataFrame) -> pd.Series:
    """Setup family for each ticker's latest row (first match wins)."""
    conds = [
        (last["ep_tier"] > 0) | (last["days_since_ep"] <= 5),
        (last["pivot_dist"] > -0.03) & (last["trend_template"] >= 6) & (last["vcp_ratio"] < 1.0),
        (last["trend_template"] >= 6) & (np.abs(last["dist_ema21"]) < 0.03),
        (last["above_50"] == 1) & (last["was_below_50"] == 1),
        (last["weinstein_stage"] == 4) & (last["dist_ema21"] > -0.01) & (last["ibs"] < 0.4),
        (last["weinstein_stage"] == 4) & (last["pivot_dist"] < -0.15),
        (last["rsi2"] < 10) | (last["ibs"] < 0.15),
        (last["rsi2"] > 90) & (last["weinstein_stage"] == 3),
    ]
    names = ["EP", "Breakout", "Pullback", "50-day reclaim", "Failed bounce", "Breakdown", "Mean reversion",
             "Range short"]
    return pd.Series(np.select(conds, names, default="None"), index=last.index)


SHORT_SETUPS = {"Failed bounce", "Breakdown", "Range short"}


MEAN_REVERSION = {"Mean reversion"}


def conviction(last: pd.DataFrame) -> pd.Series:
    """0 to 10 points, the War Room conviction ladder adapted to the new features.

    Trend longs score strength; shorts score the mirror image; mean-reversion longs score
    how stretched the dip is inside a still-healthy trend.
    """
    i = lambda b: b.astype(int)  # noqa: E731
    long_pts = (i(last["trend_template"] >= 6) + i(last["trend_template"] == 8) + i(last["ibd_rs"] >= 80)
                + i(last["ibd_rs"] >= 90) + i(last["rvol_50"] >= 1.5) + i(last["ud_vol_50"] >= 1.2)
                + i(last["vcp_ratio"] < 0.8) + i(last["alpha_101"] > 0.4) + last["ep_tier"].clip(0, 2).astype(int))
    short_pts = (i(last["trend_template"] <= 2) + i(last["trend_template"] == 0) + i(last["ibd_rs"] <= 20)
                 + i(last["ibd_rs"] <= 10) + i(last["rvol_50"] >= 1.3) + i(last["ud_vol_50"] <= 0.8)
                 + i(last["alpha_101"] < -0.4) + i(last["weinstein_stage"] == 4) + i(last["dist_ema21"] < 0))
    mr_pts = (i(last["rsi2"] < 10) + i(last["rsi2"] < 5) + i(last["ibs"] < 0.2) + i(last["ibs"] < 0.1)
              + i(last["z_20"] < -1.5) + i(last["z_20"] < -2.5) + i(last["trend_template"] >= 5)
              + i(last["ibd_rs"] >= 60) + i(last["rvol_50"] < 1.5))
    setup = last.get("setup", pd.Series("None", index=last.index))
    return pd.Series(np.where(setup.isin(SHORT_SETUPS), short_pts,
                              np.where(setup.isin(MEAN_REVERSION), mr_pts, long_pts)), index=last.index)


def grade_from_score(score: float) -> str:
    return "HOME_RUN" if score >= 8 else "TRIPLE" if score >= 6 else "DOUBLE" if score >= 4 else "SINGLE"


def cap_grade(grade: str, cap: str) -> str:
    return GRADES[min(GRADES.index(grade), GRADES.index(cap))]


def latest_rows(feat: pd.DataFrame) -> pd.DataFrame:
    f = feat.copy()
    g = f.groupby("ticker", sort=False)["close"]
    sma50 = g.transform(lambda s: s.rolling(50).mean())
    ema21 = g.transform(lambda s: s.ewm(span=21, adjust=False).mean())
    f["dist_ema21"] = np.log(f["close"] / ema21)
    f["above_50"] = (f["close"] > sma50).astype(int)
    f["was_below_50"] = f.groupby("ticker", sort=False)["above_50"].shift(1).eq(0).astype(int)
    f["atr"] = f["atr_pct"] * f["close"]
    f["low_5"] = f.groupby("ticker", sort=False)["low"].transform(lambda s: s.rolling(5).min())
    f["high_5"] = f.groupby("ticker", sort=False)["high"].transform(lambda s: s.rolling(5).max())
    return f.groupby("ticker", sort=False).tail(1).set_index("ticker")


def run(feat: pd.DataFrame, regime: str, equity: float = 100_000, risk_pct: float = 0.005,
        size_mult: float | None = None, min_dollar_vol: float = 2e7, min_price: float = 5.0):
    """Return (stages, board). stages: list of (name, count). board: one row per candidate."""
    spec = PLAYBOOK[regime]
    size_mult = spec["size"] if size_mult is None else size_mult
    last = latest_rows(feat)
    stages = [("Universe", len(last))]
    s = last[(last["close"] >= min_price) & (np.exp(last["dollar_vol_20"]) >= min_dollar_vol)]
    stages.append(("Liquid", len(s)))
    s = s.assign(setup=classify_setups(s))
    s = s[s["setup"] != "None"]
    stages.append(("Has a setup", len(s)))
    s = s[s["setup"].isin(spec["allowed"])]
    stages.append(("Regime allows", len(s)))
    s = s.assign(score=conviction(s))
    s = s[s["score"] >= 3]
    stages.append(("Conviction >= 3", len(s)))
    if s.empty:
        return stages, pd.DataFrame()
    short = s["setup"].isin(SHORT_SETUPS)
    s["side"] = np.where(short, "SHORT", "LONG")
    s["grade"] = [cap_grade(grade_from_score(x), spec["grade_cap"]) for x in s["score"]]
    s["entry"] = s["close"]
    long_stop = np.maximum(s["low_5"], s["close"] - 1.5 * s["atr"])
    long_stop = np.maximum(long_stop, s["close"] * 0.92)
    short_stop = np.minimum(s["high_5"], s["close"] + 1.5 * s["atr"])
    s["stop"] = np.where(short, short_stop, long_stop)
    risk = (s["entry"] - s["stop"]).abs().replace(0, np.nan)
    r_mult = s["grade"].map(GRADE_R)
    s["target"] = np.where(short, s["entry"] - r_mult * risk, s["entry"] + r_mult * risk)
    s["shares"] = np.floor(equity * risk_pct * size_mult / risk).fillna(0).astype(int)
    s["risk_pct_stop"] = risk / s["entry"]
    board = s.sort_values(["score", "ibd_rs"], ascending=False).reset_index()
    stages.append(("Trade plans", len(board)))
    cols = ["ticker", "sector", "setup", "side", "score", "grade", "close", "entry", "stop", "target", "shares",
            "risk_pct_stop", "ibd_rs", "trend_template", "rvol_50", "vcp_ratio", "alpha_101", "ep_tier"]
    return stages, board[cols]
