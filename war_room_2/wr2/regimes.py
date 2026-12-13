"""Regime detection and playbook sizing (study guide Part III).

Pipeline:
    detectors(market)  -> trend, drawdown, realized vol, breadth, vol-of-vol readings
    raw_scores(...)    -> a soft score per regime for each day
    classify(...)      -> hard label with hysteresis (a challenger must lead by a margin)
                          and a minimum dwell time (no flip-flopping)
    blended_size(...)  -> size multiplier = sum of regime odds x playbook size
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PLAYBOOK, REGIMES


def detectors(market: pd.DataFrame) -> pd.DataFrame:
    """Market-level readings, one row per date. Input: index bars with date and close."""
    m = market.sort_values("date").reset_index(drop=True)
    lc = np.log(m["close"])
    r = lc.diff()
    out = pd.DataFrame({"date": m["date"], "close": m["close"]})
    out["trend_50"] = lc - np.log(m["close"].rolling(50).mean())        # LOG distance to 50-day
    out["trend_200"] = lc - np.log(m["close"].rolling(200).mean())
    out["mom_20"] = lc.diff(20)
    out["drawdown"] = m["close"] / m["close"].cummax() - 1
    out["rv_20"] = r.rolling(20).std() * np.sqrt(252)
    out["rv_pct"] = out["rv_20"].rolling(252, min_periods=60).rank(pct=True)
    out["vol_of_vol"] = out["rv_20"].rolling(20).std() / out["rv_20"].rolling(60).mean()
    out["accel"] = lc.diff(10) - lc.diff(20) / 2                           # narrative acceleration analogue
    return out


def raw_scores(d: pd.DataFrame) -> pd.DataFrame:
    """Soft evidence for each regime from the detector readings (logistic squashes)."""
    def sq(x, k=1.0):
        return 1 / (1 + np.exp(-k * x))

    up = sq(d["trend_50"] * 40) * sq(d["trend_200"] * 20)
    calm = 1 - d["rv_pct"].fillna(0.5)
    dd = -d["drawdown"]
    s = pd.DataFrame(index=d.index)
    s["GOLDILOCKS"] = up * calm * sq(-(dd - 0.05) * 40)
    s["MELT_UP"] = up * sq((d["mom_20"] - 0.05) * 60) * sq((d["rv_pct"].fillna(0.5) - 0.3) * 6)
    s["CHOP"] = sq(-np.abs(d["trend_50"]) * 60 + 1.5) * sq(-(dd - 0.08) * 30)
    s["CORRECTION"] = sq((dd - 0.06) * 40) * sq(-(dd - 0.18) * 30) * sq(-d["trend_50"] * 40)
    s["CRISIS"] = sq((dd - 0.15) * 30) * sq((d["rv_pct"].fillna(0.5) - 0.85) * 15)
    s["REBOUND"] = sq((dd - 0.08) * 25) * sq(d["mom_20"] * 50) * sq(d["accel"] * 50)
    s = s.fillna(0) + 1e-6
    return s.div(s.sum(axis=1), axis=0)


def classify(odds: pd.DataFrame, margin: float = 0.10, min_dwell: int = 5) -> pd.Series:
    """Hard regime label with hysteresis and minimum dwell time."""
    labels = []
    cur, dwell = None, 0
    for _, row in odds.iterrows():
        top = row.idxmax()
        if cur is None:
            cur, dwell = top, 0
        elif top != cur and dwell >= min_dwell and row[top] - row[cur] >= margin:
            cur, dwell = top, 0
        else:
            dwell += 1
        labels.append(cur)
    return pd.Series(labels, index=odds.index, name="regime")


def blended_size(odds_row: pd.Series) -> float:
    """Size multiplier = sum over regimes of probability x playbook size."""
    return float(sum(odds_row.get(r, 0.0) * PLAYBOOK[r]["size"] for r in REGIMES))


def run(market: pd.DataFrame) -> pd.DataFrame:
    d = detectors(market)
    odds = raw_scores(d)
    d = pd.concat([d, odds.add_prefix("p_")], axis=1)
    d["regime"] = classify(odds)
    d["size_mult"] = odds.apply(blended_size, axis=1)
    return d


def transition_matrix(labels: pd.Series) -> pd.DataFrame:
    """Empirical day-to-day transition probabilities between regimes."""
    a, b = labels.iloc[:-1].to_numpy(), labels.iloc[1:].to_numpy()
    m = pd.crosstab(pd.Series(a, name="from"), pd.Series(b, name="to"), normalize="index")
    return m.reindex(index=REGIMES, columns=REGIMES).fillna(0.0)
