"""Labels for supervised learning (study guide Part VI).

forward_log_return   regression target for the ranker
triple_barrier       +upper before -lower within a horizon (Lopez de Prado 2018, ch. 3)
uniqueness_weights   down-weight overlapping labels (Lopez de Prado 2018, ch. 4)

Labels look forward by construction. Never use them as features; validation
purges and embargoes around each test fold (see validation.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_log_return(panel: pd.DataFrame, h: int = 5) -> pd.Series:
    lc = np.log(panel["close"])
    return lc.groupby(panel["ticker"]).shift(-h) - lc


def triple_barrier(panel: pd.DataFrame, upper: float = 0.20, lower: float = 0.07, horizon: int = 60) -> pd.DataFrame:
    """For each row: +1 if high reaches entry*(1+upper) before low reaches entry*(1-lower),
    -1 if the stop is hit first (or both on the same day, conservatively), 0 at the time barrier.

    Returns label, t_end (sessions until the first touch or horizon) and ret (log return at exit).
    """
    label = np.full(len(panel), np.nan)
    t_end = np.full(len(panel), np.nan)
    ret = np.full(len(panel), np.nan)
    for _, g in panel.groupby("ticker", sort=False):
        idx = g.index.to_numpy()
        c, hi, lo = g["close"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy()
        n = len(c)
        for i in range(n - 1):
            up, dn = c[i] * (1 + upper), c[i] * (1 - lower)
            end = min(i + horizon, n - 1)
            if i + horizon > n - 1:
                continue  # incomplete window: leave unlabelled
            lab, k_hit, px = 0, end, c[end]
            for k in range(i + 1, end + 1):
                hit_dn, hit_up = lo[k] <= dn, hi[k] >= up
                if hit_dn:
                    lab, k_hit, px = -1, k, dn
                    break
                if hit_up:
                    lab, k_hit, px = 1, k, up
                    break
            label[idx[i]], t_end[idx[i]], ret[idx[i]] = lab, k_hit - i, np.log(px / c[i])
    return pd.DataFrame({"label": label, "t_end": t_end, "ret": ret}, index=panel.index)


def uniqueness_weights(t_end: pd.Series, panel: pd.DataFrame) -> pd.Series:
    """Average uniqueness of each label: mean over its life of 1 / (number of live labels) per ticker."""
    parts = []
    for _, g in panel.groupby("ticker", sort=False):
        te = t_end.loc[g.index].to_numpy()
        n = len(te)
        conc = np.zeros(n + 1)
        for i, d in enumerate(te):
            if not np.isnan(d):
                conc[i:i + int(d) + 1] += 1
        out = []
        for i, d in enumerate(te):
            if np.isnan(d):
                out.append(np.nan)
                continue
            span = conc[i:i + int(d) + 1]
            out.append(float(np.mean(1.0 / span[span > 0])))
        parts.append(pd.Series(out, index=g.index))
    return pd.concat(parts).reindex(panel.index) if parts else pd.Series(np.nan, index=panel.index)
