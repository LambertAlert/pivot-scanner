"""Signal and model validation (study guide Part I "quant pipeline" and Part VI).

information_coefficient   daily Spearman rank correlation of a signal with forward returns
ic_summary                mean IC, IC information ratio, Newey-West t-stat
ic_decay                  mean IC at several forward horizons (where the edge lives)
purged_walk_forward       expanding train / test splits with purge and embargo
benjamini_hochberg        false-discovery-rate q-values across many signals
deflated_sharpe           Bailey-Lopez de Prado deflated Sharpe ratio
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def information_coefficient(dates: pd.Series, signal: pd.Series, fwd: pd.Series, min_names: int = 10) -> pd.Series:
    df = pd.DataFrame({"date": dates, "s": signal, "f": fwd}).dropna()
    out = {}
    for d, g in df.groupby("date"):
        if len(g) >= min_names and g["s"].nunique() > 1:
            out[d] = stats.spearmanr(g["s"], g["f"]).statistic
    return pd.Series(out, dtype=float).sort_index()


def newey_west_t(x: pd.Series, lags: int | None = None) -> float:
    """t-stat of the mean with Newey-West (Bartlett) standard errors; handles overlapping returns."""
    x = pd.Series(x).dropna().to_numpy()
    n = len(x)
    if n < 5:
        return np.nan
    lags = lags if lags is not None else int(4 * (n / 100) ** (2 / 9))
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(s / n)) if s > 0 else np.nan


def ic_summary(ic: pd.Series, horizon: int = 1) -> dict:
    ic = ic.dropna()
    return {"mean_ic": ic.mean(), "ic_ir": ic.mean() / ic.std() if ic.std() > 0 else np.nan,
            "nw_t": newey_west_t(ic, lags=max(horizon, 1)), "hit_rate": (ic > 0).mean(), "days": len(ic)}


def ic_decay(panel: pd.DataFrame, signal: pd.Series, horizons=(1, 2, 5, 10, 21)) -> pd.DataFrame:
    lc = np.log(panel["close"])
    rows = []
    for h in horizons:
        fwd = lc.groupby(panel["ticker"]).shift(-h) - lc
        ic = information_coefficient(panel["date"], signal, fwd)
        rows.append({"horizon": h, **ic_summary(ic, h)})
    return pd.DataFrame(rows)


def purged_walk_forward(dates: pd.Series, n_folds: int = 5, label_horizon: int = 5, embargo: int = 5,
                        min_train: int = 120):
    """Yield (train_mask, test_mask) over unique dates.

    Train on everything before the test block, minus the last `label_horizon` dates
    (purge: their labels overlap the test block) ; skip `embargo` dates after the test block
    (only matters for later folds in a combinatorial setup; kept for parity).
    """
    u = np.sort(pd.Series(dates).unique())
    n = len(u)
    test_len = (n - min_train) // n_folds
    for k in range(n_folds):
        t0 = min_train + k * test_len
        t1 = n if k == n_folds - 1 else t0 + test_len
        train_dates = u[: max(t0 - label_horizon, 0)]
        test_dates = u[t0 + embargo if k > 0 else t0: t1]
        yield (pd.Series(dates).isin(train_dates).to_numpy(), pd.Series(dates).isin(test_dates).to_numpy())


def benjamini_hochberg(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, var_trials: float, skew: float = 0.0,
                    kurt: float = 3.0) -> float:
    """Probability the true Sharpe exceeds the best of n_trials under the null (per-period SR inputs)."""
    emc = 0.5772156649
    z = stats.norm.ppf
    sr0 = math.sqrt(var_trials) * ((1 - emc) * z(1 - 1 / n_trials) + emc * z(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / denom))
