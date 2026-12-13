"""Growth-type and scaling diagnostics (study guide Part I, "Scaling diagnostics").

Questions these answer for one price series:
  * Is the trend linear, exponential, super-exponential or flattening (logistic)?
  * Does volatility scale with sqrt(T) (random walk), faster (trending) or slower (mean reverting)?
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def hurst_rs(x: np.ndarray, min_n: int = 8) -> float:
    """Hurst exponent by rescaled range on log returns. 0.5 random walk, >0.5 trending, <0.5 reverting."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 4 * min_n:
        return np.nan
    sizes = np.unique(np.floor(np.logspace(np.log10(min_n), np.log10(len(x) // 2), 8)).astype(int))
    rs = []
    for n in sizes:
        chunks = len(x) // n
        vals = []
        for i in range(chunks):
            w = x[i * n:(i + 1) * n]
            z = np.cumsum(w - w.mean())
            s = w.std(ddof=1)
            if s > 0:
                vals.append((z.max() - z.min()) / s)
        rs.append(np.mean(vals) if vals else np.nan)
    rs = np.asarray(rs)
    ok = rs > 0
    return float(np.polyfit(np.log(sizes[ok]), np.log(rs[ok]), 1)[0])


def variance_ratio(log_prices: np.ndarray, q: int = 5) -> float:
    """Lo-MacKinlay variance ratio VR(q). 1 random walk, >1 trending, <1 mean reverting."""
    lp = np.asarray(log_prices, dtype=float)
    r1 = np.diff(lp)
    rq = lp[q:] - lp[:-q]
    v1 = r1.var(ddof=1)
    return float(rq.var(ddof=1) / (q * v1)) if v1 > 0 else np.nan


def vol_scaling_exponent(log_prices: np.ndarray, horizons=(1, 2, 5, 10, 20)) -> float:
    """Slope of log std(h-day return) against log h. 0.5 is sqrt(T) scaling."""
    lp = np.asarray(log_prices, dtype=float)
    sd = [np.std(lp[h:] - lp[:-h], ddof=1) for h in horizons]
    return float(np.polyfit(np.log(horizons), np.log(sd), 1)[0])


def growth_fit(prices: np.ndarray, min_gain: float = 0.5) -> dict:
    """Compare linear, exponential and super-exponential fits.

    Fits P ~ a + b t (linear), ln P ~ a + b t (exponential) and ln P ~ a + b t + c t^2 (curvature).
    Classification. A quadratic term "matters" when it cuts the residual variance of the straight-line
    fit by at least `min_gain` (t-stats overstate significance because residuals are autocorrelated).
      * convex in ln P                       -> SUPER_EXPONENTIAL (growth rate itself is rising)
      * concave in ln P and concave in P     -> LOGISTIC (flattening toward a ceiling)
      * concave in ln P but straight in P    -> LINEAR (constant dollar gains)
      * otherwise the better of the linear and exponential fits; falling series -> DECAYING
    """
    p = np.asarray(prices, dtype=float)
    t = np.arange(len(p), dtype=float)
    lp = np.log(p)

    def r2(y, yhat):
        return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    lin = np.polyval(np.polyfit(t, p, 1), t)
    exp = np.exp(np.polyval(np.polyfit(t, lp, 1), t))
    ts = t / len(t)
    X = np.column_stack([np.ones_like(ts), ts, ts ** 2])
    beta, *_ = np.linalg.lstsq(X, lp, rcond=None)
    ssr_quad = ((lp - X @ beta) ** 2).sum()
    b1 = np.polyfit(t, lp, 1)
    ssr_exp = ((lp - np.polyval(b1, t)) ** 2).sum()
    gain = 1 - ssr_quad / ssr_exp if ssr_exp > 0 else 0.0
    out = {"r2_linear": r2(p, lin), "r2_exponential": r2(p, exp), "curvature": beta[2], "curv_gain": gain,
           "slope_ann": b1[0] * 252}
    lvl = np.column_stack([np.ones_like(ts), ts, ts ** 2])
    beta_l, *_ = np.linalg.lstsq(lvl, p, rcond=None)
    ssr_lvl_quad = ((p - lvl @ beta_l) ** 2).sum()
    ssr_lvl_lin = ((p - lin) ** 2).sum()
    gain_lvl = 1 - ssr_lvl_quad / ssr_lvl_lin if ssr_lvl_lin > 0 else 0.0
    out["curv_gain_level"] = gain_lvl
    rising = lp[-1] > lp[0]
    if gain >= min_gain and beta[2] > 0 and rising:
        out["growth"] = "SUPER_EXPONENTIAL"
    elif gain >= min_gain and beta[2] < 0 and rising:
        out["growth"] = "LOGISTIC" if gain_lvl >= min_gain and beta_l[2] < 0 else "LINEAR"
    elif not rising and out["r2_exponential"] > 0.5:
        out["growth"] = "DECAYING"
    elif out["r2_exponential"] >= out["r2_linear"]:
        out["growth"] = "EXPONENTIAL"
    else:
        out["growth"] = "LINEAR"
    return out


def efficiency_ratio(prices: np.ndarray, n: int = 20) -> float:
    """Kaufman efficiency ratio: net move over path length, 0 (noise) to 1 (straight line)."""
    p = np.asarray(prices[-(n + 1):], dtype=float)
    path = np.abs(np.diff(p)).sum()
    return float(abs(p[-1] - p[0]) / path) if path > 0 else 0.0


def diagnose(panel: pd.DataFrame, window: int = 120) -> pd.DataFrame:
    """One row per ticker with the scaling diagnostics over the last `window` sessions."""
    rows = []
    for t, g in panel.groupby("ticker", sort=False):
        c = g["close"].to_numpy()[-window:]
        if len(c) < window:
            continue
        lp = np.log(c)
        fit = growth_fit(c)
        rows.append({"ticker": t, "hurst": hurst_rs(np.diff(lp)), "vr_5": variance_ratio(lp, 5),
                     "vol_scaling": vol_scaling_exponent(lp), "efficiency": efficiency_ratio(c),
                     **fit})
    return pd.DataFrame(rows)
