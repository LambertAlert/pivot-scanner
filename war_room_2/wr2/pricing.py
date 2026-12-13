"""Option pricing and volatility scaling (study guide Part IV).

Black-Scholes, Cox-Ross-Rubinstein and Leisen-Reimer binomial trees (European and
American), and a HAR-style volatility forecast. Reference values from the guide's
worked example, S=K=100, T=0.5, r=4%, sigma=30%: BS call 9.3904; CRR 25 steps 9.4727;
LR 101 steps 9.3904; American put (LR) about 7.585.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def black_scholes(S, K, T, r, sigma, call=True, q=0.0) -> float:
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if call:
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def _tree(S, K, T, r, n, u, d, p, call, american, q=0.0) -> float:
    dt = T / n
    disc = math.exp(-r * dt)
    j = np.arange(n + 1)
    prices = S * u ** (n - j) * d ** j
    vals = np.maximum(prices - K, 0) if call else np.maximum(K - prices, 0)
    for step in range(n - 1, -1, -1):
        vals = disc * (p * vals[:-1] + (1 - p) * vals[1:])
        if american:
            j = np.arange(step + 1)
            prices = S * u ** (step - j) * d ** j
            ex = prices - K if call else K - prices
            vals = np.maximum(vals, ex)
    return float(vals[0])


def crr(S, K, T, r, sigma, n=100, call=True, american=False, q=0.0) -> float:
    """Cox-Ross-Rubinstein: u = exp(sigma sqrt(dt)), log-symmetric tree."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    return _tree(S, K, T, r, n, u, d, p, call, american, q)


def _peizer_pratt(z: float, n: int) -> float:
    return 0.5 + math.copysign(1, z) * 0.5 * math.sqrt(
        1 - math.exp(-((z / (n + 1 / 3 + 0.1 / (n + 1))) ** 2) * (n + 1 / 6)))


def leisen_reimer(S, K, T, r, sigma, n=101, call=True, american=False, q=0.0) -> float:
    """Leisen-Reimer 1996: tree centred on the strike, converges smoothly at O(1/n^2). Use odd n."""
    if n % 2 == 0:
        n += 1
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    dt = T / n
    p = _peizer_pratt(d2, n)
    pbar = _peizer_pratt(d1, n)
    growth = math.exp((r - q) * dt)
    u = growth * pbar / p
    d = (growth - p * u) / (1 - p)
    return _tree(S, K, T, r, n, u, d, p, call, american, q)


def convergence_table(S=100, K=100, T=0.5, r=0.04, sigma=0.3, steps=(2, 5, 10, 25, 50, 100, 250, 500)) -> pd.DataFrame:
    bs = black_scholes(S, K, T, r, sigma)
    rows = []
    for n in steps:
        c = crr(S, K, T, r, sigma, n)
        lr = leisen_reimer(S, K, T, r, sigma, n if n % 2 else n + 1)
        rows.append({"steps": n, "crr": c, "crr_err": c - bs, "lr": lr, "lr_err": lr - bs})
    return pd.DataFrame(rows)


def sqrt_t_move(price: float, sigma_ann: float, days: int, hurst: float = 0.5) -> float:
    """Expected 1-sigma move over `days`, scaling with T^H (H = 0.5 is the sqrt(T) rule)."""
    return price * sigma_ann * (days / 252) ** hurst


def har_forecast(rv: pd.Series) -> float:
    """HAR-RV (Corsi 2009): next-day RV from daily, weekly and monthly averages, fit by OLS."""
    rv = rv.dropna()
    df = pd.DataFrame({"y": rv.shift(-1), "d": rv, "w": rv.rolling(5).mean(), "m": rv.rolling(22).mean()}).dropna()
    if len(df) < 50:
        return float(rv.iloc[-1])
    X = np.column_stack([np.ones(len(df)), df[["d", "w", "m"]].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)
    last = np.array([1, rv.iloc[-1], rv.iloc[-5:].mean(), rv.iloc[-22:].mean()])
    return float(last @ beta)


def vol_cone(log_close: pd.Series, windows=(10, 21, 42, 63, 126)) -> pd.DataFrame:
    r = log_close.diff()
    rows = []
    for w in windows:
        rv = r.rolling(w).std() * math.sqrt(252)
        rows.append({"window": w, "p10": rv.quantile(0.1), "p50": rv.quantile(0.5), "p90": rv.quantile(0.9),
                     "current": rv.iloc[-1]})
    return pd.DataFrame(rows)
