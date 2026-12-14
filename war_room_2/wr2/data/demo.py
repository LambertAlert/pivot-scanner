"""Synthetic OHLCV panel so the app and tests run with no API key.

The panel is long format: one row per (date, ticker), the same schema the
Massive loader returns. Tickers are fictional. Prices follow a geometric random
walk with ticker-specific drift and volatility, occasional earnings-style gaps
and volume spikes, and a shared market factor with a calm, a stressed and a
recovery stretch so the regime detectors have something to find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["Semis", "Software", "Industrials", "Health", "Energy", "Consumer", "Financials", "Materials"]
_SYL = ["KR", "HEL", "VAN", "DRI", "NOV", "QUB", "ORB", "MER", "TAL", "GRI", "ZEN", "ARC", "SLA", "FAD", "LUM", "PYR",
        "VEX", "OST", "CAL", "BRY", "NEX", "TOR", "AXI", "SOL"]
_END = ["X", "O", "TR", "FT", "Q", "BX", "TL", "DN", "OR", "DL", "Q", "LT", "KE", "ER", "IX", "A"]


def demo_tickers(n: int) -> list[str]:
    """Deterministic fictional tickers, unique, 3 to 5 letters (works for any n up to ~13,000)."""
    import itertools

    out: list[str] = []
    seen: set[str] = set()
    for i in range(len(_SYL) * len(_END)):
        if len(out) >= n:
            return out
        t = (_SYL[i % len(_SYL)] + _END[(i // len(_SYL) + i) % len(_END)])[:5]
        if t not in seen:
            seen.add(t)
            out.append(t)
    for combo in itertools.product("BCDFGHJKLMNPRSTVWZ", "AEIOUY", "BCDFGKLMNPRSTVXZ", "AEIOQXZ"):
        if len(out) >= n:
            break
        t = "".join(combo)
        if t not in seen:
            seen.add(t)
            out.append(t)
    if len(out) < n:
        raise ValueError(f"demo_tickers supports up to {len(out)} names")
    return out


def make_market(n_days: int = 600, seed: int = 11, end: str = "2026-12-11") -> pd.DataFrame:
    """Index bars (SPY stand-in) with regime-like stretches."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=n_days)
    drift = np.full(n_days, 0.0006)
    vol = np.full(n_days, 0.009)
    # correction, crisis, rebound, chop, then goldilocks
    a = int(n_days * 0.30)
    drift[a:a + 40], vol[a:a + 40] = -0.0025, 0.016
    drift[a + 40:a + 55], vol[a + 40:a + 55] = -0.009, 0.032
    drift[a + 55:a + 80], vol[a + 55:a + 80] = 0.006, 0.020
    drift[a + 80:a + 140], vol[a + 80:a + 140] = 0.0, 0.010
    r = drift + vol * rng.standard_normal(n_days)
    close = 450 * np.exp(np.cumsum(r))
    open_ = close * np.exp(-r * 0.3 + 0.002 * rng.standard_normal(n_days))
    rng_hl = np.abs(vol * rng.standard_normal(n_days)) + vol * 0.6
    high = np.maximum(open_, close) * np.exp(rng_hl * 0.5)
    low = np.minimum(open_, close) * np.exp(-rng_hl * 0.5)
    volume = 8e7 * np.exp(0.3 * rng.standard_normal(n_days)) * (1 + 20 * vol)
    return pd.DataFrame({"date": dates, "ticker": "SPY", "open": open_, "high": high, "low": low,
                         "close": close, "volume": volume, "market_ret": r})


def make_panel(n_tickers: int = 120, n_days: int = 600, seed: int = 7, end: str = "2026-12-11") -> pd.DataFrame:
    """Long-format OHLCV panel of fictional stocks driven partly by the market."""
    rng = np.random.default_rng(seed)
    mkt = make_market(n_days, seed + 4, end)
    m = mkt["market_ret"].to_numpy()
    tickers = demo_tickers(n_tickers)
    frames = []
    for k, t in enumerate(tickers):
        beta = rng.uniform(0.6, 1.6)
        alpha = rng.normal(0.0002, 0.0006)
        idio = rng.uniform(0.012, 0.035)
        eps = idio * rng.standard_normal(n_days)
        # persistent idiosyncratic trend for some names (momentum leaders and laggards)
        trend = np.cumsum(rng.normal(0, 0.00012, n_days))
        r = alpha + trend + beta * m + eps
        gaps = rng.random(n_days) < 0.006
        r[gaps] += rng.normal(0.05, 0.08, gaps.sum())
        close = rng.uniform(8, 180) * np.exp(np.cumsum(r))
        overnight = np.where(gaps, r * 0.9, r * rng.uniform(0.1, 0.4))
        open_ = close / np.exp(r) * np.exp(overnight)
        spread = np.abs(rng.normal(0, idio * 0.7, n_days)) + idio * 0.4
        high = np.maximum(open_, close) * np.exp(spread * rng.uniform(0.2, 0.8, n_days))
        low = np.minimum(open_, close) * np.exp(-spread * rng.uniform(0.2, 0.8, n_days))
        base_v = rng.uniform(3e5, 2e7)
        volume = base_v * np.exp(0.35 * rng.standard_normal(n_days)) * (1 + 3 * gaps + 8 * np.abs(r))
        frames.append(pd.DataFrame({
            "date": mkt["date"], "ticker": t, "open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "sector": SECTORS[k % len(SECTORS)],
        }))
    panel = pd.concat(frames, ignore_index=True)
    panel["vwap"] = (panel["high"] + panel["low"] + panel["close"]) / 3.0  # typical-price stand-in
    return panel.sort_values(["ticker", "date"]).reset_index(drop=True)
