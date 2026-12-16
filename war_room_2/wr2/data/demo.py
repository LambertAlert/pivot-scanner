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
INDUSTRIES = {
    "Semis": ["Semiconductors", "Semiconductor equipment", "Memory and storage"],
    "Software": ["Application software", "Cybersecurity", "Data infrastructure"],
    "Industrials": ["Aerospace and defense", "Machinery", "Transportation"],
    "Health": ["Biotech", "Medical devices", "Health care services"],
    "Energy": ["Oil and gas E&P", "Oil services", "Uranium and nuclear"],
    "Consumer": ["Restaurants", "Specialty retail", "Homebuilders"],
    "Financials": ["Regional banks", "Insurance", "Brokers and exchanges"],
    "Materials": ["Gold miners", "Copper and metals", "Chemicals"],
}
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
    # industry factors: each industry gets its own drift that changes 45 sessions before the end, so some
    # industries turn up (improving) and others roll over, as real groups do
    ind_names = [i for sec in SECTORS for i in INDUSTRIES[sec]]
    ind_rng = np.random.default_rng(seed + 50)
    ind_ret = {}
    for name in ind_names:
        early, late = ind_rng.normal(0, 0.0008), ind_rng.normal(0, 0.0022)
        drift = np.where(np.arange(n_days) < n_days - 45, early, late)
        ind_ret[name] = drift + 0.006 * ind_rng.standard_normal(n_days)
    for k, t in enumerate(tickers):
        sector = SECTORS[k % len(SECTORS)]
        industry = INDUSTRIES[sector][(k // len(SECTORS)) % 3]
        beta = rng.uniform(0.6, 1.6)
        alpha = rng.normal(0.0002, 0.0006)
        idio = rng.uniform(0.012, 0.035)
        eps = idio * rng.standard_normal(n_days)
        # persistent idiosyncratic trend for some names (momentum leaders and laggards)
        trend = np.cumsum(rng.normal(0, 0.00012, n_days))
        r = alpha + trend + beta * m + eps + ind_ret[industry]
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
            "volume": volume, "sector": sector, "industry": industry,
        }))
    panel = pd.concat(frames, ignore_index=True)
    panel["vwap"] = (panel["high"] + panel["low"] + panel["close"]) / 3.0  # typical-price stand-in
    return panel.sort_values(["ticker", "date"]).reset_index(drop=True)


def make_etfs(n_days: int = 600, seed: int = 11, end: str = "2026-12-11") -> pd.DataFrame:
    """Synthetic ETF tape (indices, sectors, styles, cross-asset) driven by the same market as make_market.

    Bonds rally when stocks crash (flight to quality), credit follows stocks, the dollar leans against
    commodities, and the VIX ETF bleeds in calm markets and spikes in the crisis stretch."""
    from ..market import CROSS, INDICES, PAIR_LEGS, SECTORS, STYLE

    mkt = make_market(n_days, seed, end)
    m = mkt["market_ret"].to_numpy()
    rng = np.random.default_rng(seed + 100)
    z = lambda s=1.0: s * rng.standard_normal(n_days)  # noqa: E731
    stress = np.clip(-m / 0.02, 0, None)                      # big down days
    bonds = -0.15 * m + 0.004 * z() + 0.002 * stress           # flight to quality
    comm = 0.0003 + 0.25 * m + 0.011 * z()
    dollar = -0.25 * comm + 0.004 * z() + 0.002 * stress
    small = 1.25 * m + 0.006 * z()
    rets = {
        "SPY": m, "RSP": 0.95 * m + 0.0025 * z(), "QQQ": 1.2 * m + 0.004 * z() + 0.0001, "QQQE": 1.1 * m + 0.004 * z(),
        "DIA": 0.9 * m + 0.003 * z(), "IYT": 1.15 * m + 0.007 * z(), "IWM": small, "MDY": 1.1 * m + 0.004 * z(),
        "TLT": 1.6 * bonds, "IEF": 0.7 * bonds, "HYG": 0.35 * m + 0.2 * bonds + 0.002 * z(), "LQD": 0.1 * m + 0.6 * bonds + 0.0015 * z(),
        "GLD": 0.0002 + 0.4 * bonds - 0.3 * dollar + 0.008 * z(), "SLV": 1.5 * (0.4 * bonds + 0.01 * z()),
        "USO": 1.6 * comm + 0.01 * z(), "DBC": comm, "UUP": dollar, "FXY": -0.8 * dollar + 0.5 * bonds + 0.004 * z(),
        "VIXY": -0.004 - 3.5 * m + 0.02 * z(),
    }
    sector_beta = {"XLK": 1.25, "XLF": 1.1, "XLY": 1.2, "XLC": 1.1, "XLP": 0.55, "XLE": 0.9, "XLB": 1.0, "XLI": 1.05,
                   "XLU": 0.45, "XLV": 0.7, "XLRE": 0.85}
    for t, b in sector_beta.items():
        rets[t] = b * m + 0.006 * z() + (0.5 * comm if t in ("XLE", "XLB") else 0) + (0.6 * bonds if t in ("XLU", "XLRE") else 0)
    for t, (size, style) in STYLE.items():
        b = {"Large": 1.0, "Mid": 1.1, "Small": 1.25}[size] * (1.1 if style == "Growth" else 0.92)
        rets[t] = b * m + 0.004 * z() + (0.0001 if style == "Growth" else 0)
    from ..market import SUBSECTORS

    n_turn = n_days - 45  # sub-sectors change pace 45 sessions before the end: some improve, some fade
    for t, (parent, _) in SUBSECTORS.items():
        if t in rets:
            continue
        early, late = rng.normal(0, 0.0007), rng.normal(0, 0.0025)
        drift = np.where(np.arange(n_days) < n_turn, early, late)
        rets[t] = 0.85 * rets.get(parent, m) + drift + 0.008 * z()
    for t in PAIR_LEGS:
        rets.setdefault(t, 1.3 * m + 0.012 * z())
    dates = mkt["date"]
    frames = []
    names = {**INDICES, **SECTORS, **CROSS, **{t: v[1] for t, v in SUBSECTORS.items()}}
    for t, r in rets.items():
        start = {"SPY": 450, "VIXY": 60}.get(t, 40 + (hash(t) % 120))
        close = start * np.exp(np.cumsum(r)) if t != "SPY" else mkt["close"].to_numpy()
        noise = np.abs(rng.standard_normal(n_days)) * np.maximum(np.abs(r), 0.004)
        open_ = close * np.exp(-r * 0.4)
        frames.append(pd.DataFrame({"date": dates, "ticker": t, "open": open_, "high": np.maximum(open_, close) * np.exp(noise * 0.5),
                                    "low": np.minimum(open_, close) * np.exp(-noise * 0.5), "close": close,
                                    "volume": 1e6 * (5 + 20 * np.abs(r) / 0.01) * (30 if t == "SPY" else 1),
                                    "name": names.get(t, t)}))
    out = pd.concat(frames, ignore_index=True)
    out["vwap"] = (out["high"] + out["low"] + out["close"]) / 3
    return out
