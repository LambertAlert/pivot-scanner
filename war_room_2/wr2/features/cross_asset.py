"""Category X: cross-asset lead-lag (study guide Part II, Category X).

The War Room's leadership pairs: each pair's log ratio momentum, and a simple
lead-lag test (does the leader's return predict the follower's next-day return).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEADERSHIP_PAIRS = {
    "Speculative_Risk_On": [("SOXX", "SPY"), ("IGV", "SPY"), ("KRE", "XLF"), ("IBB", "XLV"), ("XRT", "XLY")],
    "Cyclical_Expansion": [("ITB", "XHB"), ("OIH", "XLE"), ("IYT", "SPY")],
    "Commodity_Confirmation": [("XOP", "XLE"), ("GDX", "GLD")],
    "Idiosyncratic": [("CIBR", "XLK"), ("ITA", "XLI")],
}


def ratio_momentum(a: pd.Series, b: pd.Series, n: int = 20) -> pd.Series:
    """LOG. n-day change in ln(A / B); positive means A is leading."""
    return np.log(a / b).diff(n)


def lead_lag_corr(leader: pd.Series, follower: pd.Series, max_lag: int = 5) -> pd.DataFrame:
    """Correlation of leader's return at t with follower's return at t + k, for k = 0..max_lag."""
    rl, rf = np.log(leader).diff(), np.log(follower).diff()
    rows = [{"lag": k, "corr": rl.corr(rf.shift(-k))} for k in range(max_lag + 1)]
    return pd.DataFrame(rows)


def demo_pair_board(seed: int = 3, n: int = 260) -> pd.DataFrame:
    """Synthetic leadership-pair readings for the dashboard."""
    rng = np.random.default_rng(seed)
    rows = []
    for bucket, pairs in LEADERSHIP_PAIRS.items():
        for a, b in pairs:
            ra = np.cumsum(rng.normal(0.0004, 0.012, n))
            rb = np.cumsum(rng.normal(0.0003, 0.009, n))
            pa, pb = pd.Series(100 * np.exp(ra)), pd.Series(100 * np.exp(rb))
            m20 = float(ratio_momentum(pa, pb, 20).iloc[-1])
            m60 = float(ratio_momentum(pa, pb, 60).iloc[-1])
            rows.append({"bucket": bucket, "pair": f"{a}/{b}", "ratio_mom_20d": m20, "ratio_mom_60d": m60,
                         "state": "LEADING" if m20 > 0 and m60 > 0 else "LAGGING" if m20 < 0 and m60 < 0 else "MIXED"})
    return pd.DataFrame(rows)


def pair_board(closes: pd.DataFrame) -> pd.DataFrame:
    """The War Room's leadership pairs from real ETF closes (a wide frame of dates x tickers)."""
    rows = []
    for bucket, pairs in LEADERSHIP_PAIRS.items():
        for a, b in pairs:
            if a not in closes or b not in closes:
                continue
            pa, pb = closes[a].dropna(), closes[b].dropna()
            m20 = float(ratio_momentum(pa, pb, 20).iloc[-1])
            m60 = float(ratio_momentum(pa, pb, 60).iloc[-1])
            rows.append({"bucket": bucket, "pair": f"{a}/{b}", "ratio_mom_20d": m20, "ratio_mom_60d": m60,
                         "state": "LEADING" if m20 > 0 and m60 > 0 else "LAGGING" if m20 < 0 and m60 < 0 else "MIXED"})
    return pd.DataFrame(rows)
