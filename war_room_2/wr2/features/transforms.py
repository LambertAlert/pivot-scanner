"""Time-series and cross-sectional operators (study guide Part I, "Foundations").

All time-series operators work per ticker on a long panel sorted by (ticker, date)
and use only data up to and including each row's date: no look-ahead.
Cross-sectional operators work per date.

Tags used across the package:
    LOG    built from log prices or log returns
    ARITH  arithmetic prices or differences (not scale-free across tickers)
    RANK   cross-sectional or time-series rank (invariant to monotone rescaling)
    RATIO  a ratio of like quantities (scale-free)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def by_ticker(panel: pd.DataFrame, col: str):
    return panel.groupby("ticker", sort=False)[col]


def log_ret(panel: pd.DataFrame, n: int = 1, col: str = "close") -> pd.Series:
    """LOG. n-day log return, ln(P_t / P_{t-n})."""
    return by_ticker(panel, col).transform(lambda s: np.log(s).diff(n))


def delay(panel: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_ticker(panel, col).shift(n)


def ts_mean(panel: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_ticker(panel, col).transform(lambda s: s.rolling(n, min_periods=n).mean())


def ts_std(panel: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_ticker(panel, col).transform(lambda s: s.rolling(n, min_periods=n).std())


def ts_max(panel: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_ticker(panel, col).transform(lambda s: s.rolling(n, min_periods=n).max())


def ts_min(panel: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_ticker(panel, col).transform(lambda s: s.rolling(n, min_periods=n).min())


def ts_rank(panel: pd.DataFrame, col: str, n: int) -> pd.Series:
    """RANK. Percentile of today's value within the trailing n values (0 to 1)."""
    return by_ticker(panel, col).transform(lambda s: s.rolling(n, min_periods=n).rank(pct=True))


def ema(panel: pd.DataFrame, col: str, n: int) -> pd.Series:
    return by_ticker(panel, col).transform(lambda s: s.ewm(span=n, adjust=False, min_periods=n).mean())


def ts_corr(panel: pd.DataFrame, a: str, b: str, n: int) -> pd.Series:
    """Rolling Pearson correlation per ticker, from rolling moments (linear in panel size)."""
    x, y = panel[a].astype(float), panel[b].astype(float)
    g = panel["ticker"]

    def rm(s: pd.Series) -> pd.Series:
        return s.groupby(g, sort=False).transform(lambda v: v.rolling(n, min_periods=n).mean())

    mx, my = rm(x), rm(y)
    cov = rm(x * y) - mx * my
    vx, vy = rm(x * x) - mx * mx, rm(y * y) - my * my
    den = np.sqrt(vx.clip(lower=0) * vy.clip(lower=0))
    out = cov / den.where(den > 1e-12)
    return out.clip(-1, 1).replace([np.inf, -np.inf], np.nan)


def cs_rank(panel: pd.DataFrame, s: pd.Series | str) -> pd.Series:
    """RANK. Cross-sectional percentile rank per date (0 to 1)."""
    values = panel[s] if isinstance(s, str) else s
    return values.groupby(panel["date"]).rank(pct=True)


def cs_zscore(panel: pd.DataFrame, s: pd.Series, clip: float = 3.0) -> pd.Series:
    g = s.groupby(panel["date"])
    z = (s - g.transform("mean")) / g.transform("std")
    return z.clip(-clip, clip)


def sector_neutral(panel: pd.DataFrame, s: pd.Series) -> pd.Series:
    """Subtract the sector median per date."""
    return s - s.groupby([panel["date"], panel["sector"]]).transform("median")


def sma_lag(n: int) -> float:
    """Average lag of an n-day simple moving average, (n - 1) / 2 sessions."""
    return (n - 1) / 2


def lwma_lag(n: int) -> float:
    """Average lag of an n-day linear-decay moving average, (n - 1) / 3 sessions."""
    return (n - 1) / 3


def ema_lag(n: int) -> float:
    """Average lag of an EMA with span n, (n - 1) / 2 sessions."""
    return (n - 1) / 2
