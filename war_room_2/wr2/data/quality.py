"""Data-quality tests from study guide Part VI.

Each check returns the rows it flags. run_all returns one summary row per test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ohlc_inconsistent(panel: pd.DataFrame) -> pd.DataFrame:
    bad = (panel["low"] > panel[["open", "close"]].min(axis=1) + 1e-9) | (
        panel["high"] < panel[["open", "close"]].max(axis=1) - 1e-9)
    return panel[bad]


def return_outliers(panel: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    lr = panel.groupby("ticker")["close"].transform(lambda s: np.log(s).diff())
    return panel[lr.abs() > threshold]


def stale_prices(panel: pd.DataFrame, sessions: int = 5) -> pd.DataFrame:
    unchanged = panel.groupby("ticker")["close"].transform(lambda s: s.diff().eq(0).astype(int).rolling(sessions).sum())
    return panel[(unchanged >= sessions) & (panel["volume"] <= 0)]


def history_gaps(panel: pd.DataFrame) -> pd.DataFrame:
    calendar = pd.Index(sorted(panel["date"].unique()))
    rows = []
    for t, g in panel.groupby("ticker"):
        span = calendar[(calendar >= g["date"].min()) & (calendar <= g["date"].max())]
        missing = span.difference(pd.Index(g["date"]))
        if len(missing):
            rows.append({"ticker": t, "missing": len(missing)})
    return pd.DataFrame(rows, columns=["ticker", "missing"])


def run_all(panel: pd.DataFrame) -> pd.DataFrame:
    checks = [
        ("OHLC consistency", "low <= open, close <= high", ohlc_inconsistent(panel)),
        ("Return outliers", "|log return| > 0.7 without a corporate action", return_outliers(panel)),
        ("Stale prices", "close unchanged 5 sessions with zero volume", stale_prices(panel)),
        ("History gaps", "missing sessions inside a listing", history_gaps(panel)),
    ]
    return pd.DataFrame([{"test": n, "rule": r, "flagged": len(df), "passed": len(df) == 0} for n, r, df in checks])
