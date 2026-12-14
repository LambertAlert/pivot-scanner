"""Signal families A-H from study guide Part II.

Each function takes a long OHLCV panel (sorted by ticker, date) and returns a
DataFrame of feature columns aligned to the panel index. Every value uses only
information available at that row's close.

FEATURE_META documents each column: family, tag (LOG/ARITH/RANK/RATIO) and the
paper it comes from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import transforms as T

FEATURE_META: dict[str, dict] = {}


def _meta(name: str, family: str, tag: str, source: str) -> None:
    FEATURE_META[name] = {"family": family, "tag": tag, "source": source}


# ── A. Momentum and trend ────────────────────────────────────────────────────
def momentum(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    out["mom_12_1"] = T.log_ret(p, 231).groupby(p["ticker"]).shift(21)
    _meta("mom_12_1", "A", "LOG", "Jegadeesh-Titman 1993")
    c = p["close"]
    rs = (0.4 * c / T.delay(p, "close", 63) + 0.2 * c / T.delay(p, "close", 126)
          + 0.2 * c / T.delay(p, "close", 189) + 0.2 * c / T.delay(p, "close", 252))
    out["ibd_rs"] = T.cs_rank(p, rs) * 98 + 1
    _meta("ibd_rs", "A", "RATIO", "IBD RS rating (War Room formula)")
    out["dist_52w_high"] = c / T.ts_max(p, "close", 252)
    _meta("dist_52w_high", "A", "RATIO", "George-Hwang 2004")
    out["ema21_slope"] = T.ema(p, "close", 21).groupby(p["ticker"]).transform(lambda s: np.log(s).diff(5))
    _meta("ema21_slope", "A", "LOG", "Moskowitz-Ooi-Pedersen 2012")
    # Clenow exponential-regression momentum: annualised slope of ln(P) times R^2 over 90 days
    out["exp_reg_mom"] = _exp_reg_mom(p)
    _meta("exp_reg_mom", "A", "LOG", "Clenow 2015")
    # Minervini trend template score, 0 to 8
    sma50, sma150, sma200 = T.ts_mean(p, "close", 50), T.ts_mean(p, "close", 150), T.ts_mean(p, "close", 200)
    sma200_1m = sma200.groupby(p["ticker"]).shift(21)
    lo52, hi52 = T.ts_min(p, "close", 252), T.ts_max(p, "close", 252)
    tt = ((c > sma150) & (c > sma200)).astype(int) + (sma150 > sma200).astype(int) \
        + (sma200 > sma200_1m).astype(int) + ((sma50 > sma150) & (sma50 > sma200)).astype(int) \
        + (c > sma50).astype(int) + (c >= 1.3 * lo52).astype(int) + (c >= 0.75 * hi52).astype(int) \
        + (out["ibd_rs"] >= 70).astype(int)
    out["trend_template"] = tt.where(sma200_1m.notna())
    _meta("trend_template", "A", "ARITH", "Minervini 2013")
    return out


def _exp_reg_mom(p: pd.DataFrame, n: int = 90) -> pd.Series:
    """Clenow: annualised slope of ln(P) on time over n sessions, times the fit's R^2.

    Vectorised with rolling sums: for x = 0..n-1 in each window, slope = (Sxy - Sx*Sy/n) / Sxx.
    """
    y = np.log(p["close"].astype(float))
    g = p["ticker"]
    j = p.groupby("ticker", sort=False).cumcount().astype(float)

    def rs(s: pd.Series) -> pd.Series:
        return s.groupby(g, sort=False).transform(lambda v: v.rolling(n, min_periods=n).sum())

    sy, syy, sjy = rs(y), rs(y * y), rs(j * y)
    start = j - (n - 1)                       # absolute index of each window's first row
    sxy = sjy - start * sy                    # sum of (relative x) * y
    sx = n * (n - 1) / 2
    sxx = n * (n - 1) * (2 * n - 1) / 6 - sx * sx / n
    b = (sxy - sx * sy / n) / sxx
    syy_c = syy - sy * sy / n
    r2 = (b * b * sxx / syy_c.where(syy_c > 1e-12)).clip(0, 1)
    return (np.exp(b * 252) - 1) * r2


# ── B. Reversal ──────────────────────────────────────────────────────────────
def reversal(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    out["rev_5d"] = -T.log_ret(p, 5)
    _meta("rev_5d", "B", "LOG", "Lehmann 1990; Lo-MacKinlay 1990")
    rng = (p["high"] - p["low"]).replace(0, np.nan)
    out["ibs"] = (p["close"] - p["low"]) / rng
    _meta("ibs", "B", "RATIO", "Internal bar strength (Pagonidis 2014)")
    d = p.groupby("ticker", sort=False)["close"].diff()
    up = d.clip(lower=0).groupby(p["ticker"]).transform(lambda s: s.ewm(alpha=1 / 2, adjust=False).mean())
    dn = (-d.clip(upper=0)).groupby(p["ticker"]).transform(lambda s: s.ewm(alpha=1 / 2, adjust=False).mean())
    out["rsi2"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    _meta("rsi2", "B", "RATIO", "Connors RSI(2)")
    out["z_20"] = (np.log(p["close"]) - np.log(T.ts_mean(p, "close", 20))) / T.log_ret(p).groupby(
        p["ticker"]).transform(lambda s: s.rolling(20).std())
    _meta("z_20", "B", "LOG", "Avellaneda-Lee 2010 (s-score style)")
    return out


# ── C. Volume and liquidity ──────────────────────────────────────────────────
def volume(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    out["rvol_50"] = p["volume"] / T.ts_mean(p, "volume", 50).groupby(p["ticker"]).shift(1)
    _meta("rvol_50", "C", "RATIO", "Gervais-Kaniel-Mingelgrin 2001")
    dollar_vol = p["close"] * p["volume"]
    illiq = T.log_ret(p).abs() / dollar_vol
    out["amihud_21"] = np.log(illiq.groupby(p["ticker"]).transform(lambda s: s.rolling(21).mean()) * 1e9)
    _meta("amihud_21", "C", "LOG", "Amihud 2002")
    obv = (np.sign(p.groupby("ticker", sort=False)["close"].diff()).fillna(0) * p["volume"]).groupby(
        p["ticker"]).cumsum()
    p2 = p.assign(_obv=obv)
    out["obv_slope"] = (T.ts_mean(p2, "_obv", 10) - T.ts_mean(p2, "_obv", 30)) / T.ts_mean(p, "volume", 30)
    _meta("obv_slope", "C", "RATIO", "Granville 1963")
    out["ud_vol_50"] = _ud_ratio(p, 50)
    _meta("ud_vol_50", "C", "RATIO", "O'Neil up/down volume")
    out["dollar_vol_20"] = np.log(dollar_vol.groupby(p["ticker"]).transform(lambda s: s.rolling(20).mean()))
    _meta("dollar_vol_20", "C", "LOG", "Liquidity filter")
    return out


def _ud_ratio(p: pd.DataFrame, n: int) -> pd.Series:
    d = p.groupby("ticker", sort=False)["close"].diff()
    upv = (p["volume"] * (d > 0)).groupby(p["ticker"]).transform(lambda s: s.rolling(n).sum())
    dnv = (p["volume"] * (d < 0)).groupby(p["ticker"]).transform(lambda s: s.rolling(n).sum())
    return upv / dnv.replace(0, np.nan)


# ── D. Volatility and compression ────────────────────────────────────────────
def volatility(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    lh, ll = np.log(p["high"] / p["open"]), np.log(p["low"] / p["open"])
    lc = np.log(p["close"] / p["open"])
    lo = np.log(p["open"] / T.delay(p, "close", 1))
    rs = lh * (lh - lc) + ll * (ll - lc)
    n = 20
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    g = p["ticker"]
    var_o = lo.groupby(g).transform(lambda s: s.rolling(n).var())
    var_c = lc.groupby(g).transform(lambda s: s.rolling(n).var())
    var_rs = rs.groupby(g).transform(lambda s: s.rolling(n).mean())
    out["yz_vol_20"] = np.sqrt((var_o + k * var_c + (1 - k) * var_rs).clip(lower=0) * 252)
    _meta("yz_vol_20", "D", "LOG", "Yang-Zhang 2000")
    park = (np.log(p["high"] / p["low"]) ** 2).groupby(g).transform(lambda s: s.rolling(n).mean())
    out["park_vol_20"] = np.sqrt(park / (4 * np.log(2)) * 252)
    _meta("park_vol_20", "D", "LOG", "Parkinson 1980")
    atr = _atr(p, 14)
    out["atr_pct"] = atr / p["close"]
    _meta("atr_pct", "D", "RATIO", "Wilder 1978")
    out["vcp_ratio"] = T.ts_std(p.assign(_r=T.log_ret(p)), "_r", 10) / T.ts_std(p.assign(_r=T.log_ret(p)), "_r", 50)
    _meta("vcp_ratio", "D", "RATIO", "Volatility contraction (Minervini)")
    bw = 4 * T.ts_std(p, "close", 20) / T.ts_mean(p, "close", 20)
    out["bb_width_rank"] = bw.groupby(g).transform(lambda s: s.rolling(126, min_periods=60).rank(pct=True))
    _meta("bb_width_rank", "D", "RANK", "Bollinger squeeze")
    return out


def _atr(p: pd.DataFrame, n: int) -> pd.Series:
    pc = T.delay(p, "close", 1)
    tr = pd.concat([p["high"] - p["low"], (p["high"] - pc).abs(), (p["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.groupby(p["ticker"]).transform(lambda s: s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean())


# ── E. Formulaic alphas (a scale-invariant sample of WorldQuant 101) ─────────
def formulaic(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    rng = (p["high"] - p["low"]) + 0.001 * p["close"]
    out["alpha_101"] = (p["close"] - p["open"]) / rng
    _meta("alpha_101", "E", "RATIO", "Kakushadze 2016, alpha #101 (scale-free range form)")
    p2 = p.assign(_lv=np.log(p["volume"]), _r=(p["close"] - p["open"]) / p["open"])
    p2["_rk_dv"] = T.cs_rank(p2, p2.groupby("ticker", sort=False)["_lv"].diff(2))
    p2["_rk_r"] = T.cs_rank(p2, "_r")
    out["alpha_002"] = -T.ts_corr(p2, "_rk_dv", "_rk_r", 6)
    _meta("alpha_002", "E", "RANK", "Kakushadze 2016, alpha #2")
    p2["_rk_o"] = T.cs_rank(p2, "open")
    p2["_rk_v"] = T.cs_rank(p2, "volume")
    out["alpha_003"] = -T.ts_corr(p2, "_rk_o", "_rk_v", 10)
    _meta("alpha_003", "E", "RANK", "Kakushadze 2016, alpha #3")
    p2["_rk_l"] = T.cs_rank(p2, "low")
    out["alpha_004"] = -T.ts_rank(p2, "_rk_l", 9)
    _meta("alpha_004", "E", "RANK", "Kakushadze 2016, alpha #4")
    return out


# ── F. Microstructure (daily-bar proxies) ────────────────────────────────────
def microstructure(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    out["close_vs_vwap"] = np.log(p["close"] / p["vwap"])
    _meta("close_vs_vwap", "F", "LOG", "VWAP anchor (Berkowitz-Logue-Noser 1988)")
    # Abdi-Ranaldo 2017 two-day close-high-low spread estimator
    eta = (np.log(p["high"]) + np.log(p["low"])) / 2
    eta_next = eta.groupby(p["ticker"]).shift(-1)
    c = np.log(p["close"])
    s2 = 4 * (c - eta) * (c - eta_next)
    # shift back so the estimate at t only uses t-1 and t
    est = s2.groupby(p["ticker"]).shift(1).clip(lower=0)
    out["ar_spread_21"] = np.sqrt(est.groupby(p["ticker"]).transform(lambda s: s.rolling(21).mean()))
    _meta("ar_spread_21", "F", "LOG", "Abdi-Ranaldo 2017")
    return out


# ── G. Gaps and events ───────────────────────────────────────────────────────
def events(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    out["gap"] = np.log(p["open"] / T.delay(p, "close", 1))
    _meta("gap", "G", "LOG", "Overnight gap")
    rvol = p["volume"] / T.ts_mean(p, "volume", 50).groupby(p["ticker"]).shift(1)
    move = p["close"] / T.delay(p, "close", 1) - 1
    tier = np.select([(move >= 0.25) & (rvol >= 2), (move >= 0.15) & (rvol >= 1.5), (move >= 0.08) & (rvol >= 1.3)],
                     [3, 2, 1], 0)
    out["ep_tier"] = tier
    _meta("ep_tier", "G", "ARITH", "Episodic pivot (Pradeep Bonde); War Room tiers")
    out["days_since_ep"] = _days_since(p, pd.Series(tier > 0, index=p.index))
    _meta("days_since_ep", "G", "ARITH", "PEAD-style drift clock (Bernard-Thomas 1989)")
    return out


def _days_since(p: pd.DataFrame, flag: pd.Series) -> pd.Series:
    """Sessions since the flag was last true, per ticker (NaN before the first one)."""
    pos = p.groupby("ticker", sort=False).cumcount().astype(float)
    last = pos.where(flag.astype(bool)).groupby(p["ticker"], sort=False).ffill()
    return pos - last


# ── H. Patterns and rules ────────────────────────────────────────────────────
def patterns(p: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=p.index)
    hi40 = T.ts_max(p, "high", 40).groupby(p["ticker"]).shift(1)
    out["pivot_dist"] = np.log(p["close"] / hi40)
    _meta("pivot_dist", "H", "LOG", "8-week pivot distance (@1ChartMaster)")
    rvol = p["volume"] / T.ts_mean(p, "volume", 50).groupby(p["ticker"]).shift(1)
    out["pivot_break"] = ((p["close"] > hi40) & (rvol >= 1.5)).astype(int)
    _meta("pivot_break", "H", "ARITH", "Breakout on volume (O'Neil)")
    sma30w = T.ts_mean(p, "close", 150)
    slope = sma30w.groupby(p["ticker"]).transform(lambda s: np.log(s).diff(20))
    stage = np.select([(p["close"] > sma30w) & (slope > 0), (p["close"] < sma30w) & (slope < 0),
                       (p["close"] > sma30w)], [2, 4, 1], 3)
    out["weinstein_stage"] = pd.Series(stage, index=p.index).where(slope.notna())
    _meta("weinstein_stage", "H", "ARITH", "Weinstein 1988")
    return out


BUILDERS = [momentum, reversal, volume, volatility, formulaic, microstructure, events, patterns]


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    parts = [p] + [b(p) for b in BUILDERS]
    return pd.concat(parts, axis=1)


def feature_columns() -> list[str]:
    """Names of every feature column. Builds once on a tiny demo panel if needed."""
    if not FEATURE_META:
        from ..data.demo import make_panel
        build_features(make_panel(n_tickers=3, n_days=60))
    return list(FEATURE_META)
