"""Market view and CMT toolkit.

Everything here runs on daily bars that Massive's grouped endpoint already returns with the
stock universe (ETFs are in the same call), so the market view costs no extra API calls.

    breadth(panel)              advances/declines, A/D line, % above 20/50/200-day, new highs and lows,
                                McClellan oscillator and summation, Stockbee 4% days, T2108-style % above 40-day
    weight_of_evidence(...)     12 bull/bear checks rolled into one market view (CMT "weight of the evidence")
    rrg(...)                    relative rotation, RRG-style (de Kempenaer's exact formula is proprietary)
    kst, rsi, macd              Pring's Know Sure Thing, Wilder RSI, Appel MACD
    dow_theory(...)             primary trend from confirmed swing points; Industrials vs Transports confirmation
    murphy(...)                 Murphy's four markets and the ratios between them
    pring_stages(...)           Pring's six business-cycle stages from bonds, stocks and commodities
    seasonality(...)            month-of-year and turn-of-month on the loaded history (with sample sizes)

Wide frames (dates x tickers) keep the rolling maths in pandas' C code: 5,000 stocks x 300 days takes seconds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── The ETF tape (all present in Massive's grouped daily bars) ──────────────
INDICES = {"SPY": "S&P 500", "RSP": "S&P 500 equal weight", "QQQ": "Nasdaq 100", "QQQE": "Nasdaq 100 equal weight",
           "DIA": "Dow Industrials", "IYT": "Dow Transports", "IWM": "Russell 2000", "MDY": "S&P MidCap 400"}
SECTORS = {"XLK": "Technology", "XLF": "Financials", "XLY": "Discretionary", "XLC": "Communication", "XLP": "Staples",
           "XLE": "Energy", "XLB": "Materials", "XLI": "Industrials", "XLU": "Utilities", "XLV": "Health Care",
           "XLRE": "Real Estate"}
STYLE = {"IVW": ("Large", "Growth"), "IVE": ("Large", "Value"), "IJK": ("Mid", "Growth"), "IJJ": ("Mid", "Value"),
         "IJT": ("Small", "Growth"), "IJS": ("Small", "Value")}
CROSS = {"TLT": "Long Treasuries", "IEF": "7-10y Treasuries", "HYG": "High yield", "LQD": "Investment grade",
         "GLD": "Gold", "SLV": "Silver", "USO": "Oil", "DBC": "Commodities", "UUP": "US dollar", "FXY": "Yen",
         "VIXY": "VIX futures"}
PAIR_LEGS = ["IGV", "SOXX", "SMH", "CIBR", "KRE", "XBI", "IBB", "XRT", "ITB", "XHB", "XOP", "OIH", "GDX", "ITA"]
# Sub-sector (industry) ETFs: ticker -> (parent SPDR sector, name). Liquid, long-lived funds only.
SUBSECTORS = {
    "SMH": ("XLK", "Semiconductors"), "IGV": ("XLK", "Software"), "CIBR": ("XLK", "Cybersecurity"),
    "SKYY": ("XLK", "Cloud computing"),
    "KRE": ("XLF", "Regional banks"), "KBE": ("XLF", "Banks"), "KIE": ("XLF", "Insurance"), "IAI": ("XLF", "Brokers and exchanges"),
    "XBI": ("XLV", "Biotech"), "IHI": ("XLV", "Medical devices"), "XPH": ("XLV", "Pharma"), "IHF": ("XLV", "Health care providers"),
    "XRT": ("XLY", "Retail"), "ITB": ("XLY", "Homebuilders"), "PEJ": ("XLY", "Leisure and entertainment"),
    "ITA": ("XLI", "Aerospace and defense"), "IYT": ("XLI", "Transportation"), "JETS": ("XLI", "Airlines"),
    "PAVE": ("XLI", "Infrastructure"),
    "XOP": ("XLE", "Oil and gas E&P"), "OIH": ("XLE", "Oil services"), "TAN": ("XLE", "Solar"), "URA": ("XLE", "Uranium"),
    "XME": ("XLB", "Metals and mining"), "GDX": ("XLB", "Gold miners"), "COPX": ("XLB", "Copper miners"), "LIT": ("XLB", "Lithium and batteries"),
    "SOCL": ("XLC", "Social media"), "XHB": ("XLY", "Home improvement and building"),
}
MARKET_ETFS = sorted(set(INDICES) | set(SECTORS) | set(STYLE) | set(CROSS) | set(PAIR_LEGS) | set(SUBSECTORS))

RATIOS = [  # (numerator, denominator, what a rising line means)
    ("RSP", "SPY", "Participation: the average stock keeps up with the megacaps"),
    ("QQQE", "QQQ", "Participation inside the Nasdaq 100"),
    ("IWM", "SPY", "Small caps lead: risk appetite and domestic growth"),
    ("XLY", "XLP", "Offense over defense"),
    ("HYG", "LQD", "Credit appetite: junk over quality"),
    ("SMH", "SPY", "Semis lead the market"),
    ("SPY", "TLT", "Stocks over bonds"),
    ("DBC", "TLT", "Commodities over bonds: inflation pressure"),
    ("GLD", "SPY", "Gold over stocks: defensive bid"),
    ("IYT", "DIA", "Transports confirm Industrials (Dow theory)"),
]


def wide(panel: pd.DataFrame, col: str = "close") -> pd.DataFrame:
    return panel.pivot_table(index="date", columns="ticker", values=col, aggfunc="last").sort_index()


# ── Breadth ─────────────────────────────────────────────────────────────────
def breadth(panel: pd.DataFrame, min_price: float = 3.0, min_dollar_volume: float = 1e6) -> pd.DataFrame:
    """Daily breadth over every stock in the panel that trades at least min_price and min_dollar_volume that day.

    Uses only data up to each date. 52-week highs/lows need 252 sessions of a name's history; before that the
    columns use the history available (marked by nh_window)."""
    c, v = wide(panel, "close"), wide(panel, "volume")
    hi, lo = wide(panel, "high"), wide(panel, "low")
    ok = (c >= min_price) & ((c * v) >= min_dollar_volume)
    prev = c.shift(1)
    chg = c / prev - 1
    live = ok & prev.notna()
    adv = ((chg > 0) & live).sum(axis=1)
    dec = ((chg < 0) & live).sum(axis=1)
    n = live.sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame({"advances": adv, "declines": dec, "issues": n})
    out["net"] = adv - dec
    out["ad_line"] = out["net"].cumsum()
    # McClellan on ratio-adjusted net advances (x1000), so the scale does not drift with the number of issues
    rana = 1000 * out["net"] / n
    out["mcclellan"] = rana.ewm(span=19, adjust=False).mean() - rana.ewm(span=39, adjust=False).mean()
    out["mcclellan_sum"] = out["mcclellan"].cumsum()
    for w in (20, 40, 50, 200):
        ma = c.rolling(w, min_periods=w).mean()
        has = ok & ma.notna()
        out[f"pct_above_{w}"] = 100 * ((c > ma) & has).sum(axis=1) / has.sum(axis=1).replace(0, np.nan)
    win = 252
    hh = hi.rolling(win, min_periods=60).max().shift(1)
    ll = lo.rolling(win, min_periods=60).min().shift(1)
    out["new_highs"] = ((hi > hh) & ok).sum(axis=1)
    out["new_lows"] = ((lo < ll) & ok).sum(axis=1)
    out["nh_nl"] = out["new_highs"] - out["new_lows"]
    out["nh_window"] = np.minimum(np.arange(1, len(out) + 1), win)
    out["up4"] = ((chg >= 0.04) & live & (v > v.shift(1))).sum(axis=1)
    out["down4"] = ((chg <= -0.04) & live & (v > v.shift(1))).sum(axis=1)
    out["ratio_4pct_10d"] = out["up4"].rolling(10).sum() / out["down4"].rolling(10).sum().replace(0, np.nan)
    return out.iloc[1:]


MONITOR_COLS = [("up4", "Up 4%+ today"), ("down4", "Down 4%+ today"), ("ratio_5d", "5-day ratio"), ("ratio_10d", "10-day ratio"),
                ("up25q", "Up 25%+ in a quarter"), ("down25q", "Down 25%+ in a quarter"), ("up25m", "Up 25%+ in a month"),
                ("down25m", "Down 25%+ in a month"), ("up50m", "Up 50%+ in a month"), ("down50m", "Down 50%+ in a month"),
                ("up13_34", "Up 13%+ in 34 days"), ("down13_34", "Down 13%+ in 34 days"), ("t2108", "T2108"),
                ("stocks", "Stocks")]


def market_monitor(panel: pd.DataFrame, min_dollar_volume: float = 250_000, min_volume_4pct: float = 100_000) -> pd.DataFrame:
    """Stockbee's Market Monitor, one row per session, from daily bars only (no look-ahead).

    4% scans: close/prior close >= 1.04 (<= 0.96) on volume above the prior day and at least min_volume_4pct shares.
    25%/50%/13% scans: close vs the lowest (highest) close of the last 65 (quarter), 20 (month) or 34 sessions,
    today included, for names whose 20-day average close x 20-day average volume >= min_dollar_volume.
    T2108: % of those names above their 40-day simple average. Ratios: 5- and 10-day sums of up4 / down4."""
    c, v = wide(panel, "close"), wide(panel, "volume")
    liquid = (c.rolling(20, min_periods=20).mean() * v.rolling(20, min_periods=20).mean()) >= min_dollar_volume
    chg = c / c.shift(1) - 1
    vol_ok = (v > v.shift(1)) & (v >= min_volume_4pct)
    out = pd.DataFrame(index=c.index)
    out["up4"] = ((chg >= 0.04) & vol_ok).sum(axis=1)
    out["down4"] = ((chg <= -0.04) & vol_ok).sum(axis=1)
    for n in (5, 10):
        out[f"ratio_{n}d"] = out["up4"].rolling(n).sum() / out["down4"].rolling(n).sum().replace(0, np.nan)

    def from_low(n: int, pct: float) -> pd.Series:
        lo = c.rolling(n, min_periods=n).min()
        return ((c / lo - 1 >= pct) & liquid).sum(axis=1)

    def from_high(n: int, pct: float) -> pd.Series:
        hi = c.rolling(n, min_periods=n).max()
        return ((c / hi - 1 <= -pct) & liquid).sum(axis=1)

    out["up25q"], out["down25q"] = from_low(65, 0.25), from_high(65, 0.25)
    out["up25m"], out["down25m"] = from_low(20, 0.25), from_high(20, 0.25)
    out["up50m"], out["down50m"] = from_low(20, 0.50), from_high(20, 0.50)
    out["up13_34"], out["down13_34"] = from_low(34, 0.13), from_high(34, 0.13)
    ma40 = c.rolling(40, min_periods=40).mean()
    has = liquid & ma40.notna()
    out["t2108"] = 100 * ((c > ma40) & has).sum(axis=1) / has.sum(axis=1).replace(0, np.nan)
    out["stocks"] = liquid.sum(axis=1)
    out["primary_net"] = out["up25q"] - out["down25q"]
    return out[out["stocks"] > 0].iloc[64:] if len(out) > 130 else out[out["stocks"] > 0]


# ── Indicators ──────────────────────────────────────────────────────────────
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return out.mask((dn == 0) & (up > 0), 100.0)  # no losses in the window: RSI is 100 by definition


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def kst(close: pd.Series) -> pd.DataFrame:
    """Pring's daily Know Sure Thing: smoothed rates of change at 10/15/20/30 days, weighted 1-4, 9-day signal."""
    roc = lambda n: 100 * (close / close.shift(n) - 1)  # noqa: E731
    k = (roc(10).rolling(10).mean() + 2 * roc(15).rolling(10).mean() + 3 * roc(20).rolling(10).mean()
         + 4 * roc(30).rolling(15).mean())
    return pd.DataFrame({"kst": k, "signal": k.rolling(9).mean()})


def trend_row(close: pd.Series) -> dict:
    """Where a series stands against its moving averages, plus a Weinstein-style stage."""
    c = close.dropna()
    last = c.iloc[-1]
    e21, s50 = c.ewm(span=21, adjust=False).mean(), c.rolling(50).mean()
    s200 = c.rolling(200, min_periods=120).mean()
    s150 = c.rolling(150, min_periods=100).mean()
    slope = s150.iloc[-1] / s150.iloc[-21] - 1 if len(s150.dropna()) > 21 else np.nan
    stage = ("2 · advancing" if last > s150.iloc[-1] and slope > 0 else "4 · declining" if last < s150.iloc[-1] and slope < 0
             else "1 · basing" if last > s150.iloc[-1] else "3 · topping") if pd.notna(slope) else "n/a"
    return {"last": last, "chg_1d": last / c.iloc[-2] - 1, "chg_1m": last / c.iloc[-22] - 1 if len(c) > 22 else np.nan,
            "chg_3m": last / c.iloc[-64] - 1 if len(c) > 64 else np.nan,
            "vs_21ema": last / e21.iloc[-1] - 1, "vs_50": last / s50.iloc[-1] - 1, "vs_200": last / s200.iloc[-1] - 1,
            "off_high": last / c.iloc[-252:].max() - 1, "stage": stage, "rsi14": rsi(c).iloc[-1]}


# ── Relative rotation ───────────────────────────────────────────────────────
def rrg(closes: pd.DataFrame, bench: str = "SPY", trend: int = 50, mom: int = 10, tail: int = 8,
        step: int = 5) -> pd.DataFrame:
    """RRG-style coordinates. RS = price / benchmark; RS-Ratio = 100 x RS / its `trend`-day average;
    RS-Momentum = 100 x RS-Ratio / RS-Ratio `mom` days ago. Points every `step` sessions, last `tail` points.

    Quadrants: Leading (ratio > 100, momentum > 100), Weakening (> 100, < 100), Lagging (< 100, < 100),
    Improving (< 100, > 100). Rotation usually runs clockwise."""
    rs = closes.drop(columns=[bench], errors="ignore").div(closes[bench], axis=0)
    ratio = 100 * rs / rs.rolling(trend).mean()
    momentum = 100 * ratio / ratio.shift(mom)
    idx = ratio.dropna(how="all").index
    pick = idx[::-1][::step][:tail][::-1]
    rows = []
    for t in rs.columns:
        for i, d in enumerate(pick):
            r, m = ratio.at[d, t], momentum.at[d, t]
            if pd.notna(r) and pd.notna(m):
                rows.append({"ticker": t, "date": d, "step": i, "ratio": r, "momentum": m})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["quadrant"] = np.select([(out.ratio >= 100) & (out.momentum >= 100), (out.ratio >= 100) & (out.momentum < 100),
                                 (out.ratio < 100) & (out.momentum < 100)], ["Leading", "Weakening", "Lagging"], "Improving")
    return out


# ── Dow theory ──────────────────────────────────────────────────────────────
def swings(close: pd.Series, k: int = 10) -> pd.DataFrame:
    """Swing highs and lows confirmed k sessions later (no look-ahead at the right edge)."""
    c = close.dropna()
    win = 2 * k + 1
    is_hi = c == c.rolling(win, center=True).max()
    is_lo = c == c.rolling(win, center=True).min()
    rows = [{"date": d, "price": c[d], "kind": "high"} for d in c.index[is_hi.fillna(False)]]
    rows += [{"date": d, "price": c[d], "kind": "low"} for d in c.index[is_lo.fillna(False)]]
    return pd.DataFrame(rows, columns=["date", "price", "kind"]).sort_values("date").reset_index(drop=True)


def dow_trend(close: pd.Series, k: int = 10) -> str:
    s = swings(close, k)
    h, lo = s[s.kind == "high"].price.tail(2).tolist(), s[s.kind == "low"].price.tail(2).tolist()
    if len(h) < 2 or len(lo) < 2:
        return "UNDETERMINED"
    last = close.dropna().iloc[-1]
    if last < lo[-1]:
        return "DOWN"  # the last confirmed low has already broken
    if last > h[-1]:
        return "UP"
    if h[-1] > h[-2] and lo[-1] > lo[-2]:
        return "UP"
    if h[-1] < h[-2] and lo[-1] < lo[-2]:
        return "DOWN"
    return "SIDEWAYS"


def dow_theory(industrials: pd.Series, transports: pd.Series, k: int = 10) -> dict:
    a, b = dow_trend(industrials, k), dow_trend(transports, k)
    hi_a = industrials.iloc[-1] / industrials.iloc[-252:].max() - 1
    hi_b = transports.iloc[-1] / transports.iloc[-252:].max() - 1
    if a == b and a in ("UP", "DOWN"):
        verdict = f"CONFIRMED {a}"
    elif "UNDETERMINED" in (a, b):
        verdict = "UNDETERMINED"
    else:
        verdict = "NON-CONFIRMATION"
    return {"industrials": a, "transports": b, "verdict": verdict, "ind_off_high": hi_a, "trn_off_high": hi_b}


# ── Murphy and Pring ────────────────────────────────────────────────────────
def murphy(closes: pd.DataFrame, n: int = 63) -> pd.DataFrame:
    """Murphy's four markets: trend, 3-month change, and today's correlation with stocks vs its usual level."""
    four = {"Stocks": "SPY", "Bonds": "TLT", "Commodities": "DBC", "Dollar": "UUP"}
    r = np.log(closes).diff()
    rows = []
    for name, t in four.items():
        c = closes[t].dropna()
        corr_now = r[t].tail(n).corr(r["SPY"].tail(n)) if t != "SPY" else 1.0
        roll = r[t].rolling(n).corr(r["SPY"]) if t != "SPY" else pd.Series(1.0, index=r.index)
        above = c.iloc[-1] > c.rolling(200, min_periods=120).mean().iloc[-1]
        rows.append({"market": name, "ticker": t, "trend": "UP" if above else "DOWN", "chg_3m": c.iloc[-1] / c.iloc[-64] - 1,
                     "corr_with_stocks": corr_now, "usual_corr": roll.median()})
    return pd.DataFrame(rows)


PRING = {(True, False, False): "I", (True, True, False): "II", (True, True, True): "III",
         (False, True, True): "IV", (False, False, True): "V", (False, False, False): "VI"}
PRING_NOTES = {
    "I": "Bonds turn up first; stocks and commodities still falling. Early recovery: own bonds.",
    "II": "Bonds and stocks rising, commodities still weak. The sweet spot for equities.",
    "III": "All three rising. Mid-cycle: stocks still fine, inflation hedges start to work.",
    "IV": "Bonds roll over while stocks and commodities rise. Late cycle: tighten stops.",
    "V": "Stocks join bonds in falling; only commodities rise. Defensive, inflation assets.",
    "VI": "Everything falling. Cash; wait for bonds to turn (Stage I).",
    "—": "Not one of Pring's six sequences (bonds and stocks disagree with the usual order).",
}


def pring_stages(closes: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    """Daily stage from whether bonds (TLT), stocks (SPY) and commodities (DBC) are above their n-day averages."""
    up = {t: closes[t] > closes[t].rolling(n, min_periods=int(n * 0.6)).mean() for t in ("TLT", "SPY", "DBC")}
    ok = pd.concat([closes[t].rolling(n, min_periods=int(n * 0.6)).mean().notna() for t in up], axis=1).all(axis=1)
    stage = [PRING.get((bool(b), bool(s), bool(c)), "—") for b, s, c in zip(up["TLT"], up["SPY"], up["DBC"])]
    out = pd.DataFrame({"bonds_up": up["TLT"], "stocks_up": up["SPY"], "commodities_up": up["DBC"], "stage": stage},
                       index=closes.index)
    return out[ok]


# ── Seasonality ─────────────────────────────────────────────────────────────
def seasonality(close: pd.Series) -> dict:
    r = np.log(close.dropna()).diff().dropna()
    df = pd.DataFrame({"r": r, "month": r.index.month, "ym": r.index.to_period("M")})
    monthly = df.groupby("ym")["r"].sum().to_frame("r")
    monthly["month"] = monthly.index.month
    by_month = monthly.groupby("month")["r"].agg(["mean", "count", lambda x: (x > 0).mean()])
    by_month.columns = ["avg_return", "years", "hit_rate"]
    by_month = by_month.reindex(range(1, 13))
    # turn of month: last trading day of a month and the first three of the next (Lakonishok and Smidt 1988)
    pos = df.groupby("ym").cumcount()
    size = df.groupby("ym")["r"].transform("size")
    tom = (pos >= size - 1) | (pos <= 2)
    return {"by_month": by_month, "tom_avg": df.loc[tom, "r"].mean(), "rest_avg": df.loc[~tom, "r"].mean(),
            "tom_days": int(tom.sum()), "rest_days": int((~tom).sum()), "months": int(df["ym"].nunique())}


# ── Weight of the evidence ──────────────────────────────────────────────────
def _ratio_up(closes, a, b, n=20):
    if a not in closes or b not in closes:
        return pd.Series(np.nan, index=closes.index)
    ratio = closes[a] / closes[b]
    return np.sign(ratio / ratio.shift(n) - 1)


def weight_of_evidence(closes: pd.DataFrame, br: pd.DataFrame) -> pd.DataFrame:
    """Twelve checks, each +1 (bullish), 0 or -1 (bearish), every day. score = mean, from -1 to +1."""
    spy = closes["SPY"]
    s200, s50 = spy.rolling(200, min_periods=120).mean(), spy.rolling(50).mean()
    b = br.reindex(closes.index)
    checks = pd.DataFrame(index=closes.index)
    checks["Primary trend (SPY vs rising 200-day)"] = np.where((spy > s200) & (s200 > s200.shift(20)), 1,
                                                               np.where((spy < s200) & (s200 < s200.shift(20)), -1, 0))
    checks["Intermediate trend (SPY vs 50-day)"] = np.sign(spy - s50)
    checks["% of stocks above 50-day"] = np.where(b["pct_above_50"] >= 60, 1, np.where(b["pct_above_50"] <= 40, -1, 0))
    checks["A/D line above its 50-day"] = np.sign(b["ad_line"] - b["ad_line"].rolling(50).mean())
    checks["McClellan oscillator"] = np.sign(b["mcclellan"])
    checks["New highs minus new lows (10-day)"] = np.sign(b["nh_nl"].rolling(10).mean())
    checks["Equal weight keeping up (RSP/SPY)"] = _ratio_up(closes, "RSP", "SPY")
    checks["Small caps (IWM/SPY)"] = _ratio_up(closes, "IWM", "SPY")
    checks["Credit appetite (HYG/LQD)"] = _ratio_up(closes, "HYG", "LQD")
    checks["Offense vs defense (XLY/XLP)"] = _ratio_up(closes, "XLY", "XLP")
    if "VIXY" in closes:
        vx = closes["VIXY"]
        checks["Volatility falling (VIXY vs 20-day)"] = -np.sign(vx - vx.rolling(20).mean())
    if "DIA" in closes and "IYT" in closes:
        ind, trn = closes["DIA"], closes["IYT"]
        up_ind = ind >= ind.rolling(126, min_periods=60).max() * 0.97
        up_trn = trn >= trn.rolling(126, min_periods=60).max() * 0.97
        dn_ind = ind <= ind.rolling(126, min_periods=60).min() * 1.03
        dn_trn = trn <= trn.rolling(126, min_periods=60).min() * 1.03
        checks["Dow theory (DIA and IYT near 6-month highs)"] = np.where(up_ind & up_trn, 1, np.where(dn_ind & dn_trn, -1, 0))
    checks = checks.astype(float)
    valid = checks.notna().sum(axis=1)
    checks["score"] = checks.mean(axis=1)
    checks["checks"] = valid
    checks["view"] = np.select([checks["score"] >= 0.35, checks["score"] <= -0.35], ["RISK-ON", "RISK-OFF"], "MIXED")
    return checks[valid >= 8]


CMT_EVIDENCE = pd.DataFrame([
    ("Dow theory confirmation", "Market view, CMT", "Live", "Brown, Goetzmann and Kumar (1998): Hamilton's Dow theory calls earned risk-adjusted excess returns, 1902-1929"),
    ("Moving-average trend rules", "Market view, CMT", "Live", "Brock, Lakonishok and LeBaron (1992): MA rules had value on the DJIA to 1986; the edge shrank afterwards"),
    ("Breadth: A/D line, McClellan, % above MA", "Market view", "Live", "Practitioner standards (CMT Level I/II); little peer-reviewed evidence as stand-alone timing signals: use as context"),
    ("Relative strength and rotation", "Market view, CMT", "Live", "Moskowitz and Grinblatt (1999): industry momentum explains much of stock momentum"),
    ("Intermarket (Murphy)", "CMT", "Live", "Murphy, Intermarket Analysis (2004); relationships shift with the stock-bond correlation regime"),
    ("Business-cycle stages (Pring)", "CMT", "Live", "Pring, The Investor's Guide to Active Asset Allocation; a framework, not a tested signal"),
    ("Momentum oscillators (KST, RSI, MACD)", "CMT", "Live", "Mixed evidence; useful for divergences and trend context more than stand-alone entries"),
    ("Seasonality", "CMT", "Live", "Bouman and Jacobsen (2002) Sell in May across 37 markets; Lakonishok and Smidt (1988) turn of the month"),
    ("Volume profile, point and figure, COT", "Tickers (volume profile)", "Context", "Context views; COT needs CFTC data outside Massive"),
    ("Classical chart patterns", "—", "Later", "Lo, Mamaysky and Wang (2000): some patterns carry incremental information; needs our own scoreboard first"),
    ("Candlestick signals", "—", "Skip", "Marshall, Young and Rose (2006): no value on Dow stocks after costs"),
    ("Elliott wave", "—", "Skip", "No objective, testable rule set"),
], columns=["topic", "where", "status", "evidence"])
