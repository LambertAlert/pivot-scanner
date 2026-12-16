"""Best improving sectors, sub-sectors and industry groups.

"Improving" is about change, not level: a group that has gone from the bottom third to the middle can matter
more for the next month than one that has sat at the top all year. So the score weighs how fast a group's
relative strength is rising, alongside where it stands.

Per instrument (a sector ETF, a sub-sector ETF, or an equal-weight index of the universe's stocks in one industry):

    roc_5, roc_21, roc_63, roc_126   rate of change, %
    rs_21, rs_63                     the same minus SPY's (excess return)
    rank_63                          percentile rank of rs_63 across every group today (0-100)
    rank_chg_21                      rank_63 today minus 21 sessions ago: the climb
    accel                            roc_21 now minus roc_21 a month ago: is the pace picking up?
    rrg_ratio, rrg_mom, quadrant     relative-rotation coordinates (see market.rrg) and where it moved from
    vol_adj_63                       roc_63 / 63-day volatility (momentum per unit of risk)
    ud_vol_20                        up-day / down-day volume over 20 sessions (ETFs and groups)
    vs_50, off_high                  trend position
    breadth_50, breadth_chg_10       groups only: % of members above their 50-day and its 10-session change

improvement (0-100) = percentile of a weighted sum of cross-sectional z-scores:
    rank_chg_21 0.25 · accel 0.20 · rrg momentum 0.20 · rs_21 0.15 · ud_vol_20 0.10 · trend (vs 50-day) 0.10
    (groups swap ud_vol for breadth_chg_10, which is the better accumulation read for a basket)

status: LEADING (strong and improving), EMERGING (still weak but improving fast), FADING (strong but slipping),
LAGGING (weak and not improving), NEUTRAL otherwise.

Why 1 to 3 months: Moskowitz and Grinblatt (1999) found industry momentum is strongest at short horizons and,
unlike single stocks, does not reverse at one month, so a rising 21-day relative strength is worth weighting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import market as MK

WEIGHTS_ETF = {"rank_chg_21": 0.25, "accel": 0.20, "rrg_mom_z": 0.20, "rs_21": 0.15, "ud_vol_20": 0.10, "vs_50": 0.10}
WEIGHTS_GROUP = {"rank_chg_21": 0.25, "accel": 0.20, "rrg_mom_z": 0.20, "rs_21": 0.15, "breadth_chg_10": 0.10, "vs_50": 0.10}


def _z(s: pd.Series) -> pd.Series:
    sd = s.std()
    return ((s - s.mean()) / sd).clip(-2.5, 2.5) if sd and np.isfinite(sd) and sd > 0 else s * 0


def _roc(c: pd.DataFrame, n: int) -> pd.DataFrame:
    return 100 * (c / c.shift(n) - 1)


def metrics(closes: pd.DataFrame, volumes: pd.DataFrame | None = None, bench: str = "SPY") -> pd.DataFrame:
    """One row per column of `closes` (bench excluded), as of the last date."""
    c = closes.sort_index().ffill(limit=3)
    b = c[bench]
    x = c.drop(columns=[bench], errors="ignore")
    out = pd.DataFrame(index=x.columns)
    for n in (5, 21, 63, 126):
        out[f"roc_{n}"] = _roc(x, n).iloc[-1]
    rb21, rb63 = _roc(b.to_frame(), 21).iloc[:, 0], _roc(b.to_frame(), 63).iloc[:, 0]
    rs21_all = _roc(x, 21).sub(rb21, axis=0)
    rs63_all = _roc(x, 63).sub(rb63, axis=0)
    out["rs_21"], out["rs_63"] = rs21_all.iloc[-1], rs63_all.iloc[-1]
    rank_hist = rs63_all.rank(axis=1, pct=True) * 100
    out["rank_63"] = rank_hist.iloc[-1]
    out["rank_chg_21"] = rank_hist.iloc[-1] - rank_hist.iloc[-22] if len(rank_hist) > 22 else np.nan
    roc21 = _roc(x, 21)
    out["accel"] = roc21.iloc[-1] - roc21.iloc[-22] if len(roc21) > 22 else np.nan
    lr = np.log(x).diff()
    out["vol_adj_63"] = (out["roc_63"] / 100) / (lr.tail(63).std() * np.sqrt(63))
    out["vs_50"] = 100 * (x.iloc[-1] / x.rolling(50).mean().iloc[-1] - 1)
    out["off_high"] = 100 * (x.iloc[-1] / x.tail(252).max() - 1)
    if volumes is not None:
        v = volumes.reindex(index=x.index, columns=x.columns)
        up = (lr > 0).tail(20)
        upv, dnv = (v.tail(20) * up).sum(), (v.tail(20) * ~up).sum()
        eps = 0.01 * (upv + dnv)  # keeps a month of only up (or only down) days finite: about ±4.6
        out["ud_vol_20"] = np.log((upv + eps) / (dnv + eps).replace(0, np.nan))
    # rotation coordinates now and one week ago
    rr = MK.rrg(c[list(x.columns) + [bench]], bench=bench, tail=2, step=5)
    if not rr.empty:
        now = rr[rr["step"] == rr["step"].max()].set_index("ticker")
        before = rr[rr["step"] == rr["step"].min()].set_index("ticker")
        out["rrg_ratio"], out["rrg_mom"] = now["ratio"], now["momentum"]
        out["quadrant"], out["quadrant_before"] = now["quadrant"], before["quadrant"]
    else:
        out["rrg_ratio"] = out["rrg_mom"] = np.nan
        out["quadrant"] = out["quadrant_before"] = "n/a"
    return out


def score(m: pd.DataFrame, weights: dict) -> pd.DataFrame:
    out = m.copy()
    out["rrg_mom_z"] = out["rrg_mom"] - 100
    comp = sum(w * _z(out[k].astype(float)).fillna(0) for k, w in weights.items() if k in out)
    out["composite"] = comp
    out["improvement"] = (comp.rank(pct=True) * 100).round()
    strong, imp = out["rank_63"], out["improvement"]
    out["status"] = np.select([(strong >= 60) & (imp >= 60), (strong < 60) & (imp >= 60), (strong >= 60) & (imp < 40),
                               (strong < 40) & (imp < 40)], ["LEADING", "EMERGING", "FADING", "LAGGING"], "NEUTRAL")
    out["drivers"] = [_drivers(r, weights) for _, r in out.iterrows()]
    return out.drop(columns=["rrg_mom_z"]).sort_values("improvement", ascending=False)


_LABEL = {"rank_chg_21": "RS rank climbing", "accel": "momentum accelerating", "rrg_mom_z": "rotation momentum",
          "rs_21": "beating SPY this month", "ud_vol_20": "up-volume heavy", "vs_50": "above its 50-day",
          "breadth_chg_10": "breadth widening"}


def _drivers(r: pd.Series, weights: dict) -> str:
    """The two strongest positive contributions, in words."""
    vals = {}
    for k in weights:
        v = r.get(k)
        if k == "rrg_mom_z":
            v = r.get("rrg_mom", np.nan) - 100
        if pd.notna(v):
            vals[k] = v
    good = [k for k, v in sorted(vals.items(), key=lambda kv: -kv[1]) if v > 0][:2]
    return ", ".join(_LABEL[k] for k in good) if good else "nothing improving"


def rank_history(closes: pd.DataFrame, bench: str = "SPY", weeks: int = 12) -> pd.DataFrame:
    """Weekly snapshots of each column's 63-day relative-strength percentile rank (rows = instruments)."""
    c = closes.sort_index().ffill(limit=3)
    x = c.drop(columns=[bench], errors="ignore")
    rs = _roc(x, 63).sub(_roc(c[[bench]], 63)[bench], axis=0)
    ranks = rs.rank(axis=1, pct=True) * 100
    pick = ranks.dropna(how="all").index[::-1][::5][:weeks][::-1]
    return ranks.loc[pick].T


# ── Sectors and sub-sectors ─────────────────────────────────────────────────
def etf_board(etfs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the 11 SPDR sectors and the sub-sector ETFs together. Returns (board, rank history)."""
    closes, vols = MK.wide(etfs, "close"), MK.wide(etfs, "volume")
    names = {**{t: (t, n) for t, n in MK.SECTORS.items()}, **{t: v for t, v in MK.SUBSECTORS.items()}}
    cols = [t for t in names if t in closes] + ["SPY"]
    m = metrics(closes[cols], vols[[t for t in cols if t in vols]])
    board = score(m, WEIGHTS_ETF)
    board["level"] = ["Sector" if t in MK.SECTORS else "Sub-sector" for t in board.index]
    board["name"] = [MK.SECTORS.get(t) or MK.SUBSECTORS[t][1] for t in board.index]
    board["parent"] = [MK.SECTORS.get(t if t in MK.SECTORS else MK.SUBSECTORS[t][0], "") for t in board.index]
    hist = rank_history(closes[cols])
    return board.rename_axis("ticker").reset_index(), hist


# ── Industry groups built from the stock universe ───────────────────────────
def industry_indices(panel: pd.DataFrame, by: str = "industry", min_members: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Equal-weight index per group (daily mean of members' log returns), its dollar volume, and members' breadth."""
    p = panel.sort_values(["ticker", "date"])
    c = MK.wide(p, "close")
    dv = MK.wide(p.assign(dv=p["close"] * p["volume"]), "dv")
    groups = p.groupby("ticker")[by].first()
    counts = groups.value_counts()
    keep = counts[counts >= min_members].index
    lr = np.log(c).diff()
    above = c > c.rolling(50).mean()
    has = c.rolling(50).mean().notna()
    idx, vol, br = {}, {}, {}
    for g in keep:
        members = groups.index[groups == g]
        idx[g] = 100 * np.exp(lr[members].mean(axis=1).fillna(0).cumsum())
        vol[g] = dv[members].sum(axis=1)
        br[g] = 100 * above[members].sum(axis=1) / has[members].sum(axis=1).replace(0, np.nan)
    return pd.DataFrame(idx), pd.DataFrame(vol), pd.DataFrame(br)


def industry_board(panel: pd.DataFrame, spy: pd.Series, by: str = "industry", min_members: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx, vol, br = industry_indices(panel, by, min_members)
    if idx.empty:
        return pd.DataFrame(), pd.DataFrame()
    closes = idx.join(spy.rename("SPY"), how="inner")
    m = metrics(closes, vol.reindex(closes.index))
    m["breadth_50"] = br.iloc[-1]
    m["breadth_chg_10"] = br.iloc[-1] - br.iloc[-11]
    board = score(m, WEIGHTS_GROUP)
    p = panel.sort_values(["ticker", "date"])
    groups = p.groupby("ticker")[[by, "sector"]].first()
    last = p.groupby("ticker")["close"].agg(lambda s: s.iloc[-1] / s.iloc[-22] - 1 if len(s) > 22 else np.nan)
    hi = p.groupby("ticker").apply(lambda g: g["close"].iloc[-1] >= g["close"].tail(252).max() * 0.98, include_groups=False)
    board["members"] = groups[by].value_counts().reindex(board.index)
    board["sector"] = groups.groupby(by)["sector"].agg(lambda s: s.mode().iat[0]).reindex(board.index)
    board["near_highs"] = groups.assign(hi=hi).groupby(by)["hi"].sum().reindex(board.index)
    board["top_names"] = [", ".join(last[groups.index[groups[by] == g]].sort_values(ascending=False).head(3).index) for g in board.index]
    hist = rank_history(closes)
    return board.rename_axis("group").reset_index(), hist
