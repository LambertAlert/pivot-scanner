"""4% movers by sector and industry (Stockbee's momentum-burst breadth, cut by group).

A 4% breakout: close at least +4% above the prior close on volume above the prior day's (and at least min_volume
shares). A 4% breakdown is the mirror image. Pradeep Bonde reads the daily counts, and their 5- and 10-day sums,
as the market's momentum breadth; split by sector and industry they show where the bursts are clustering.

    daily_moves(panel)                     per ticker and date: change, volume vs prior day, RVOL vs 50-day
    events(moves, ...)                     the breakouts and breakdowns in a window of sessions
    by_group(events, members, col)         counts per sector or industry: up, down, net, ratio, % of members moving
    net_history(moves, members, col, ...)  net movers per group for each of the last N sessions
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_moves(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker", sort=False)
    prev_c, prev_v = g["close"].shift(1), g["volume"].shift(1)
    p["chg"] = p["close"] / prev_c - 1
    p["vol_up"] = p["volume"] > prev_v
    p["vol_vs_prev"] = p["volume"] / prev_v
    avg50 = g["volume"].transform(lambda s: s.rolling(50, min_periods=20).mean().shift(1))
    p["rvol_50"] = p["volume"] / avg50
    p["dollar_volume"] = p["close"] * p["volume"]
    return p.dropna(subset=["chg"])


def classify(moves: pd.DataFrame, threshold: float = 0.04, need_volume: bool = True, min_volume: float = 100_000) -> pd.Series:
    """+1 breakout, -1 breakdown, 0 otherwise."""
    ok = moves["volume"] >= min_volume
    if need_volume:
        ok &= moves["vol_up"]
    return pd.Series(np.select([ok & (moves["chg"] >= threshold), ok & (moves["chg"] <= -threshold)], [1, -1], 0),
                     index=moves.index)


def sessions(moves: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(moves["date"].unique())


def events(moves: pd.DataFrame, end: pd.Timestamp | None = None, window: int = 1, threshold: float = 0.04,
           need_volume: bool = True, min_volume: float = 100_000) -> pd.DataFrame:
    """Every breakout and breakdown in the `window` sessions ending at `end` (default: the last session)."""
    days = sessions(moves)
    end = pd.Timestamp(end) if end is not None else days[-1]
    upto = [d for d in days if d <= end][-window:]
    m = moves[moves["date"].isin(upto)].copy()
    m["side"] = classify(m, threshold, need_volume, min_volume)
    return m[m["side"] != 0].sort_values("chg", ascending=False)


def by_group(ev: pd.DataFrame, members: pd.DataFrame, col: str) -> pd.DataFrame:
    """Counts per group. `members` has one row per ticker with the group column (the denominator).

    In a multi-session window a ticker can move more than once; `up`/`down` count events, `names_*` count tickers."""
    size = members.groupby(col)["ticker"].nunique().rename("members")
    up = ev[ev["side"] == 1].groupby(col)
    dn = ev[ev["side"] == -1].groupby(col)
    out = pd.concat([size, up.size().rename("up"), dn.size().rename("down"),
                     up["ticker"].nunique().rename("names_up"), dn["ticker"].nunique().rename("names_down")], axis=1).fillna(0)
    out = out[out["members"] > 0]
    for c in ["members", "up", "down", "names_up", "names_down"]:
        out[c] = out[c].astype(int)
    out["net"] = out["up"] - out["down"]
    out["ratio"] = (out["up"] / out["down"].replace(0, np.nan)).round(2)
    out["pct_moving"] = 100 * (out["names_up"] + out["names_down"]) / out["members"]
    out["net_pct"] = 100 * out["net"] / out["members"]
    return out.sort_values(["net", "up"], ascending=False).rename_axis(col).reset_index()


def net_history(moves: pd.DataFrame, members: pd.DataFrame, col: str, n: int = 15, threshold: float = 0.04,
                need_volume: bool = True, min_volume: float = 100_000) -> pd.DataFrame:
    """Rows = groups, columns = the last n sessions, values = breakouts minus breakdowns that day."""
    days = sessions(moves)[-n:]
    m = moves[moves["date"].isin(days)].copy()
    m["side"] = classify(m, threshold, need_volume, min_volume)
    m = m.merge(members[["ticker", col]], on="ticker", how="left", suffixes=("_x", ""))
    if f"{col}_x" in m:
        m = m.drop(columns=[f"{col}_x"])
    h = m.pivot_table(index=col, columns="date", values="side", aggfunc="sum", fill_value=0)
    return h.reindex(columns=days, fill_value=0)


def totals(moves: pd.DataFrame, threshold: float = 0.04, need_volume: bool = True, min_volume: float = 100_000,
           n: int = 60) -> pd.DataFrame:
    """Daily market-wide counts with Stockbee's 5- and 10-day ratios."""
    m = moves.copy()
    m["side"] = classify(m, threshold, need_volume, min_volume)
    d = m.groupby("date")["side"].agg(up=lambda s: int((s == 1).sum()), down=lambda s: int((s == -1).sum()))
    d["ratio_5d"] = d["up"].rolling(5).sum() / d["down"].rolling(5).sum().replace(0, np.nan)
    d["ratio_10d"] = d["up"].rolling(10).sum() / d["down"].rolling(10).sum().replace(0, np.nan)
    return d.tail(n)


def repeat_counts(moves: pd.DataFrame, end: pd.Timestamp | None = None, days: int = 31, threshold: float = 0.04,
                  need_volume: bool = True, min_volume: float = 100_000) -> pd.DataFrame:
    """Rolling counter: each name's breakouts and breakdowns in the `days` calendar days ending at `end`.

    One row per ticker that moved at least once, most active first. `dates_up`/`dates_down` list the sessions."""
    end = pd.Timestamp(end) if end is not None else pd.Timestamp(moves["date"].max())
    start = end - pd.Timedelta(days=days - 1)
    m = moves[(moves["date"] >= start) & (moves["date"] <= end)].copy()
    m["side"] = classify(m, threshold, need_volume, min_volume)
    ev = m[m["side"] != 0].sort_values("date")
    cols = ["ticker", "up", "down", "total", "net", "first", "last", "last_side", "last_chg", "dates_up", "dates_down",
            "window_chg", "sessions"]
    if ev.empty:
        return pd.DataFrame(columns=cols)

    def fmt(d: pd.Series) -> str:
        return ", ".join(pd.Timestamp(x).strftime("%b %d") for x in d)

    g = ev.groupby("ticker")
    out = pd.DataFrame({
        "up": g["side"].apply(lambda s: int((s == 1).sum())),
        "down": g["side"].apply(lambda s: int((s == -1).sum())),
        "first": g["date"].min(),
        "last": g["date"].max(),
        "last_side": g["side"].last(),
        "last_chg": g["chg"].last(),
        "dates_up": g.apply(lambda d: fmt(d.loc[d["side"] == 1, "date"]), include_groups=False),
        "dates_down": g.apply(lambda d: fmt(d.loc[d["side"] == -1, "date"]), include_groups=False),
    })
    out["total"] = out["up"] + out["down"]
    out["net"] = out["up"] - out["down"]
    # price change across the window: last close at `end` vs the close before the window began
    first_c = moves[moves["date"] < start].groupby("ticker")["close"].last()
    last_c = moves[moves["date"] <= end].groupby("ticker")["close"].last()
    out["window_chg"] = (last_c / first_c - 1).reindex(out.index)
    out["sessions"] = int(m["date"].nunique())
    out = out.reset_index().sort_values(["total", "net", "last"], ascending=[False, False, False])
    return out[cols]


def repeat_groups(rep: pd.DataFrame, side: int, min_hits: int = 2, k: int = 6) -> pd.DataFrame:
    """Which sectors and industries the repeat movers come from.

    `rep` is repeat_counts output joined to sector and industry. Keeps names with at least `min_hits` moves on `side`
    (+1 breakouts, -1 breakdowns) and returns one row per sector/industry: names, moves, the top `k` tickers."""
    col = "up" if side == 1 else "down"
    r = rep[rep[col] >= min_hits].copy()
    cols = ["sector", "industry", "names", "moves", "tickers"]
    if r.empty:
        return pd.DataFrame(columns=cols)
    r[["sector", "industry"]] = r[["sector", "industry"]].fillna("Unknown")
    r = r.sort_values(col, ascending=False)
    g = r.groupby(["sector", "industry"], sort=False)
    out = pd.DataFrame({
        "names": g["ticker"].nunique(),
        "moves": g[col].sum(),
        "tickers": g.apply(lambda d: ", ".join(f"{t} ({n})" for t, n in zip(d["ticker"].head(k), d[col].head(k)))
                           + (f" +{len(d) - k}" if len(d) > k else ""), include_groups=False),
    }).reset_index()
    return out.sort_values(["names", "moves"], ascending=False)[cols]


EMA_SPANS = (10, 21, 50)


def ema_frames(panel: pd.DataFrame, spans: tuple[int, ...] = EMA_SPANS) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Wide closes (date × ticker) and an EMA frame per span (NaN until `span` closes exist)."""
    closes = panel.pivot_table(index="date", columns="ticker", values="close").sort_index()
    return closes, {n: closes.ewm(span=n, adjust=False, min_periods=n).mean() for n in spans}


def ema_status(closes: pd.DataFrame, emas: dict[int, pd.DataFrame], end: pd.Timestamp) -> pd.DataFrame:
    """Per ticker at `end`: above_{n} (bool, NaN if no EMA yet) and dist_{n} (% from the EMA)."""
    c = closes.loc[:pd.Timestamp(end)].iloc[-1]
    out = pd.DataFrame(index=closes.columns)
    for n, e in emas.items():
        ev = e.loc[:pd.Timestamp(end)].iloc[-1]
        out[f"above_{n}"] = (c > ev).where(ev.notna())
        out[f"dist_{n}"] = 100 * (c / ev - 1)
    return out


def pct_above(closes: pd.DataFrame, emas: dict[int, pd.DataFrame], tickers, start=None, end=None) -> pd.DataFrame:
    """Share (%) of `tickers` closing above each EMA, per session from `start` to `end` (names without an EMA yet are skipped)."""
    t = [x for x in tickers if x in closes.columns]
    c = closes.loc[start:end, t]
    out = pd.DataFrame(index=c.index)
    for n, e in emas.items():
        ev = e.loc[start:end, t]
        above = (c > ev).where(ev.notna())
        out[f"ema_{n}"] = 100 * above.sum(axis=1) / above.notna().sum(axis=1).replace(0, np.nan)
    return out
