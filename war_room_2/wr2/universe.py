"""The trading universe, screened from Massive instead of a CSV.

Parameters live in war_room_2/universe.toml (edit it, or change them on the Universe page and
download the new file). The screen runs on the whole US market's daily bars:

    every symbol with bars on the last session
      -> common stocks and ADRs (type CS, ADRC) on the chosen exchanges
      -> enough history -> price band -> average share volume -> average dollar volume
      -> market cap (optional) -> RS rating, 50/200-day, 52-week high, ADR% (all optional)
      -> top N by dollar volume (optional) -> plus the always-include list

Run from the command line:

    python -m wr2.universe                         # Massive, with MASSIVE_API_KEY set
    python -m wr2.universe --demo                  # synthetic market, no key needed
    python -m wr2.universe --asof 2026-06-30       # a past date (point-in-time stock list)

It writes data/universe/universe.parquet, tickers.txt and funnel.json under war_room_2/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "universe.toml"
DEFAULT_OUT = ROOT / "data" / "universe"


@dataclass
class UniverseParams:
    # instruments
    types: list[str] = field(default_factory=lambda: ["CS", "ADRC"])
    exchanges: list[str] = field(default_factory=lambda: ["XNYS", "XNAS", "XASE"])
    # liquidity
    min_price: float = 9.0
    max_price: float = 0.0
    avg_window: int = 20
    min_avg_volume: float = 500_000
    min_avg_dollar_volume: float = 20_000_000
    min_history: int = 252
    min_market_cap: float = 0.0
    # trend filters: 0 or false switches each one off
    min_rs_rating: int = 0
    above_sma50: bool = False
    above_sma200: bool = False
    max_off_52w_high: float = 0.0
    min_adr_pct: float = 0.0
    # list shaping
    max_names: int = 0
    always_include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    history_sessions: int = 300

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "UniverseParams":
        names = {f.name for f in fields(cls)}
        flat: dict = {}
        for k, v in d.items():
            if isinstance(v, dict):  # TOML sections
                flat.update(v)
            else:
                flat[k] = v
        unknown = set(flat) - names
        if unknown:
            raise ValueError(f"unknown universe parameter(s): {sorted(unknown)}")
        p = cls(**flat)
        p.always_include = [t.strip().upper() for t in p.always_include if t.strip()]
        p.exclude = [t.strip().upper() for t in p.exclude if t.strip()]
        return p


SECTIONS = {
    "instruments": ["types", "exchanges"],
    "liquidity": ["min_price", "max_price", "avg_window", "min_avg_volume", "min_avg_dollar_volume", "min_history",
                  "min_market_cap"],
    "trend": ["min_rs_rating", "above_sma50", "above_sma200", "max_off_52w_high", "min_adr_pct"],
    "list": ["max_names", "always_include", "exclude", "history_sessions"],
}


def load_params(path: Path | str | None = None) -> UniverseParams:
    import tomllib

    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        return UniverseParams()
    return UniverseParams.from_dict(tomllib.loads(path.read_text()))


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):_}" if abs(int(v)) >= 10_000 else str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):_.1f}" if float(v).is_integer() and abs(v) >= 10_000 else repr(float(v))
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(json.dumps(str(x)) for x in v) + "]"
    return json.dumps(str(v))


NOTES = {
    "types": "Massive ticker types: CS common stock, ADRC ADR (ETF is left out on purpose)",
    "exchanges": "primary exchange MIC codes; [] = any (XNYS NYSE, XNAS Nasdaq, XASE NYSE American)",
    "min_price": "last close at least this (Luk screens use $9 in the positive-skew pipeline)",
    "max_price": "0 = no cap",
    "avg_window": "sessions used for the averages below",
    "min_avg_volume": "average daily shares",
    "min_avg_dollar_volume": "average daily close x volume",
    "min_history": "sessions of bars needed (252 = a year, for the RS rating and 52-week high)",
    "min_market_cap": "dollars; 0 = off. Unknown caps are kept and flagged",
    "min_rs_rating": "IBD-style 1-99 percentile among the stocks with a full history; 0 = off",
    "above_sma50": "close above its 50-day average",
    "above_sma200": "close above its 200-day average",
    "max_off_52w_high": "fraction, e.g. 0.25 keeps names within 25% of the 52-week high; 0 = off",
    "min_adr_pct": "average daily range %, e.g. 3.5; 0 = off",
    "max_names": "keep the N most liquid after every filter; 0 = all",
    "always_include": "tickers kept whatever the filters say, e.g. [\"NVDA\", \"TSM\"]",
    "exclude": "tickers never included",
    "history_sessions": "sessions of daily bars to pull (one Massive call each, cached)",
}


def dump_params(p: UniverseParams) -> str:
    d = p.to_dict()
    lines = ["# War Room 2.0 universe screen, read by wr2/universe.py and the Universe page.",
             "# Every filter runs on Massive's daily bars for the whole US market. 0 or false switches a filter off.", ""]
    for sec, keys in SECTIONS.items():
        lines.append(f"[{sec}]")
        for k in keys:
            lines.append(f"{k} = {_toml_value(d[k])}".ljust(44) + f"# {NOTES[k]}")
        lines.append("")
    return "\n".join(lines)


# ── Screen fields, from a long OHLCV panel ──────────────────────────────────
def screen_fields(panel: pd.DataFrame, avg_window: int = 20) -> pd.DataFrame:
    """One row per ticker, as of each ticker's last bar. Pure function: no network."""
    p = panel.sort_values(["ticker", "date"])
    g = p.groupby("ticker", sort=False)
    dv = p["close"] * p["volume"]
    tail = p.assign(dv=dv, rng=p["high"] / p["low"] - 1).groupby("ticker", sort=False).tail(avg_window)
    tg = tail.groupby("ticker", sort=False)
    last = g.tail(1).set_index("ticker")
    out = pd.DataFrame({
        "last_date": last["date"],
        "close": last["close"],
        "sessions": g.size(),
        "avg_volume": tg["volume"].mean(),
        "avg_dollar_volume": tg["dv"].mean(),
        "adr_pct": tg["rng"].mean() * 100,
    })

    def nth_back(k: int) -> pd.Series:
        return g["close"].apply(lambda s: s.iloc[-1 - k] if len(s) > k else np.nan)

    c = out["close"]
    out["rs_raw"] = 0.4 * c / nth_back(63) + 0.2 * c / nth_back(126) + 0.2 * c / nth_back(189) + 0.2 * c / nth_back(252)
    out["rs_rating"] = (out["rs_raw"].rank(pct=True) * 98 + 1).round()
    out["sma50"] = g["close"].apply(lambda s: s.iloc[-50:].mean() if len(s) >= 50 else np.nan)
    out["sma200"] = g["close"].apply(lambda s: s.iloc[-200:].mean() if len(s) >= 200 else np.nan)
    hi = g["high"].apply(lambda s: s.iloc[-252:].max())
    out["off_52w_high"] = c / hi - 1
    return out


@dataclass
class MarketTape:
    """The market-view inputs that come free with the same pull: ETF bars and whole-market breadth."""
    etfs: pd.DataFrame
    breadth: pd.DataFrame
    monitor: pd.DataFrame = field(default_factory=pd.DataFrame)   # Stockbee Market Monitor (whole market)


@dataclass
class ScreenResult:
    universe: pd.DataFrame
    funnel: list[tuple[str, int]]
    params: UniverseParams
    asof: str
    source: str
    tape: MarketTape | None = None

    def tickers(self) -> list[str]:
        return self.universe["ticker"].tolist()


def screen(fields_df: pd.DataFrame, params: UniverseParams, stocks: pd.DataFrame | None = None,
           caps: pd.DataFrame | None = None, asof: pd.Timestamp | None = None) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Apply the parameters. stocks: ticker, type, primary_exchange (None = every row counts as a stock).
    caps: ticker, market_cap, sector, name (optional)."""
    f = fields_df.copy()
    f.index.name = "ticker"
    asof = asof if asof is not None else f["last_date"].max()
    funnel: list[tuple[str, int]] = []

    def step(name: str, mask) -> None:
        nonlocal f
        f = f[mask.reindex(f.index).fillna(False).astype(bool)] if isinstance(mask, pd.Series) else f[mask]
        funnel.append((name, len(f)))

    funnel.append(("Symbols with bars", len(f)))
    step("Traded on the last session", f["last_date"] == asof)
    if stocks is not None:
        st = stocks.drop_duplicates("ticker").set_index("ticker")
        f = f.join(st[["type", "primary_exchange"] + (["name"] if "name" in st else [])], how="left")
        step("Stocks and ADRs" if set(params.types) == {"CS", "ADRC"} else "Chosen types", f["type"].isin(params.types))
        if params.exchanges:
            step("On the chosen exchanges", f["primary_exchange"].isin(params.exchanges))
    if params.exclude:
        step("Not on the exclude list", ~f.index.isin(params.exclude))
    step(f"{params.min_history}+ sessions of history", f["sessions"] >= params.min_history)
    # RS rating is a percentile among the stocks that made it this far, not among ETFs, warrants and units
    f["rs_rating"] = (f["rs_raw"].rank(pct=True) * 98 + 1).round()
    band = f["close"] >= params.min_price
    if params.max_price > 0:
        band &= f["close"] <= params.max_price
    step(f"Price ${params.min_price:g}" + (f" to ${params.max_price:g}" if params.max_price > 0 else " and up"), band)
    step(f"Avg volume {params.min_avg_volume / 1e3:,.0f}K+", f["avg_volume"] >= params.min_avg_volume)
    step(f"Avg $ volume ${params.min_avg_dollar_volume / 1e6:,.0f}M+", f["avg_dollar_volume"] >= params.min_avg_dollar_volume)
    if caps is not None and not caps.empty:
        cp = caps.drop_duplicates("ticker").set_index("ticker")
        f = f.join(cp[[c for c in ["market_cap", "sector", "industry", "name"] if c in cp and c not in f]], how="left")
    if params.min_market_cap > 0:
        mc = f.get("market_cap", pd.Series(np.nan, index=f.index))
        step(f"Market cap ${params.min_market_cap / 1e6:,.0f}M+ (unknown kept)", mc.isna() | (mc >= params.min_market_cap))
    if params.min_rs_rating > 0:
        step(f"RS rating {params.min_rs_rating}+", f["rs_rating"] >= params.min_rs_rating)
    if params.above_sma50:
        step("Above the 50-day", f["close"] > f["sma50"])
    if params.above_sma200:
        step("Above the 200-day", f["close"] > f["sma200"])
    if params.max_off_52w_high > 0:
        step(f"Within {params.max_off_52w_high:.0%} of 52-week high", f["off_52w_high"] >= -params.max_off_52w_high)
    if params.min_adr_pct > 0:
        step(f"ADR {params.min_adr_pct:g}%+", f["adr_pct"] >= params.min_adr_pct)
    if params.max_names > 0 and len(f) > params.max_names:
        f = f.sort_values("avg_dollar_volume", ascending=False).head(params.max_names)
        funnel.append((f"Top {params.max_names} by $ volume", len(f)))
    f = f.assign(reason="screen")
    extra = [t for t in params.always_include if t not in f.index and t in fields_df.index]
    if extra:
        add = fields_df.loc[extra].copy()
        add.index.name = "ticker"
        f = pd.concat([f, add.assign(reason="always include")])
        funnel.append(("Plus always-include", len(f)))
    for col in ("sector", "industry"):
        if col not in f:
            f[col] = "Unknown"
        f[col] = f[col].fillna("Unknown")
    out = f.reset_index().sort_values("ticker").reset_index(drop=True)
    return out, funnel


# ── Builders ────────────────────────────────────────────────────────────────
def build_demo(params: UniverseParams, n_tickers: int = 300, n_days: int | None = None):
    """Screen the synthetic market. Returns (ScreenResult, full panel, market bars)."""
    from .data import demo

    n_days = n_days or max(params.history_sessions, 300)
    panel = demo.make_panel(n_tickers=n_tickers, n_days=n_days)
    market = demo.make_market(n_days=n_days)
    flds = screen_fields(panel, params.avg_window)
    sec = panel.groupby("ticker")["sector"].first()
    ind = panel.groupby("ticker")["industry"].first() if "industry" in panel else sec
    rng = np.random.default_rng(5)
    caps = pd.DataFrame({"ticker": sec.index, "sector": sec.values, "industry": ind.reindex(sec.index).values,
                         "market_cap": flds.loc[sec.index, "close"].to_numpy() * rng.uniform(5e6, 5e8, len(sec))})
    stocks = pd.DataFrame({"ticker": sec.index, "type": "CS", "primary_exchange": "XNAS"})
    uni, funnel = screen(flds, params, stocks, caps)
    from .market import breadth, market_monitor

    tape = MarketTape(etfs=demo.make_etfs(n_days=n_days), breadth=breadth(panel), monitor=market_monitor(panel))
    res = ScreenResult(uni, funnel, params, str(pd.Timestamp(flds["last_date"].max()).date()), "demo", tape)
    return res, panel, market


def build_massive(params: UniverseParams, client=None, asof: date | None = None,
                  progress: Callable[[str, int, int], None] | None = None):
    """Screen the whole US market from Massive. Returns (ScreenResult, universe panel, SPY bars)."""
    from .data import massive

    client = client or massive.MassiveClient()
    end = asof or massive.last_completed_session()
    sessions = max(params.history_sessions, params.min_history + 5, 260)
    say = progress or (lambda *a: None)
    full = client.load_panel(end=end, sessions=sessions, progress=lambda i, n: say("Daily bars", i, n))
    if full.empty:
        raise massive.MassiveError("no daily bars returned")
    say("Stock list", 0, 1)
    stocks = client.stock_set(asof=asof, types=params.types)
    say("Stock list", 1, 1)
    flds = screen_fields(full, params.avg_window)
    # Details (cap, SIC) only for names that already pass type, price and liquidity: cached a week
    pre, _ = screen(flds, UniverseParams(types=params.types, exchanges=params.exchanges, min_price=params.min_price,
                                         max_price=params.max_price, avg_window=params.avg_window,
                                         min_avg_volume=params.min_avg_volume,
                                         min_avg_dollar_volume=params.min_avg_dollar_volume,
                                         min_history=params.min_history, exclude=params.exclude), stocks)
    need = sorted(set(pre["ticker"]) | {t for t in params.always_include if t in flds.index})
    det = client.details(need, progress=lambda i, n: say("Company details", i, n))
    caps = massive.with_sectors(det)
    uni, funnel = screen(flds, params, stocks, caps)
    asof_s = str(pd.Timestamp(flds["last_date"].max()).date())
    keep = set(uni["ticker"])
    panel = full[full["ticker"].isin(keep)].merge(uni[["ticker", "sector", "industry"]], on="ticker", how="left")
    spy = full[full["ticker"] == "SPY"].copy()
    from .market import MARKET_ETFS, breadth, market_monitor

    say("Market breadth", 0, 1)
    stock_rows = full[full["ticker"].isin(set(stocks["ticker"]))]
    tape = MarketTape(etfs=full[full["ticker"].isin(MARKET_ETFS)].copy(), breadth=breadth(stock_rows),
                      monitor=market_monitor(stock_rows))
    say("Market breadth", 1, 1)
    return ScreenResult(uni, funnel, params, asof_s, "massive", tape), panel, spy


def save(res: ScreenResult, out_dir: Path | str = DEFAULT_OUT) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "universe.tmp.parquet"
    res.universe.to_parquet(tmp, index=False)
    os.replace(tmp, out / "universe.parquet")
    (out / "tickers.tmp").write_text("\n".join(res.tickers()) + "\n")
    os.replace(out / "tickers.tmp", out / "tickers.txt")
    meta = {"asof": res.asof, "source": res.source, "count": len(res.universe), "funnel": res.funnel,
            "params": res.params.to_dict()}
    (out / "funnel.tmp").write_text(json.dumps(meta, indent=2))
    os.replace(out / "funnel.tmp", out / "funnel.json")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Screen the War Room 2.0 universe")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--asof", help="YYYY-MM-DD (default: last completed session)")
    ap.add_argument("--demo", action="store_true", help="use the synthetic market (no key needed)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    params = load_params(a.config)
    if a.demo:
        res, _, _ = build_demo(params)
    else:
        def prog(stage, i, n):
            if n and (i == n or i % 25 == 0):
                print(f"  {stage}: {i}/{n}", file=sys.stderr)

        res, _, _ = build_massive(params, asof=date.fromisoformat(a.asof) if a.asof else None, progress=prog)
    path = save(res, a.out)
    print(f"Universe as of {res.asof} ({res.source}): {len(res.universe)} names -> {path}")
    for name, n in res.funnel:
        print(f"  {n:>6,}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
