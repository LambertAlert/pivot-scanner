"""Massive API client (Starter plan) with an on-disk cache.

What it pulls, and what each costs:

    grouped_daily(date)     every US stock and ETF for one session        1 call per session
    stock_set(asof)         active common stocks + ADRs (type CS, ADRC)   ~10 paged calls, cached 7 days
    details(tickers)        market cap, SIC code, name per ticker         1 call per ticker, cached 7 days
    splits(start, end)      splits between two dates                      1 to 3 paged calls

A 300-session history is 300 grouped calls the first time, then one new call a day.
Field names were checked against the live API: grouped bars return T, o, h, l, c, v, vw, n, t;
ticker details return market_cap, sic_code, sic_description, weighted_shares_outstanding.

Split handling: grouped bars come back split-adjusted as of the moment they are fetched. A file
fetched before a later split is stale for that ticker, so load_panel() rescales cached rows dated
before each split's execution date when the file was fetched before that date.

Keys: set MASSIVE_API_KEY (Streamlit secrets on Community Cloud, a repo secret in Actions).
Never commit the cache folder: it holds licensed data. It lives under war_room_2/data/, which
.gitignore excludes.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

BASE_URL = "https://api.massive.com"
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache"


class MassiveError(RuntimeError):
    pass


class MassiveForbidden(MassiveError):
    """403: the key is missing, wrong, or the plan does not cover this request."""


def api_key() -> str | None:
    return os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")


def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, default=str))
    os.replace(tmp, path)


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def last_completed_session(now: datetime | None = None) -> date:
    """The latest weekday whose regular session has closed (17:00 New York time, for the 15-minute delay)."""
    from zoneinfo import ZoneInfo

    now = now or datetime.now(ZoneInfo("America/New_York"))
    d = now.date() if now.hour >= 17 else now.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


class MassiveClient:
    def __init__(self, key: str | None = None, cache_dir: Path | str | None = None, base_url: str = BASE_URL,
                 timeout: float = 30.0, max_retries: int = 4, session=None):
        self.key = key or api_key()
        if not self.key:
            raise MassiveForbidden("MASSIVE_API_KEY is not set")
        self.cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        if session is None:
            import requests

            session = requests.Session()
        self.http = session
        self.calls = 0

    # ── HTTP ────────────────────────────────────────────────────────────────
    def get(self, path_or_url: str, params: dict | None = None) -> dict:
        url = path_or_url if path_or_url.startswith("http") else self.base_url + path_or_url
        params = dict(params or {})
        params["apiKey"] = self.key
        for attempt in range(self.max_retries + 1):
            self.calls += 1
            r = self.http.get(url, params=params, timeout=self.timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                raise MassiveForbidden(f"{r.status_code} for {url.split('?')[0]}: {r.text[:200]}")
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 20))
                continue
            raise MassiveError(f"{r.status_code} for {url.split('?')[0]}: {r.text[:200]}")
        raise MassiveError("unreachable")

    def paged(self, path: str, params: dict | None = None, max_pages: int = 200) -> list[dict]:
        """Follow next_url until the last page."""
        out: list[dict] = []
        data = self.get(path, params)
        for _ in range(max_pages):
            out.extend(data.get("results") or [])
            nxt = data.get("next_url")
            if not nxt:
                break
            data = self.get(nxt)
        return out

    # ── Grouped daily bars ──────────────────────────────────────────────────
    def _grouped_path(self, d: date) -> Path:
        return self.cache / "grouped" / f"{d.isoformat()}.parquet"

    def _fetch_log(self) -> dict:
        p = self.cache / "grouped" / "fetched.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def grouped_daily(self, d: date, refresh: bool = False) -> pd.DataFrame:
        """All US stocks and ETFs for one session. An empty frame means no session (a holiday)."""
        path = self._grouped_path(d)
        if path.exists() and not refresh:
            return pd.read_parquet(path)
        data = self.get(f"/v2/aggs/grouped/locale/us/market/stocks/{d.isoformat()}", {"adjusted": "true"})
        rows = data.get("results") or []
        df = pd.DataFrame(rows, columns=["T", "o", "h", "l", "c", "v", "vw", "n"]) if rows else \
            pd.DataFrame(columns=["T", "o", "h", "l", "c", "v", "vw", "n"])
        df = df.rename(columns={"T": "ticker", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume",
                                "vw": "vwap", "n": "trades"})
        if df.empty and (date.today() - d).days <= 3:
            return df  # may just not be published yet: do not cache it as a holiday
        _atomic_write_parquet(path, df)
        log = self._fetch_log()
        log[d.isoformat()] = date.today().isoformat()
        _atomic_write_json(self.cache / "grouped" / "fetched.json", log)
        return df

    def sessions(self, end: date, n: int, progress: Callable[[int, int], None] | None = None) -> list[date]:
        """The last n sessions up to end, fetching (and caching) each day's bars; holidays are skipped."""
        out: list[date] = []
        d = end
        tries = 0
        while len(out) < n and tries < n * 2 + 30:
            if d.weekday() < 5:
                if not self.grouped_daily(d).empty:
                    out.append(d)
                    if progress:
                        progress(len(out), n)
            d -= timedelta(days=1)
            tries += 1
        return sorted(out)

    # ── Reference data ──────────────────────────────────────────────────────
    def stock_set(self, asof: date | None = None, types: Iterable[str] = ("CS", "ADRC"), max_age_days: int = 7) -> pd.DataFrame:
        """Active tickers of the given types (point in time when asof is given)."""
        types = tuple(types)
        key = f"stocks_{'-'.join(types)}_{asof.isoformat() if asof else 'latest'}.json"
        path = self.cache / "reference" / key
        if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
            return pd.DataFrame(json.loads(path.read_text()))
        rows = []
        for t in types:
            params = {"market": "stocks", "type": t, "active": "true", "limit": 1000}
            if asof:
                params["date"] = asof.isoformat()
            for r in self.paged("/v3/reference/tickers", params):
                rows.append({"ticker": r.get("ticker"), "name": r.get("name"), "type": r.get("type"),
                             "primary_exchange": r.get("primary_exchange")})
        _atomic_write_json(path, rows)
        return pd.DataFrame(rows, columns=["ticker", "name", "type", "primary_exchange"])

    def details(self, tickers: Iterable[str], max_age_days: int = 7, workers: int = 8,
                progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
        """Market cap, SIC and name for each ticker; cached per ticker, fetched in parallel."""
        tickers = list(dict.fromkeys(tickers))
        path = self.cache / "reference" / "details.json"
        store = json.loads(path.read_text()) if path.exists() else {}
        now = time.time()
        todo = [t for t in tickers if t not in store or now - store[t].get("_at", 0) > max_age_days * 86400]

        def one(t: str):
            try:
                r = self.get(f"/v3/reference/tickers/{t}").get("results") or {}
            except MassiveForbidden:
                raise
            except MassiveError:
                r = {}
            return t, {"market_cap": r.get("market_cap"), "sic_code": r.get("sic_code"),
                       "sic_description": r.get("sic_description"), "name": r.get("name"),
                       "shares": r.get("weighted_shares_outstanding"), "_at": now}

        done = 0
        if todo:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for t, rec in ex.map(one, todo):
                    store[t] = rec
                    done += 1
                    if progress:
                        progress(done, len(todo))
            _atomic_write_json(path, store)
        rows = [{"ticker": t, **{k: v for k, v in store.get(t, {}).items() if k != "_at"}} for t in tickers]
        return pd.DataFrame(rows, columns=["ticker", "market_cap", "sic_code", "sic_description", "name", "shares"])

    def splits(self, start: date, end: date) -> pd.DataFrame:
        rows = self.paged("/v3/reference/splits", {"execution_date.gte": start.isoformat(),
                                                    "execution_date.lte": end.isoformat(), "limit": 1000})
        return pd.DataFrame(rows, columns=["ticker", "execution_date", "split_from", "split_to"])

    # ── Panel ───────────────────────────────────────────────────────────────
    def load_panel(self, end: date | None = None, sessions: int = 300, tickers: Iterable[str] | None = None,
                   progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
        """Long OHLCV panel (date, ticker, open, high, low, close, volume, vwap) for the last `sessions` sessions."""
        end = end or last_completed_session()
        days = self.sessions(end, sessions, progress)
        keep = set(tickers) if tickers is not None else None
        frames = []
        for d in days:
            df = pd.read_parquet(self._grouped_path(d))
            if keep is not None:
                df = df[df["ticker"].isin(keep)]
            frames.append(df.assign(date=pd.Timestamp(d)))
        panel = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if panel.empty:
            return panel
        panel = adjust_stale_splits(panel, self.splits(days[0], date.today()), self._fetch_log())
        panel["vwap"] = panel["vwap"].fillna((panel["high"] + panel["low"] + panel["close"]) / 3)
        cols = ["date", "ticker", "open", "high", "low", "close", "volume", "vwap"]
        return panel[cols].sort_values(["ticker", "date"]).reset_index(drop=True)


def adjust_stale_splits(panel: pd.DataFrame, splits: pd.DataFrame, fetched: dict) -> pd.DataFrame:
    """Rescale rows fetched before a split that happened after their date.

    Price factor = split_from / split_to (a 2-for-1 split halves earlier prices); volume gets the inverse.
    """
    if splits is None or splits.empty:
        return panel
    p = panel.copy()
    fetched_on = pd.to_datetime(p["date"].dt.strftime("%Y-%m-%d").map(fetched).fillna("1900-01-01"))
    for _, s in splits.iterrows():
        if not s["split_to"] or not s["split_from"]:
            continue
        ex = pd.Timestamp(s["execution_date"])
        m = (p["ticker"] == s["ticker"]) & (p["date"] < ex) & (fetched_on < ex)
        if m.any():
            f = float(s["split_from"]) / float(s["split_to"])
            for c in ["open", "high", "low", "close", "vwap"]:
                p.loc[m, c] = p.loc[m, c] * f
            p.loc[m, "volume"] = p.loc[m, "volume"] / f
    return p


# ── SIC code to sector ──────────────────────────────────────────────────────
_SIC = [
    (100, 999, "Materials"), (1000, 1299, "Materials"), (1300, 1399, "Energy"), (1400, 1499, "Materials"),
    (1500, 1799, "Industrials"), (2000, 2199, "Consumer Staples"), (2200, 2399, "Consumer Discretionary"),
    (2400, 2499, "Materials"), (2500, 2599, "Consumer Discretionary"), (2600, 2699, "Materials"),
    (2700, 2799, "Communication Services"), (2800, 2829, "Materials"), (2830, 2836, "Health Care"),
    (2837, 2899, "Materials"), (2900, 2999, "Energy"), (3000, 3299, "Materials"), (3300, 3399, "Materials"),
    (3400, 3569, "Industrials"), (3570, 3579, "Information Technology"), (3580, 3599, "Industrials"),
    (3600, 3669, "Information Technology"), (3670, 3679, "Information Technology"), (3680, 3699, "Information Technology"),
    (3700, 3799, "Industrials"), (3711, 3711, "Consumer Discretionary"), (3800, 3839, "Industrials"),
    (3840, 3851, "Health Care"), (3852, 3899, "Industrials"), (3900, 3999, "Consumer Discretionary"),
    (4000, 4799, "Industrials"), (4800, 4899, "Communication Services"), (4900, 4999, "Utilities"),
    (5000, 5199, "Industrials"), (5200, 5399, "Consumer Discretionary"), (5400, 5499, "Consumer Staples"),
    (5500, 5999, "Consumer Discretionary"), (6000, 6499, "Financials"), (6500, 6599, "Real Estate"),
    (6700, 6797, "Financials"), (6798, 6798, "Real Estate"), (6799, 6799, "Financials"),
    (7000, 7299, "Consumer Discretionary"), (7300, 7369, "Industrials"), (7370, 7379, "Information Technology"),
    (7380, 7799, "Industrials"), (7800, 7999, "Communication Services"), (8000, 8099, "Health Care"),
    (8100, 8999, "Industrials"),
]


def sic_to_sector(sic) -> str:
    """Map a SIC code to one of the 11 GICS-style sectors (narrowest matching range wins)."""
    try:
        code = int(str(sic)[:4])
    except (TypeError, ValueError):
        return "Unknown"
    best, width = "Unknown", 10 ** 9
    for lo, hi, name in _SIC:
        if lo <= code <= hi and hi - lo < width:
            best, width = name, hi - lo
    return best


def with_sectors(df: pd.DataFrame) -> pd.DataFrame:
    """Adds sector (from the SIC code) and industry (the SIC description, title case)."""
    out = df.copy()
    out["sector"] = out["sic_code"].map(sic_to_sector) if "sic_code" in out else "Unknown"
    desc = out["sic_description"] if "sic_description" in out else pd.Series(None, index=out.index, dtype=object)
    out["industry"] = desc.fillna("").astype(str).str.strip().str.title().replace("", "Unknown")
    return out


__all__ = ["MassiveClient", "MassiveError", "MassiveForbidden", "adjust_stale_splits", "api_key",
           "last_completed_session", "sic_to_sector", "with_sectors"]
