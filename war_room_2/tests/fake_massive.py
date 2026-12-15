"""A stand-in for the Massive REST API, shaped like the real responses (checked live on Dec 13 2026)."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from wr2.data.demo import make_market, make_panel

HOLIDAY = "2026-11-26"  # Thanksgiving: the real API returns no results


class Resp:
    def __init__(self, status: int, data=None, text: str = ""):
        self.status_code, self._data, self.text = status, data, text

    def json(self):
        return self._data


def fake_market(n_tickers: int = 30, n_days: int = 300):
    panel = make_panel(n_tickers=n_tickers, n_days=n_days)
    spy = make_market(n_days=n_days).drop(columns=["market_ret"])
    spy["vwap"] = (spy["high"] + spy["low"] + spy["close"]) / 3
    etf = spy.assign(ticker="XLK", close=spy["close"] / 3, open=spy["open"] / 3, high=spy["high"] / 3,
                     low=spy["low"] / 3, vwap=spy["vwap"] / 3)
    wt = panel[panel["ticker"] == panel["ticker"].iloc[0]].assign(ticker="ZZZW")  # a warrant: liquid but not a stock
    from wr2.data.demo import make_etfs

    tape = make_etfs(n_days=n_days)
    tape = tape[~tape["ticker"].isin(["SPY", "XLK"])].drop(columns=["name"])
    allp = pd.concat([panel.drop(columns=["sector"]), spy, etf, wt, tape], ignore_index=True)
    allp = allp[allp["date"] != pd.Timestamp(HOLIDAY)]
    return allp, panel


class FakeSession:
    """Routes GET requests the way api.massive.com would."""

    def __init__(self, n_tickers: int = 30, n_days: int = 300, splits=None, fail_status: int | None = None,
                 flaky: int = 0):
        self.bars, self.panel = fake_market(n_tickers, n_days)
        self.by_date = {d.date().isoformat(): g for d, g in self.bars.groupby("date")}
        stocks = sorted(self.panel["ticker"].unique())
        sics = ["3760", "7372", "2834", "6022", "1311", "4911", "6798", "5812"]
        self.ref = [{"ticker": t, "name": f"{t} Holdings Inc.", "market": "stocks", "locale": "us",
                     "primary_exchange": "XNAS" if i % 3 else "XNYS", "type": "CS", "active": True} for i, t in enumerate(stocks)]
        self.details = {t: {"ticker": t, "name": f"{t} Holdings Inc.", "market_cap": 1e8 * (i + 1),
                            "sic_code": sics[i % len(sics)], "sic_description": "X", "weighted_shares_outstanding": 1e7}
                        for i, t in enumerate(stocks)}
        self.splits = splits or []
        self.fail_status, self.flaky = fail_status, flaky
        self.log: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        params = dict(params or {})
        u = urlparse(url)
        params.update({k: v[0] for k, v in parse_qs(u.query).items()})
        self.log.append((u.path, params))
        if self.fail_status:
            return Resp(self.fail_status, text='{"status":"NOT_AUTHORIZED"}')
        if self.flaky > 0:
            self.flaky -= 1
            return Resp(429, text="slow down")
        if params.get("apiKey") != "test-key":
            return Resp(401, text='{"status":"ERROR","error":"Unknown API Key"}')
        path = u.path
        if path.startswith("/v2/aggs/grouped/locale/us/market/stocks/"):
            d = path.rsplit("/", 1)[-1]
            g = self.by_date.get(d)
            if g is None or d == HOLIDAY:
                return Resp(200, {"queryCount": 0, "resultsCount": 0, "adjusted": True, "status": "OK"})
            rows = [{"T": r.ticker, "v": float(r.volume), "vw": float(r.vwap), "o": float(r.open), "c": float(r.close),
                     "h": float(r.high), "l": float(r.low), "t": 1797037200000, "n": 100} for r in g.itertuples()]
            return Resp(200, {"queryCount": len(rows), "resultsCount": len(rows), "adjusted": True, "results": rows,
                              "status": "OK"})
        if path == "/v3/reference/tickers":
            if params.get("cursor") == "p2":  # the real cursor carries the original filters
                return Resp(200, {"results": self.ref[15:], "status": "OK", "count": len(self.ref) - 15})
            if params.get("type") != "CS":
                return Resp(200, {"results": [], "status": "OK", "count": 0})
            return Resp(200, {"results": self.ref[:15], "status": "OK", "count": 15,
                              "next_url": "https://api.massive.com/v3/reference/tickers?cursor=p2"})
        if path.startswith("/v3/reference/tickers/"):
            t = path.rsplit("/", 1)[-1]
            if t not in self.details:
                return Resp(404, text='{"status":"NOT_FOUND"}')
            return Resp(200, {"results": self.details[t], "status": "OK"})
        if path == "/v3/reference/splits":
            return Resp(200, {"results": self.splits, "status": "OK"})
        return Resp(404, text="no route")


_ = np
