"""Massive client (against a fake API with the real response shapes) and the universe screen."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fake_massive import HOLIDAY, FakeSession
from wr2 import universe as U
from wr2.data import massive as M


@pytest.fixture
def fake(tmp_path):
    sess = FakeSession()
    client = M.MassiveClient(key="test-key", cache_dir=tmp_path / "cache", session=sess)
    return sess, client


END = date(2026, 12, 11)


def test_403_and_missing_key_raise(tmp_path, monkeypatch):
    sess = FakeSession(fail_status=403)
    c = M.MassiveClient(key="test-key", cache_dir=tmp_path, session=sess)
    with pytest.raises(M.MassiveForbidden):
        c.grouped_daily(END)
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    with pytest.raises(M.MassiveForbidden):
        M.MassiveClient(cache_dir=tmp_path, session=sess)


def test_retries_on_429(tmp_path, monkeypatch):
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    sess = FakeSession(flaky=2)
    c = M.MassiveClient(key="test-key", cache_dir=tmp_path, session=sess)
    assert not c.grouped_daily(END).empty
    assert c.calls == 3


def test_grouped_bars_are_cached(fake):
    sess, c = fake
    df = c.grouped_daily(END)
    assert {"ticker", "open", "high", "low", "close", "volume", "vwap"} <= set(df.columns)
    n = len(sess.log)
    c.grouped_daily(END)
    assert len(sess.log) == n
    assert sess.log[0][1]["apiKey"] == "test-key" and sess.log[0][1]["adjusted"] == "true"


def test_sessions_skip_holidays(fake):
    _, c = fake
    days = c.sessions(END, 20)
    assert len(days) == 20 and days == sorted(days)
    assert date.fromisoformat(HOLIDAY) not in days
    assert all(d.weekday() < 5 for d in days)


def test_paged_stock_set(fake):
    sess, c = fake
    st = c.stock_set(types=("CS", "ADRC"))
    assert len(st) == 30 and set(st["type"]) == {"CS"}
    assert any(p.get("cursor") == "p2" for _, p in sess.log)
    n = len(sess.log)
    c.stock_set(types=("CS", "ADRC"))  # cached
    assert len(sess.log) == n


def test_details_and_sectors(fake):
    _, c = fake
    tick = c.stock_set()["ticker"].tolist()[:8]
    det = M.with_sectors(c.details(tick + ["NOPE"]))
    assert det.loc[det["ticker"] == tick[0], "sector"].item() == "Industrials"      # 3760 missiles
    assert det.loc[det["ticker"] == tick[1], "sector"].item() == "Information Technology"  # 7372 software
    assert det.loc[det["ticker"] == "NOPE", "sector"].item() == "Unknown"


@pytest.mark.parametrize("sic,sector", [("3760", "Industrials"), ("7372", "Information Technology"), ("2834", "Health Care"),
                                        ("6798", "Real Estate"), ("6022", "Financials"), ("1311", "Energy"),
                                        ("4911", "Utilities"), ("3711", "Consumer Discretionary"), (None, "Unknown")])
def test_sic_to_sector(sic, sector):
    assert M.sic_to_sector(sic) == sector


def test_stale_split_adjustment():
    p = pd.DataFrame({"date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]), "ticker": "ABC",
                      "open": [100.0, 102, 51], "high": [101.0, 103, 52], "low": [99.0, 101, 50], "close": [100.0, 102, 51],
                      "volume": [1e6, 1e6, 2e6], "vwap": [100.0, 102, 51]})
    splits = pd.DataFrame([{"ticker": "ABC", "execution_date": "2026-12-03", "split_from": 1, "split_to": 2}])
    fetched = {"2026-12-01": "2026-12-01", "2026-12-02": "2026-12-05", "2026-12-03": "2026-12-05"}
    out = M.adjust_stale_splits(p, splits, fetched)
    assert out["close"].tolist() == [50.0, 102.0, 51.0]   # only the row fetched before the split is rescaled
    assert out["volume"].tolist() == [2e6, 1e6, 2e6]


def test_last_completed_session():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    assert M.last_completed_session(datetime(2026, 12, 14, 10, 0, tzinfo=ny)) == date(2026, 12, 11)  # Monday morning
    assert M.last_completed_session(datetime(2026, 12, 11, 18, 0, tzinfo=ny)) == date(2026, 12, 11)  # Friday evening


def test_build_massive_end_to_end(fake):
    sess, c = fake
    params = U.UniverseParams(min_history=200, history_sessions=260, min_avg_dollar_volume=0, min_avg_volume=0)
    res, panel, spy = U.build_massive(params, client=c, asof=END)
    t = set(res.tickers())
    assert "SPY" not in t and "XLK" not in t and "ZZZW" not in t   # ETFs and the warrant are not CS/ADRC
    assert t <= set(sess.panel["ticker"])
    assert len(spy) >= 200 and spy["ticker"].eq("SPY").all()
    assert set(panel["ticker"]) == t and panel["sector"].ne("Unknown").all()
    counts = [n for _, n in res.funnel]
    assert counts == sorted(counts, reverse=True)
    assert res.source == "massive" and res.asof == "2026-12-11"


def test_state_uses_massive_and_falls_back(tmp_path, monkeypatch):
    from wr2 import state
    sess = FakeSession(n_tickers=25, n_days=300)
    monkeypatch.setenv("WR2_DATA", "massive")
    monkeypatch.setattr(M, "MassiveClient", lambda *a, **k: _Client(sess, tmp_path))
    s = state.load(U.UniverseParams(min_history=200, history_sessions=260, min_avg_dollar_volume=0, min_avg_volume=0))
    assert s.mode == "massive" and not s.notice and len(s.universe.universe) > 10
    assert len(s.regime) == len(s.market)
    from wr2 import market as MK
    closes = MK.wide(s.etfs)
    assert "ZZZW" not in closes and {"SPY", "DIA", "IYT", "TLT"} <= set(closes)
    assert s.breadth["issues"].max() == 25                       # stocks only: no ETFs or the warrant in breadth
    assert MK.weight_of_evidence(closes, s.breadth)["view"].iloc[-1] in {"RISK-ON", "MIXED", "RISK-OFF"}
    bad = FakeSession(fail_status=403)
    monkeypatch.setattr(M, "MassiveClient", lambda *a, **k: _Client(bad, tmp_path / "b"))
    s2 = state.load(U.UniverseParams())
    assert s2.mode == "demo" and "Massive pull failed" in s2.notice


_RealClient = M.MassiveClient


def _Client(sess, cache):
    return _RealClient(key="test-key", cache_dir=cache, session=sess)


# ── The screen itself ───────────────────────────────────────────────────────
def _fields(n=6):
    idx = [f"T{i}" for i in range(n)]
    return pd.DataFrame({"last_date": pd.Timestamp("2026-12-11"), "close": [5.0, 9.0, 20, 50, 120, 300][:n],
                         "sessions": [300, 300, 300, 100, 300, 300][:n], "avg_volume": [1e6, 6e5, 4e5, 2e6, 1e6, 3e6][:n],
                         "avg_dollar_volume": [5e6, 5.4e6, 8e6, 1e8, 1.2e8, 9e8][:n], "adr_pct": [6, 5, 4, 3, 2, 1.5][:n],
                         "rs_raw": [0.9, 1.0, 1.1, 1.2, 1.3, 1.4][:n], "rs_rating": np.nan, "sma50": 10.0, "sma200": 10.0,
                         "off_52w_high": [-0.5, -0.4, -0.3, -0.2, -0.1, -0.02][:n]}, index=idx)


def test_screen_edges():
    f = _fields()
    out, funnel = U.screen(f, U.UniverseParams(min_price=9, min_avg_volume=5e5, min_avg_dollar_volume=0, min_history=252))
    assert out["ticker"].tolist() == ["T1", "T4", "T5"]       # $9 passes, T2 fails volume, T3 fails history
    out, _ = U.screen(f, U.UniverseParams(min_price=0, min_avg_volume=0, min_avg_dollar_volume=0, min_history=0, max_names=2))
    assert out["ticker"].tolist() == ["T4", "T5"]
    out, _ = U.screen(f, U.UniverseParams(min_price=0, min_avg_volume=0, min_avg_dollar_volume=0, min_history=0,
                                          max_off_52w_high=0.15, exclude=["T5"], always_include=["T0"]))
    assert set(out["ticker"]) == {"T4", "T0"} and out.set_index("ticker").loc["T0", "reason"] == "always include"


def test_market_cap_unknown_kept():
    f = _fields()
    caps = pd.DataFrame({"ticker": ["T4", "T5"], "market_cap": [5e7, 5e9], "sector": ["A", "B"]})
    out, _ = U.screen(f, U.UniverseParams(min_price=0, min_avg_volume=0, min_avg_dollar_volume=0, min_history=0,
                                          min_market_cap=1e8), caps=caps)
    assert "T4" not in set(out["ticker"]) and {"T5", "T0", "T1"} <= set(out["ticker"])


def test_rs_rating_ranks_among_screened_stocks():
    f = _fields()
    out, _ = U.screen(f, U.UniverseParams(min_price=0, min_avg_volume=0, min_avg_dollar_volume=0, min_history=0))
    r = out.set_index("ticker")["rs_rating"]
    assert r["T5"] == 99 and r["T0"] < r["T5"] and r.between(1, 99).all()


def test_screen_fields_from_panel(panel):
    f = U.screen_fields(panel, 20)
    g = panel[panel["ticker"] == f.index[0]].sort_values("date")
    assert f.iloc[0]["close"] == pytest.approx(g["close"].iloc[-1])
    assert f.iloc[0]["avg_dollar_volume"] == pytest.approx((g["close"] * g["volume"]).tail(20).mean())
    assert f.iloc[0]["off_52w_high"] <= 0


def test_params_roundtrip_and_unknown_key(tmp_path):
    p = U.UniverseParams(min_price=12.5, always_include=["nvda", " tsm "], above_sma200=True, min_market_cap=3e8)
    path = tmp_path / "u.toml"
    path.write_text(U.dump_params(p))
    q = U.load_params(path)
    assert q.min_price == 12.5 and q.above_sma200 and q.min_market_cap == 3e8 and q.always_include == ["NVDA", "TSM"]
    with pytest.raises(ValueError):
        U.UniverseParams.from_dict({"liquidity": {"min_prce": 5}})


def test_repo_config_loads():
    assert U.load_params() == U.load_params(U.DEFAULT_CONFIG)
