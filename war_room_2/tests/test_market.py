"""Market view and CMT maths, checked on hand-built series."""

import numpy as np
import pandas as pd
import pytest

from wr2 import market as MK

D = pd.bdate_range("2025-01-01", periods=300)


def _panel(closes: dict) -> pd.DataFrame:
    rows = []
    for t, c in closes.items():
        c = np.asarray(c, float)
        rows.append(pd.DataFrame({"date": D[:len(c)], "ticker": t, "open": c, "high": c * 1.001, "low": c * 0.999,
                                  "close": c, "volume": 1e6}))
    return pd.concat(rows, ignore_index=True)


def test_breadth_counts_and_ma():
    up = np.linspace(10, 20, 260)
    dn = np.linspace(20, 10, 260)
    br = MK.breadth(_panel({"UP1": up, "UP2": up * 2, "DN": dn}))
    last = br.iloc[-1]
    assert last["advances"] == 2 and last["declines"] == 1 and last["net"] == 1
    assert last["ad_line"] == 259                     # +1 net every day after the first
    assert last["pct_above_50"] == pytest.approx(200 / 3)
    assert last["new_highs"] == 2 and last["new_lows"] == 1


def test_breadth_respects_price_and_liquidity_floor():
    br = MK.breadth(_panel({"A": np.linspace(1, 2, 100), "B": np.linspace(10, 11, 100)}), min_price=3)
    assert br["issues"].max() == 1


def test_rsi_extremes_and_kst_sign():
    rising = pd.Series(np.linspace(10, 30, 120))
    assert MK.rsi(rising).iloc[-1] == pytest.approx(100)
    assert MK.kst(rising)["kst"].iloc[-1] > 0
    assert MK.kst(rising[::-1].reset_index(drop=True))["kst"].iloc[-1] < 0


def test_macd_signs():
    m = MK.macd(pd.Series(np.exp(np.linspace(0, 1, 200))))
    assert m["macd"].iloc[-1] > 0 and m["hist"].abs().iloc[-1] < m["macd"].iloc[-1]


def test_rrg_quadrants():
    n = 200
    spy = np.exp(np.linspace(0, 0.2, n))
    lead = spy * np.exp(np.linspace(0, 0.3, n) ** 2)      # outperforming at an increasing rate
    lag = spy * np.exp(-np.linspace(0, 0.3, n) ** 2)
    closes = pd.DataFrame({"SPY": spy, "AAA": lead, "BBB": lag}, index=D[:n])
    r = MK.rrg(closes)
    last = r[r["step"] == r["step"].max()].set_index("ticker")
    assert last.loc["AAA", "quadrant"] == "Leading" and last.loc["BBB", "quadrant"] == "Lagging"
    assert r["step"].nunique() == 8


def _zigzag(trend: float, n: int = 260) -> pd.Series:
    t = np.arange(n)
    return pd.Series(100 + trend * t + 6 * np.sin(t / 8), index=D[:n])


def test_dow_trend_and_confirmation():
    assert MK.dow_trend(_zigzag(0.3)) == "UP"
    assert MK.dow_trend(_zigzag(-0.3)) == "DOWN"
    assert MK.dow_theory(_zigzag(0.3), _zigzag(0.25))["verdict"] == "CONFIRMED UP"
    assert MK.dow_theory(_zigzag(0.3), _zigzag(-0.3))["verdict"] == "NON-CONFIRMATION"


def test_swings_do_not_look_ahead():
    c = _zigzag(0.3)
    a = MK.swings(c)
    b = MK.swings(c.iloc[:-30])
    cut = c.index[-30 - 11]
    assert a[a["date"] <= cut].reset_index(drop=True).equals(b[b["date"] <= cut].reset_index(drop=True))


def test_pring_stage_mapping():
    n = 260
    upl, dnl = np.linspace(50, 100, n), np.linspace(100, 50, n)
    closes = pd.DataFrame({"TLT": upl, "SPY": upl, "DBC": dnl}, index=D[:n])
    assert MK.pring_stages(closes)["stage"].iloc[-1] == "II"
    closes["TLT"] = dnl
    assert MK.pring_stages(closes)["stage"].iloc[-1] == "—"       # bonds down, stocks up, commodities down
    closes["DBC"] = upl
    assert MK.pring_stages(closes)["stage"].iloc[-1] == "IV"


def test_seasonality_turn_of_month_days():
    idx = pd.bdate_range("2025-01-01", "2025-06-30")
    c = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    se = MK.seasonality(c)
    assert se["months"] == 6
    assert se["tom_days"] == 6 * 4                # last day + first three return days of each month
    assert se["by_month"]["years"].sum() == 6


def test_weight_of_evidence_bounds(etfs_and_breadth):
    closes, br = etfs_and_breadth
    w = MK.weight_of_evidence(closes, br)
    assert w["score"].between(-1, 1).all()
    assert set(w["view"]) <= {"RISK-ON", "MIXED", "RISK-OFF"}
    assert ((w["score"] >= 0.35) == (w["view"] == "RISK-ON")).all()
    assert w["checks"].min() >= 8


def test_murphy_and_trend_row(etfs_and_breadth):
    closes, _ = etfs_and_breadth
    mt = MK.murphy(closes)
    assert list(mt["ticker"]) == ["SPY", "TLT", "DBC", "UUP"] and mt["corr_with_stocks"].between(-1, 1).all()
    tr = MK.trend_row(closes["SPY"])
    assert tr["stage"][0] in "1234" and 0 <= tr["rsi14"] <= 100


@pytest.fixture(scope="module")
def etfs_and_breadth():
    from wr2.data.demo import make_etfs, make_panel
    return MK.wide(make_etfs(400)), MK.breadth(make_panel(60, 400))


def test_market_monitor_counts_by_hand():
    import numpy as np
    import pandas as pd

    from wr2.market import market_monitor

    d = pd.bdate_range("2026-01-02", periods=140)
    rows = []

    def add(t, closes, vols):
        rows.extend({"date": a, "ticker": t, "close": c, "volume": v} for a, c, v in zip(d, closes, vols))

    base = np.full(140, 20.0)
    add("FLAT", base, np.full(140, 50_000))
    run = base.copy()
    run[100:] = np.linspace(20, 30, 40)                     # +50% from the 65-day low by the last day
    add("RUN", run, np.full(140, 50_000))
    drop = base.copy()
    drop[-1] = 19.0                                         # -5% today on a volume spike
    dv = np.full(140, 150_000.0)
    dv[-1] = 400_000
    add("DROP", drop, dv)
    thin = base.copy()
    thin[100:] = np.linspace(20, 30, 40)
    add("THIN", thin, np.full(140, 5_000))                  # $100K a day: fails the $250K liquidity filter
    mm = market_monitor(pd.DataFrame(rows))
    last = mm.iloc[-1]
    assert last["stocks"] == 3
    assert last["up25q"] == 1 and last["down25q"] == 0 and last["primary_net"] == 1
    assert last["down4"] == 1 and last["up4"] == 0          # RUN's daily steps are < 4% and on flat volume
    assert last["up13_34"] == 1
    # T2108: RUN above its 40-day average, FLAT equal (not above), DROP below -> 1 of 3
    assert last["t2108"] == pytest.approx(100 / 3)
    assert mm.index.min() >= d[64]
