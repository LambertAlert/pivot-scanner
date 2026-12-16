"""4% movers: the Stockbee rule, windows and group counts, on hand-built bars."""

import pandas as pd
import pytest

from wr2 import movers as MV

D = pd.bdate_range("2026-11-02", periods=8)


def _panel():
    rows = []

    def add(t, closes, vols, sector, industry):
        for d, c, v in zip(D, closes, vols):
            rows.append({"date": d, "ticker": t, "close": c, "volume": v, "sector": sector, "industry": industry})

    flat = [10.0] * 8
    add("UPV", flat[:7] + [10.5], [2e5] * 7 + [4e5], "Tech", "Semis")          # +5% on higher volume: breakout
    add("UPQ", flat[:7] + [10.5], [2e5] * 7 + [1e5], "Tech", "Semis")          # +5% on lower volume: not counted
    add("DNV", flat[:7] + [9.5], [2e5] * 7 + [3e5], "Tech", "Software")        # -5% on higher volume: breakdown
    add("THIN", flat[:7] + [10.6], [5e4] * 7 + [9e4], "Energy", "Oil")         # +6% but under 100K shares
    add("EARLY", [10, 10, 10, 10.8, 10.8, 10.8, 10.8, 10.8], [2e5] * 3 + [5e5] + [2e5] * 4, "Energy", "Oil")  # +8% four days back
    add("SMALL", flat[:7] + [10.3], [2e5] * 7 + [4e5], "Energy", "Oil")        # +3% only
    return pd.DataFrame(rows)


def test_stockbee_rule_on_the_last_session():
    mv = MV.daily_moves(_panel())
    ev = MV.events(mv)
    assert set(ev["ticker"]) == {"UPV", "DNV"}
    assert ev.set_index("ticker").loc["UPV", "side"] == 1 and ev.set_index("ticker").loc["DNV", "side"] == -1
    assert set(MV.events(mv, need_volume=False)["ticker"]) == {"UPV", "UPQ", "DNV"}
    assert "THIN" in set(MV.events(mv, min_volume=0)["ticker"])
    assert "SMALL" in set(MV.events(mv, threshold=0.03)["ticker"])


def test_window_and_as_of():
    mv = MV.daily_moves(_panel())
    assert "EARLY" not in set(MV.events(mv, window=1)["ticker"])
    assert "EARLY" in set(MV.events(mv, window=5)["ticker"])
    assert set(MV.events(mv, end=D[3])["ticker"]) == {"EARLY"}


def test_group_counts():
    p = _panel()
    mv = MV.daily_moves(p)
    members = p.groupby("ticker")[["sector", "industry"]].first().reset_index()
    sec = MV.by_group(MV.events(mv, window=5), members, "sector").set_index("sector")
    assert sec.loc["Tech", ["members", "up", "down", "net"]].tolist() == [3, 1, 1, 0]
    assert sec.loc["Energy", ["members", "up", "down", "net"]].tolist() == [3, 1, 0, 1]
    assert sec.loc["Energy", "pct_moving"] == pytest.approx(100 / 3)
    ind = MV.by_group(MV.events(mv), members, "industry").set_index("industry")
    assert ind.loc["Semis", "up"] == 1 and ind.loc["Software", "down"] == 1 and ind.loc["Oil", "up"] == 0


def test_net_history_and_totals():
    p = _panel()
    mv = MV.daily_moves(p)
    members = p.groupby("ticker")[["sector", "industry"]].first().reset_index()
    h = MV.net_history(mv, members, "sector", n=7)
    assert h.loc["Tech"].iloc[-1] == 0 and h.loc["Energy", D[3]] == 1 and h.shape[1] == 7
    t = MV.totals(mv)
    assert t.loc[D[-1], "up"] == 1 and t.loc[D[-1], "down"] == 1


def test_31_day_counter():
    days = pd.bdate_range("2026-10-01", "2026-12-11")
    rows = []
    for i, d in enumerate(days):
        # REP breaks out on three dates inside the window and once before it; DN breaks down twice inside it
        rep = 1.05 if d in (pd.Timestamp("2026-10-05"), pd.Timestamp("2026-11-16"), pd.Timestamp("2026-11-30"),
                            pd.Timestamp("2026-12-10")) else 1.0
        dn = 0.94 if d in (pd.Timestamp("2026-11-20"), pd.Timestamp("2026-12-04")) else 1.0
        rows += [{"date": d, "ticker": "REP", "factor": rep, "volume": 3e5 if rep > 1 else 2e5},
                 {"date": d, "ticker": "DN", "factor": dn, "volume": 3e5 if dn < 1 else 2e5},
                 {"date": d, "ticker": "FLAT", "factor": 1.0, "volume": 2e5}]
    p = pd.DataFrame(rows).sort_values(["ticker", "date"])
    p["close"] = 10 * p.groupby("ticker")["factor"].cumprod()
    mv = MV.daily_moves(p.drop(columns="factor"))
    rc = MV.repeat_counts(mv, end=pd.Timestamp("2026-12-11")).set_index("ticker")
    assert set(rc.index) == {"REP", "DN"}
    assert rc.loc["REP", ["up", "down", "total"]].tolist() == [3, 0, 3]
    assert rc.loc["DN", ["up", "down", "net"]].tolist() == [0, 2, -2]
    assert rc.loc["REP", "dates_up"] == "Nov 16, Nov 30, Dec 10"
    assert rc.loc["REP", "window_chg"] == pytest.approx(1.05 ** 3 - 1)
    assert rc.index[0] == "REP"
    # rolling back drops the Dec 10 move and the Oct 5 move stays outside
    back = MV.repeat_counts(mv, end=pd.Timestamp("2026-12-05")).set_index("ticker")
    assert back.loc["REP", "up"] == 2 and back.loc["DN", "down"] == 2


def test_repeat_groups():
    rep = pd.DataFrame({"ticker": ["A", "B", "C", "D", "E"], "up": [3, 2, 1, 0, 2], "down": [0, 1, 2, 3, 0],
                        "sector": ["Tech", "Tech", "Tech", "Energy", None], "industry": ["Semis", "Semis", "Software", "Oil", None]})
    up = MV.repeat_groups(rep, 1).set_index("industry")
    assert up.loc["Semis", ["names", "moves"]].tolist() == [2, 5] and up.loc["Semis", "tickers"] == "A (3), B (2)"
    assert "Unknown" in up.index and "Software" not in up.index
    dn = MV.repeat_groups(rep, -1).set_index("industry")
    assert set(dn.index) == {"Software", "Oil"}
    assert len(MV.repeat_groups(rep, 1, min_hits=1)) == 3
    assert MV.repeat_groups(rep, 1, min_hits=9).empty


def test_ema_status_and_pct_above():
    d = pd.bdate_range("2026-09-01", periods=80)
    up = [10 + 0.1 * i for i in range(80)]
    dn = [20 - 0.1 * i for i in range(80)]
    p = pd.DataFrame({"date": list(d) * 2, "ticker": ["UP"] * 80 + ["DN"] * 80, "close": up + dn})
    closes, emas = MV.ema_frames(p)
    st_ = MV.ema_status(closes, emas, d[-1])
    assert st_.loc["UP", ["above_10", "above_21", "above_50"]].tolist() == [True, True, True]
    assert st_.loc["DN", ["above_10", "above_21", "above_50"]].tolist() == [False, False, False]
    assert st_.loc["UP", "dist_21"] > 0 > st_.loc["DN", "dist_21"]
    early = MV.ema_status(closes, emas, d[30])          # 31 closes: no 50-day EMA yet
    assert pd.isna(early.loc["UP", "above_50"]) and early.loc["UP", "above_21"] == True  # noqa: E712
    h = MV.pct_above(closes, emas, ["UP", "DN", "MISSING"], d[60], d[-1])
    assert (h["ema_21"] == 50).all() and len(h) == 20
    assert MV.pct_above(closes, emas, ["UP"], d[60], d[-1])["ema_50"].eq(100).all()
