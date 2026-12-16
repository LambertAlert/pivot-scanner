"""Rotation: rate of change, rank climb, acceleration and the improvement score, on hand-built series."""

import numpy as np
import pandas as pd
import pytest

from wr2 import rotation as R

D = pd.bdate_range("2025-06-02", periods=260)


def _closes():
    n = len(D)
    t = np.arange(n)
    spy = 100 * np.exp(0.0004 * t)
    flat_then_up = 100 * np.exp(np.where(t < n - 25, 0.0002 * t, 0.0002 * (n - 25) + 0.004 * (t - (n - 25))))
    up_then_flat = 100 * np.exp(np.where(t < n - 40, 0.0015 * t, 0.0015 * (n - 40) - 0.001 * (t - (n - 40))))
    steady = 100 * np.exp(0.0006 * t)
    laggard = 100 * np.exp(-0.0008 * t)
    return pd.DataFrame({"SPY": spy, "TURN": flat_then_up, "FADE": up_then_flat, "STEADY": steady, "LAG": laggard}, index=D)


def test_rate_of_change_and_excess():
    c = _closes()
    m = R.metrics(c)
    assert m.loc["STEADY", "roc_21"] == pytest.approx(100 * (np.exp(0.0006 * 21) - 1), rel=1e-6)
    assert m.loc["STEADY", "rs_21"] == pytest.approx(m.loc["STEADY", "roc_21"] - 100 * (np.exp(0.0004 * 21) - 1), rel=1e-6)
    assert "SPY" not in m.index


def test_turning_group_improves_and_fading_group_does_not():
    m = R.score(R.metrics(_closes()), R.WEIGHTS_ETF)
    assert m.index[0] == "TURN"                          # the group that just turned up ranks first on improvement
    assert m.loc["TURN", "accel"] > 0 and m.loc["FADE", "accel"] < 0
    assert m.loc["TURN", "rank_chg_21"] > 0 >= m.loc["FADE", "rank_chg_21"]
    assert m.index[-1] == "FADE"                          # rolling over ranks last on improvement
    assert m.loc["LAG", "status"] in {"LAGGING", "NEUTRAL"} and m.loc["LAG", "rank_63"] == m["rank_63"].min()
    assert m["improvement"].between(0, 100).all()
    assert "climbing" in m.loc["TURN", "drivers"] or "accelerating" in m.loc["TURN", "drivers"]


def test_up_down_volume():
    c = _closes()
    v = pd.DataFrame(1.0, index=c.index, columns=c.columns)
    lr = np.log(c).diff()
    v[lr > 0] = 3.0                                       # three times the volume on up days
    m = R.metrics(c, v)
    assert m.loc["STEADY", "ud_vol_20"] == pytest.approx(np.log(1.01 / 0.01), rel=1e-6)   # only up days: capped, finite
    assert m.loc["LAG", "ud_vol_20"] == pytest.approx(np.log(0.01 / 1.01), rel=1e-6)


def test_rank_history_shape():
    h = R.rank_history(_closes(), weeks=12)
    assert h.shape == (4, 12) and h.index.tolist() == ["TURN", "FADE", "STEADY", "LAG"]
    assert h.loc["TURN"].iloc[-1] > h.loc["TURN"].iloc[0]


def test_etf_board_on_demo():
    from wr2.data.demo import make_etfs
    b, h = R.etf_board(make_etfs(400))
    assert {"Sector", "Sub-sector"} == set(b["level"])
    assert b["improvement"].is_monotonic_decreasing
    assert (b.loc[b["level"] == "Sub-sector", "parent"] != "").all()
    assert len(h) == len(b)


def test_industry_board_equal_weight_and_breadth():
    from wr2.data.demo import make_panel
    p = make_panel(48, 300)
    spy = pd.Series(100 * np.exp(np.linspace(0, 0.1, 300)), index=sorted(p["date"].unique()))
    b, h = R.industry_board(p, spy, by="industry", min_members=2)
    assert b["members"].min() >= 2 and b["breadth_50"].between(0, 100).all()
    g = b.iloc[0]["group"]
    members = p[p["industry"] == g]
    lr = np.log(members.pivot(index="date", columns="ticker", values="close")).diff().mean(axis=1)
    idx, _, _ = R.industry_indices(p, "industry", 2)
    assert idx[g].iloc[-1] == pytest.approx(100 * np.exp(lr.fillna(0).sum()))
