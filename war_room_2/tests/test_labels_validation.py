import numpy as np
import pandas as pd
import pytest

from wr2.labels import forward_log_return, triple_barrier, uniqueness_weights
from wr2.validation import (benjamini_hochberg, deflated_sharpe, information_coefficient, newey_west_t,
                            purged_walk_forward)


def _bars(closes, highs=None, lows=None):
    c = np.asarray(closes, float)
    return pd.DataFrame({"date": pd.bdate_range("2026-01-01", periods=len(c)), "ticker": "T",
                         "close": c, "high": c if highs is None else highs, "low": c if lows is None else lows})


def test_triple_barrier_hits_target_first():
    c = [100] + [101] * 3 + [121] + [100] * 70
    lab = triple_barrier(_bars(c), horizon=60)
    assert lab.loc[0, "label"] == 1
    assert lab.loc[0, "t_end"] == 4
    assert lab.loc[0, "ret"] == pytest.approx(np.log(1.2))


def test_triple_barrier_stop_wins_ties():
    c = [100] * 80
    hi = [100, 125] + [100] * 78
    lo = [100, 90] + [100] * 78
    lab = triple_barrier(_bars(c, hi, lo), horizon=60)
    assert lab.loc[0, "label"] == -1


def test_triple_barrier_time_out_and_incomplete():
    lab = triple_barrier(_bars([100] * 70), horizon=60)
    assert lab.loc[0, "label"] == 0
    assert lab["label"].iloc[-5:].isna().all()


def test_uniqueness_weights_in_unit_interval():
    p = _bars([100] * 80)
    lab = triple_barrier(p, horizon=10)
    w = uniqueness_weights(lab["t_end"], p).dropna()
    assert ((w > 0) & (w <= 1)).all()
    assert w.mean() < 0.5  # heavily overlapping labels


def test_forward_return_is_forward(panel):
    f = forward_log_return(panel, 5)
    g = panel[panel["ticker"] == panel["ticker"].iloc[0]]
    i = g.index[10]
    assert f[i] == pytest.approx(np.log(g.loc[g.index[15], "close"] / g.loc[i, "close"]))


def test_purged_walk_forward_has_no_overlap():
    dates = pd.Series(pd.bdate_range("2025-01-01", periods=400))
    for tr, te in purged_walk_forward(dates, n_folds=4, label_horizon=5, embargo=5):
        assert dates[tr].max() < dates[te].min()
        gap = np.busday_count(dates[tr].max().date(), dates[te].min().date())
        assert gap >= 5


def test_ic_perfect_signal():
    rng = np.random.default_rng(0)
    d = np.repeat(pd.bdate_range("2026-01-01", periods=30), 20)
    fwd = rng.normal(size=len(d))
    ic = information_coefficient(pd.Series(d), pd.Series(fwd), pd.Series(fwd))
    assert np.allclose(ic, 1.0)


def test_newey_west_matches_plain_t_without_lags():
    x = np.random.default_rng(2).normal(0.1, 1, 500)
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert newey_west_t(x, lags=0) == pytest.approx(plain)


def test_benjamini_hochberg():
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.5])
    assert (q >= np.array([0.01, 0.04, 0.03, 0.5])).all()


def test_deflated_sharpe_penalises_trials():
    one = deflated_sharpe(0.1, 1000, 2, 0.001)
    many = deflated_sharpe(0.1, 1000, 500, 0.001)
    assert many < one
