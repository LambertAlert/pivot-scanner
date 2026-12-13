import numpy as np
import pandas as pd
import pytest

from wr2 import funnel, regimes, scaling
from wr2.config import GRADES, PLAYBOOK, REGIMES


def test_odds_sum_to_one(market):
    r = regimes.run(market)
    p = r[[f"p_{x}" for x in REGIMES]]
    assert np.allclose(p.sum(axis=1), 1.0)
    assert r["size_mult"].between(min(PLAYBOOK[x]["size"] for x in REGIMES),
                                  max(PLAYBOOK[x]["size"] for x in REGIMES)).all()


def test_classify_respects_min_dwell():
    rng = np.random.default_rng(0)
    odds = pd.DataFrame(rng.dirichlet(np.ones(6), size=300), columns=REGIMES)
    lab = regimes.classify(odds, margin=0.0, min_dwell=5)
    runs = (lab != lab.shift()).cumsum().value_counts()
    assert runs.iloc[:-1].min() >= 6 or len(runs) == 1


def test_crisis_is_detected_in_demo(market):
    r = regimes.run(market)
    assert "CRISIS" in set(r["regime"])


def test_hurst_and_variance_ratio_on_random_walk():
    x = np.random.default_rng(3).normal(0, 0.01, 4000)
    assert scaling.hurst_rs(x) == pytest.approx(0.5, abs=0.1)
    assert scaling.variance_ratio(np.cumsum(x), 5) == pytest.approx(1.0, abs=0.1)
    assert scaling.vol_scaling_exponent(np.cumsum(x)) == pytest.approx(0.5, abs=0.05)


def test_growth_fit_classes():
    t = np.arange(250)
    assert scaling.growth_fit(100 + 0.5 * t)["growth"] in {"LINEAR", "EXPONENTIAL"}
    assert scaling.growth_fit(100 * np.exp(0.002 * t))["growth"] == "EXPONENTIAL"
    assert scaling.growth_fit(100 * np.exp(0.00004 * t ** 2))["growth"] == "SUPER_EXPONENTIAL"
    assert scaling.growth_fit(100 + 100 / (1 + np.exp(-(t - 60) / 15)))["growth"] == "LOGISTIC"


def test_funnel_respects_playbook(feat):
    for r in REGIMES:
        stages, board = funnel.run(feat, r)
        counts = [c for _, c in stages]
        assert counts == sorted(counts, reverse=True)
        if not board.empty:
            assert board["setup"].isin(PLAYBOOK[r]["allowed"]).all()
            cap = GRADES.index(PLAYBOOK[r]["grade_cap"])
            assert board["grade"].map(GRADES.index).le(cap).all()
            longs = board[board["side"] == "LONG"]
            shorts = board[board["side"] == "SHORT"]
            assert (longs["stop"] < longs["entry"]).all() and (longs["target"] > longs["entry"]).all()
            assert (shorts["stop"] > shorts["entry"]).all() and (shorts["target"] < shorts["entry"]).all()
