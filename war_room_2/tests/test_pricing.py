"""Reference values from the study guide's binomial worked example (S=K=100, T=0.5, r=4%, sigma=30%)."""

import math

import numpy as np
import pytest

from wr2 import pricing as P

ARGS = dict(S=100, K=100, T=0.5, r=0.04, sigma=0.30)


def test_black_scholes_reference():
    assert P.black_scholes(**ARGS) == pytest.approx(9.3904, abs=1e-4)


def test_crr_reference_values():
    assert P.crr(**ARGS, n=25) == pytest.approx(9.4727, abs=1e-4)
    assert P.crr(**ARGS, n=2) == pytest.approx(8.4348, abs=1e-4)


def test_leisen_reimer_converges_fast():
    assert P.leisen_reimer(**ARGS, n=101) == pytest.approx(9.3904, abs=2e-4)
    assert abs(P.leisen_reimer(**ARGS, n=25) - 9.3904) < abs(P.crr(**ARGS, n=25) - 9.3904)


def test_american_put_premium():
    am = P.leisen_reimer(**ARGS, n=201, call=False, american=True)
    eu = P.black_scholes(**ARGS, call=False)
    assert am == pytest.approx(7.585, abs=2e-3)
    assert am > eu


def test_put_call_parity():
    c = P.black_scholes(**ARGS)
    p = P.black_scholes(**ARGS, call=False)
    assert c - p == pytest.approx(100 - 100 * math.exp(-0.04 * 0.5), abs=1e-10)


def test_sqrt_t_rule():
    assert P.sqrt_t_move(100, 0.2, 252) == pytest.approx(20.0)
    assert P.sqrt_t_move(100, 0.2, 63) == pytest.approx(10.0)
    assert P.sqrt_t_move(100, 0.2, 63, hurst=0.6) < P.sqrt_t_move(100, 0.2, 63)  # T < 1 shrinks faster


def test_har_on_constant_series():
    import pandas as pd
    rv = pd.Series(np.full(200, 0.2) + np.random.default_rng(1).normal(0, 1e-4, 200))
    assert P.har_forecast(rv) == pytest.approx(0.2, abs=1e-3)
