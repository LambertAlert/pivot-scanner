"""Leakage and invariance tests for the feature families."""

import numpy as np
import pandas as pd

from wr2.features import FEATURE_META, build_features

# features that are not scale-free by design (counts, ratings, log-levels of money)
NOT_SCALE_FREE = {"dollar_vol_20", "amihud_21"}


def test_every_feature_has_metadata(feat):
    for name, meta in FEATURE_META.items():
        assert name in feat.columns
        assert meta["family"] in set("ABCDEFGH")
        assert meta["tag"] in {"LOG", "ARITH", "RANK", "RATIO"}
        assert meta["source"]


def test_no_lookahead(panel, feat):
    """Changing future bars must not change any feature value up to the cut date."""
    dates = np.sort(panel["date"].unique())
    cut = dates[250]
    shocked = panel.copy()
    future = shocked["date"] > cut
    rng = np.random.default_rng(0)
    mult = np.exp(rng.normal(0, 0.2, future.sum()))
    for c in ["open", "high", "low", "close", "vwap"]:
        shocked.loc[future, c] *= mult
    shocked.loc[future, "volume"] *= 3
    f2 = build_features(shocked)
    past = feat["date"] <= cut
    for name in FEATURE_META:
        a, b = feat.loc[past, name], f2.loc[past, name]
        both = a.notna() & b.notna()
        assert (a.isna() == b.isna()).all(), f"{name}: NaN pattern changed"
        assert np.allclose(a[both], b[both], rtol=1e-9, atol=1e-12), f"{name} looks ahead"


def test_price_scale_invariance(panel, feat):
    """Multiplying all prices by a constant (a split or new adjustment anchor) leaves scale-free features unchanged."""
    scaled = panel.copy()
    for c in ["open", "high", "low", "close", "vwap"]:
        scaled[c] *= 7.0
    scaled["volume"] /= 7.0
    f2 = build_features(scaled)
    for name in FEATURE_META:
        if name in NOT_SCALE_FREE:
            continue
        a, b = feat[name], f2[name]
        both = a.notna() & b.notna()
        # alpha_101 carries a small 0.001*close guard; invariant up to float error since it scales too
        assert np.allclose(a[both], b[both], rtol=1e-6, atol=1e-8), f"{name} depends on the price level"


def test_alpha_101_bounds(feat):
    a = feat["alpha_101"].dropna()
    assert a.between(-1, 1).all()


def test_ep_tiers_are_ordered(feat):
    assert set(pd.unique(feat["ep_tier"])) <= {0, 1, 2, 3}
