"""Model ladder (study guide Part VI). Start simple; each rung must beat the one below out of sample.

    0  rank composite        equal-weight cross-sectional ranks of signed features (no fitting)
    1  ridge ranker          linear model on rank-normalised features, fit per walk-forward fold
    2  gradient boosting     (next step; not in the scaffold to keep dependencies light)

Bayesian expectancy and the breakout classifier from the mockup are documented in
docs/model_card.md and live as experiments until they earn a place here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features.transforms import cs_rank
from .validation import information_coefficient, ic_summary, purged_walk_forward

# sign: +1 if higher is better for a long, -1 if lower is better
COMPOSITE_SIGNS = {
    "mom_12_1": 1, "ibd_rs": 1, "dist_52w_high": 1, "ema21_slope": 1, "exp_reg_mom": 1, "trend_template": 1,
    "rvol_50": 1, "ud_vol_50": 1, "obv_slope": 1, "alpha_101": 1, "vcp_ratio": -1, "pivot_dist": 1,
}


def rank_composite(feat: pd.DataFrame, signs: dict[str, int] | None = None) -> pd.Series:
    signs = signs or COMPOSITE_SIGNS
    parts = [cs_rank(feat, feat[c] * s) for c, s in signs.items() if c in feat]
    return pd.concat(parts, axis=1).mean(axis=1)


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    Xc = np.column_stack([np.ones(len(X)), X])
    reg = alpha * np.eye(Xc.shape[1])
    reg[0, 0] = 0
    return np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ y)


def ridge_predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return beta[0] + X @ beta[1:]


def walk_forward_ridge(feat: pd.DataFrame, cols: list[str], target: str, n_folds: int = 4,
                       label_horizon: int = 5) -> tuple[pd.Series, pd.DataFrame]:
    """Out-of-sample predictions from a purged walk-forward ridge, plus per-fold IC."""
    X = pd.concat([cs_rank(feat, feat[c]) - 0.5 for c in cols], axis=1).set_axis(cols, axis=1)
    y = feat[target]
    pred = pd.Series(np.nan, index=feat.index)
    rows = []
    for k, (tr, te) in enumerate(purged_walk_forward(feat["date"], n_folds, label_horizon)):
        mtr = tr & X.notna().all(axis=1).to_numpy() & y.notna().to_numpy()
        mte = te & X.notna().all(axis=1).to_numpy()
        if mtr.sum() < 200 or mte.sum() == 0:
            continue
        beta = ridge_fit(X[mtr].to_numpy(), y[mtr].to_numpy())
        pred[mte] = ridge_predict(beta, X[mte].to_numpy())
        ic = information_coefficient(feat.loc[mte, "date"], pred[mte], y[mte])
        rows.append({"fold": k + 1, "train_rows": int(mtr.sum()), "test_rows": int(mte.sum()), **ic_summary(ic)})
    return pred, pd.DataFrame(rows)
