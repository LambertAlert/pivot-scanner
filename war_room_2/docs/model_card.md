# Model card · War Room 2.0 ranker

## Purpose
Rank liquid US stocks each evening by expected 5-day forward log return, to order the setup board.
The ranker does not decide whether to trade: the regime playbook and the setup rules do. It only
orders names that already passed the funnel.

## Data
- Daily OHLCV with VWAP from Massive grouped bars; universe screened from universe.toml (wr2/universe.py).
- Demo mode uses `wr2.data.demo`: a random-walk panel with no real edge, so every metric should sit
  near zero. That is the noise test the real data must beat.

## Features
32 price and volume features in families A to H (`wr2.features.FEATURE_META` lists each with its
tag and source paper). All are tested for look-ahead, and all but two liquidity levels are tested
for invariance to the price scale (`tests/test_features.py`).

## Labels
- Regression: 5-day forward log return (`wr2.labels.forward_log_return`).
- Classification (experiments): triple barrier, +20% before -7% within 60 sessions, with uniqueness
  weights for overlapping labels.

## Models
| Rung | Model | Status |
| --- | --- | --- |
| 0 | Equal-weight rank composite | live |
| 1 | Ridge on rank-normalised features | live |
| 2 | Gradient boosting ranker | next |
| 3 | Breakout meta-label classifier | experiment E4 |
| 4 | Bayesian expectancy by setup and regime | experiment |

## Validation
- Purged walk-forward: 5-day purge, 5-day embargo, expanding train window.
- Daily Spearman IC; Newey-West t-stat because 5-day labels overlap.
- Benjamini-Hochberg q-values across every feature and variant tried.
- Deflated Sharpe ratio for any strategy built on top.

## Known limits
- No transaction costs in the IC numbers; the funnel's liquidity filter is the only cost control so far.
- Regime thresholds are starting points from the study guide, not fitted.
- Demo results say nothing about real performance.
