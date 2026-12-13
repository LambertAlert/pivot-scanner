# War Room 2.0

The next version of the Pivot Scanner War Room. The regime sets the rules, a funnel filters the universe down to
names with a valid setup, and each survivor gets a trade plan with entry, stop, target and size. Every number
comes from price and volume features that are tested for look-ahead and scale invariance.

It is a finance project and a data science portfolio at the same time: the study guide (`docs/study-guide.md`)
explains the research, the `wr2` package implements it, the tests check it, and the dashboard shows it.

> **Status:** runnable scaffold on **synthetic demo data**. The Massive loader is a stub
> (`wr2/data/massive.py`). Demo prices are random walks, so every signal's IC should be near zero.
> That is intentional: it is the noise test the real data has to beat.

## Run it

```bash
cd war_room_2
pip install -r requirements-dev.txt
streamlit run Home.py      # dashboard on demo data
pytest -q                  # 42 tests, about 20 seconds
```

To deploy on Streamlit Community Cloud, create an app from this repo with branch `war-room-2` and main file
`war_room_2/Home.py`. It runs alongside the current War Room without touching it.

## Pages

| Page | What it shows | Study guide |
| --- | --- | --- |
| Home | Regime strip and odds, playbook, funnel, setup board, top trade plan, model health | Parts III and V |
| Regimes | Regime history, odds over time, detectors, playbook, what works where, transition matrix | Part III |
| Signals | Lead/lag horizon map, feature catalogue, IC decay, indicator lag, growth types, Hurst, cross-asset | Parts I and II |
| Models | Model ladder, purged walk-forward ridge vs composite, per-fold IC, coefficients, experiments | Part VI |
| Tickers | One name in depth: plan, chart with EMAs and levels, contributions, 20-day signal heat, features | Parts II and V |
| Options | Binomial explorer (CRR, Leisen-Reimer, BS, American put), convergence, vol cone, HAR, √T vs Hurst | Part IV |
| Pipeline | Stages, data quality, features by family, triple-barrier labels, folds, BH validation gate, checklist | Part VI |
| Guide map | Every study guide section mapped to its page, panel and module | All |

The sidebar regime selector is shared: pick a what-if regime and the funnel, board and ticker page follow.

## Package layout

```
war_room_2/
├── Home.py                  dashboard entry point
├── pages/                   7 more Streamlit pages
├── wr2/
│   ├── config.py            palette, signal families, regime playbook
│   ├── data/
│   │   ├── demo.py          deterministic synthetic OHLCV panel and index
│   │   ├── massive.py       Massive loader (stub; reads MASSIVE_API_KEY)
│   │   └── quality.py       OHLC consistency, outliers, stale prices, gaps
│   ├── features/
│   │   ├── transforms.py    ts/cs operators, indicator lag formulas
│   │   ├── families.py      32 features in families A-H with tags and sources
│   │   └── cross_asset.py   leadership pairs, lead-lag correlation (family X)
│   ├── scaling.py           Hurst, variance ratio, vol scaling, growth-type fit
│   ├── labels.py            forward returns, triple barrier, uniqueness weights
│   ├── regimes.py           detectors, soft odds, hysteresis, blended size
│   ├── validation.py        IC, Newey-West t, purged walk-forward, BH q, deflated Sharpe
│   ├── models.py            rank composite, ridge, walk-forward ridge
│   ├── pricing.py           Black-Scholes, CRR, Leisen-Reimer, HAR, vol cone
│   ├── funnel.py            setups, conviction, grade caps, trade plans
│   ├── state.py             builds everything once for the pages
│   └── ui.py                theme, KPI tiles, chart styling
├── tests/                   leakage, invariance, pricing, labels, validation, regimes, every page
└── docs/
    ├── study-guide.md       the full study guide
    ├── model_card.md
    └── experiments/E1-E8.md
```

## What the tests guarantee

- **No look-ahead.** Shocking every bar after a cut date leaves every feature up to that date unchanged.
- **Scale invariance.** Multiplying all prices by 7 (a split or a new adjustment anchor) leaves every
  scale-free feature unchanged.
- **Pricing.** Matches the study guide's worked example: BS 9.3904, CRR(25) 9.4727, CRR(2) 8.4348,
  Leisen-Reimer(101) 9.3904, American put about 7.585, plus put-call parity.
- **Labels and validation.** Triple barrier ordering and ties, uniqueness weights, purge gaps, IC, Newey-West,
  Benjamini-Hochberg, deflated Sharpe.
- **Regimes and funnel.** Odds sum to one, dwell time holds, the funnel only shrinks, setups and grades respect
  the playbook, stops and targets sit on the right side for longs and shorts.
- **Pages.** All eight pages render, and Home and Tickers render under several what-if regimes.

CI: `.github/workflows/war-room-2-ci.yml` runs lint and tests on any change under `war_room_2/`. It does not
touch the existing data pipeline workflow.

## Next steps

1. Wire `wr2/data/massive.py` (grouped daily bars with VWAP, frozen adjustment anchor, delisted names kept).
2. Run experiments E1 and E2 on real data; fill in `docs/experiments/`.
3. Feed the regime label from `narrative_regime_model.py` into `wr2.regimes` as one more detector.
4. Add the gradient boosting rung once the ridge clears the composite.

## Conventions

Same as the War Room: push to the `github` remote, atomic JSON writes (`.tmp` then `os.replace`), keys only in
environment secrets, no licensed data in the repo, and never HTML built in f-strings inside `st.columns`
blocks (build the string first; see `wr2/ui.py`).
