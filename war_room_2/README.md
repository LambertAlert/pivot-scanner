# War Room 2.0

The next version of the Pivot Scanner War Room. The regime sets the rules, a funnel filters the universe down to
names with a valid setup, and each survivor gets a trade plan with entry, stop, target and size. Every number
comes from price and volume features that are tested for look-ahead and scale invariance.

It is a finance project and a data science portfolio at the same time: the study guide (`docs/study-guide.md`)
explains the research, the `wr2` package implements it, the tests check it, and the dashboard shows it.

> **Status:** runs on **Massive** when `MASSIVE_API_KEY` is set, otherwise on a synthetic demo market.
> The universe is screened from the whole US market with the parameters in `universe.toml`; there is
> no watchlist CSV. Demo prices are random walks, so every signal's IC should be near zero there:
> that is the noise test the real data has to beat.

## Run it

```bash
cd war_room_2
pip install -r requirements-dev.txt
streamlit run Home.py      # dashboard on demo data
pytest -q                  # 89 tests, about 30 seconds (no network: Massive is faked)
```

To deploy on Streamlit Community Cloud, create an app from this repo with branch `war-room-2` and main file
`war_room_2/Home.py`. It runs alongside the current War Room without touching it.

## Universe: parameters instead of a CSV

`universe.toml` holds the screen. Every filter runs on Massive's grouped daily bars, which return the
whole US market in one call per session:

| Step | Parameter | Default |
| --- | --- | --- |
| Instruments | `types`, `exchanges` | common stocks and ADRs on NYSE, Nasdaq, NYSE American |
| History | `min_history` | 252 sessions (needed for RS and the 52-week high) |
| Price | `min_price`, `max_price` | $9 and up |
| Liquidity | `min_avg_volume`, `min_avg_dollar_volume`, `avg_window` | 500K shares and $20M a day over 20 sessions |
| Size | `min_market_cap` | off (unknown caps are kept and flagged) |
| Trend (optional) | `min_rs_rating`, `above_sma50`, `above_sma200`, `max_off_52w_high`, `min_adr_pct` | all off |
| List | `max_names`, `always_include`, `exclude` | all names; no overrides |

On Dec 11, 2026 the price and liquidity defaults alone leave roughly 2,400 names (checked live).

Three ways to use it:

- **Dashboard:** the Universe page shows every parameter. Apply rescreens for your session; the
  download button gives you a `universe.toml` to commit as the new default.
- **Command line:** `python -m wr2.universe` (add `--demo` without a key, `--asof 2026-06-30` for a
  past date with that day's stock list). Writes `data/universe/` (git-ignored).
- **Actions:** `.github/workflows/war-room-2-universe.yml` runs the screen weekly or on demand and
  attaches the ticker list and funnel to the run. It needs a `MASSIVE_API_KEY` repository secret and
  never uploads prices.

**Cost and cache.** The first pull is one call per session (300 by default) plus one company-details
call per liquid name (about 2,400, in parallel), all cached under `data/cache/`: grouped bars for
good, details and the stock list for 7 days. After that it is one call a day. Grouped bars are
split-adjusted when fetched, so cached days fetched before a later split are rescaled from
Massive's splits endpoint on load.

**Market view for free:** the ETFs behind the Market and CMT pages (indices, sectors, styles, bonds, credit,
gold, oil, the dollar, the yen, VIX futures) and the whole-market breadth come from the same grouped-bar pull,
so they add no API calls.

**Streamlit Cloud:** add `MASSIVE_API_KEY` to the app's secrets. Set `WR2_DATA = "demo"` there to
force the demo market. If a pull fails, the app shows the demo market with a notice.

## Pages

| Page | What it shows | Study guide |
| --- | --- | --- |
| Home | Regime strip and odds, playbook, funnel, setup board, top trade plan, model health | Parts III and V |
| Universe | Screen parameters, screen funnel, sector mix, the universe table, downloads | Part V |
| Market | Market view: weight of the evidence (12 checks), index tape, participation and intermarket ratios, whole-market breadth (A/D line, McClellan, % above 50/200-day, new highs/lows, 4% days), sector rotation, style box, cross-asset and stress tape, leadership pairs | Part III, CMT |
| Rotation | Best improving sectors, 29 sub-sector ETFs and the universe's own industry groups: improvement score (RS-rank climb, acceleration, rotation momentum, 21-day excess return, up/down volume or breadth change, trend), strength-vs-improvement map, week-by-week rank heatmap, leaderboard with sparklines, momentum ladder | Part III |
| CMT | Dow theory, trend and momentum (KST, RSI, MACD), Murphy intermarket, Pring business-cycle stages, relative strength (RRG-style), seasonality, and the evidence for each CMT topic | CMT |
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
├── universe.toml            the universe screen parameters
├── pages/                   10 more Streamlit pages
├── wr2/
│   ├── config.py            palette, signal families, regime playbook
│   ├── data/
│   │   ├── demo.py          deterministic synthetic OHLCV panel and index
│   │   ├── massive.py       Massive client: grouped bars, stock list, details, splits, cache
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
│   ├── universe.py          universe parameters, screen, funnel, CLI
│   ├── market.py            market view and CMT toolkit (breadth, evidence, RRG, KST, Dow, Murphy, Pring)
│   ├── rotation.py          best improving sectors, sub-sectors and industry groups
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

1. First live run: check the universe count and a few names' prices against a chart.
2. Run experiments E1 and E2 on real data; fill in `docs/experiments/`. For backtests, screen
   point-in-time with `--asof` so delisted names are not lost.
3. Feed the regime label from `narrative_regime_model.py` into `wr2.regimes` as one more detector.
4. Add the gradient boosting rung once the ridge clears the composite.

## Conventions

Same as the War Room: push to the `github` remote, atomic JSON writes (`.tmp` then `os.replace`), keys only in
environment secrets, no licensed data in the repo, and never HTML built in f-strings inside `st.columns`
blocks (build the string first; see `wr2/ui.py`).
