# Price & Volume Alphas for Algorithmic and Quantitative Trading

Neil · exported from the Claude Docs study guide, rev 72, Dec 13, 2026

# Part I · The quant framework

## How to use this guide

This guide is a quant trader's catalog of signals built only from price (open, high, low, close) and volume. Each signal is treated the way a systematic desk treats it: a transform of market data, a forecast horizon, a decay rate, a turnover and a cost. Part I sets out that framework and maps every family by the window in which it leads returns. Part II is the signal library, ordered from the fastest horizon to the slowest. Part III is a regime playbook that says which of those signals and trade types to use in which market. Part IV covers option pricing on the same price process, and Part V maps it all to the War Room.

Every entry carries tags for how it treats price and growth:

| Tag | Meaning | Why it matters |
| --- | --- | --- |
| LOG | Built on log prices or log returns, ln(P\_t / P\_{t-1}) | Additive over time, scale-free across tickers, treats a stock as compounding (exponential growth is a straight line) |
| ARITH | Built on raw prices, dollar changes or simple returns | Sensitive to price level; a $2 move means different things at $10 and $500 |
| RANK | Cross-sectional or time-series rank, percentile or z-score | Monotone transforms drop out, so LOG vs ARITH stops mattering for the ordering |
| RATIO | A ratio of prices (C/C\_63, close/VWAP, high/low) | Scale-free like LOG; ln of the ratio turns it into a LOG signal exactly |
| SCALE | A scaling or growth-type diagnostic (Hurst, variance ratio, log-log slope) | Tells you whether a series grows linearly, exponentially, as a power law or faster |

Notation used throughout: O, H, L, C, V = open, high, low, close, volume; r\_t = ln(C\_t / C\_{t-1}) is the daily log return; R\_t = C\_t / C\_{t-1} − 1 is the simple return; VWAP is volume-weighted average price. Operators follow the 101 Alphas paper: rank() is cross-sectional percentile, ts\_rank(x, d) is the time-series rank over d days, delta(x, d) = x\_t − x\_{t−d}, correlation(x, y, d) is a rolling Pearson correlation, decay\_linear(x, d) is a linearly weighted average.

The War Room's own alpha engine groups its WorldQuant alphas into seven category codes: MOM (momentum), MRV (mean reversion), VOL (volatility), CMP (compression), CND (candle / bar shape), VWP (VWAP) and IND (industry-relative). Category sections below note which code each academic family maps to.

Each category also has a lead/lag table with five windows:

| Window | Meaning |
| --- | --- |
| Lookback | How much history the signal uses (its formation period) |
| Leads returns | The forward horizon over which the signal has predicted returns in the research |
| Fades | When the predictive power decays toward zero, or its half-life where known |
| Reverses | When, if ever, the effect flips sign |
| Lags price | How far behind price the signal itself runs, for smoothed indicators |

Windows are stated in trading days (1 month ≈ 21, 1 year ≈ 252) and come from the cited papers' test designs. Most papers test monthly portfolios, so a window like "leads 1 to 12 months" means the effect was found at those holding periods, not that it was absent at shorter ones. Treat every window as a starting hypothesis to re-measure with IC decay on your own universe.

Categories keep their letters as IDs (A to H, plus X for cross-asset lead-lag) but are ordered by horizon, so they no longer run alphabetically.

Part VI restates the whole project as a data science case study (problem framing, data pipeline, features, labels, models, evaluation and an experiment plan), so the guide also works as a portfolio piece.

## The quant signal pipeline

A price/volume alpha is only useful once you know four numbers: how well it ranks future returns (IC), over what horizon, how fast that edge decays, and how much trading it takes to capture it. The pipeline below is how systematic desks get those numbers, and every category in Part II is described in its terms.

1. **Data and universe.** Point-in-time membership (no survivorship bias), split- and dividend-adjusted bars with a frozen adjustment anchor, a liquidity floor in dollar volume.
2. **Transform.** Log prices and log returns; ratios instead of price levels; ln(V) or V / adv for volume; winsorize at about 1% and 99%.
3. **Normalize.** Cross-sectional rank or z-score each day; neutralize to market, sector and beta where the signal is meant to be stock-specific.
4. **Forecast.** Decide whether the signal is cross-sectional (rank names against each other) or time-series (trade a name against its own history), and which horizon h it forecasts.
5. **Measure.** Rank IC at each horizon, IC decay, IC t-stat with Newey-West errors, turnover.
6. **Combine.** Align signs, then equal-weight z-scores, weight by IC, or fit a regression, PCA or tree model on training windows only.
7. **Size.** Map the forecast to weights; target volatility; cap names and sectors.
8. **Execute.** Choose order timing and style (open, close, VWAP, opening-range trigger); estimate impact with the square-root law.
9. **Validate.** Walk-forward or purged cross-validation, multiple-testing control, out-of-sample holdout.

### Information coefficient and its decay

```latex
IC_k = \operatorname{corr}_{\text{rank}}\big(s_{i,t},\; r_{i,t+k}\big), \qquad IC_{0\to h} = \operatorname{corr}_{\text{rank}}\big(s_{i,t},\; \textstyle\sum_{k=1}^{h} r_{i,t+k}\big)
```

The marginal IC\_k asks whether today's signal predicts the return on day t + k alone. Plotting it against k gives the signal's lead window: where it is positive, where it peaks, how fast it falls, and whether it turns negative (reversal). The cumulative IC from 0 to h is what a strategy holding for h days actually earns. For daily cross-sectional equity signals, an IC of 0.02 to 0.05 is typical of a usable signal; anything above 0.10 deserves suspicion of look-ahead bias.

### Decay, holding period and turnover

- A signal whose own autocorrelation is ρ per day has a half-life of ln 2 / (−ln ρ) days. Turnover scales roughly with 1 / half-life.
- The holding period should be about where the marginal IC, net of trading costs per day held, falls to zero. Holding longer earns nothing; holding shorter pays costs for edge you have not collected yet.
- Smoothing a signal (decay\_linear, an EMA) lowers turnover but adds lag. The lag in bars is computed in "Indicator lag" below; it must be shorter than the signal's lead window or the smoothing eats the edge.
- Break-even cost: gross return per trade divided by turnover. If the round-trip cost from the spread and square-root impact exceeds it, the signal is not tradable at your size.

### The fundamental law of active management

```latex
IR \approx IC \times \sqrt{\text{breadth}} \times TC
```

Grinold (1989) showed that the information ratio grows with skill (IC) and with the number of independent bets per year (breadth). Clarke, de Silva and Thorley (2002) added the transfer coefficient TC, the share of the signal that survives position limits and constraints. For a 435-name watchlist rebalanced weekly, nominal breadth is about 22,600 bets a year, but names and weeks are correlated, so effective breadth is far lower. The practical reading: a weak but broad cross-sectional signal (IC 0.02 across hundreds of names) can beat a strong narrow one (a perfect read on three names), which is why the 101 Alphas work as a composite and not one at a time.

### Measuring lead and lag between two series

| Tool | Question | Note |
| --- | --- | --- |
| IC decay curve | How many days ahead does a signal predict? | The main tool for single-stock signals |
| Cross-correlation function | Does series X lead series Y, and by how many bars? | corr(x\_t, y\_{t+k}) over k = −20 to +20 |
| Granger causality | Do past X values improve a forecast of Y beyond Y's own past? | VAR-based F-test; prediction, not cause |
| Hayashi-Yoshida estimator | Lead-lag between assets that trade at different times | For intraday and cross-market data |
| Event-time average | How does price behave k days after an event? | For gaps, EPs and breakouts |

### Validation designed for overlapping horizons

A 5-day forward-return label overlaps the next four days' labels, so ordinary k-fold cross-validation leaks information. López de Prado (2018) recommends purging training rows whose label windows overlap the test fold and adding an embargo gap after it. Bailey and López de Prado (2014) give the deflated Sharpe ratio, which discounts a backtest's Sharpe for the number of trials run. Your walk-forward, split-half and BH q-value checks are the same idea.

## Lead/lag horizon map

Signal families fall into three speed bands: intraday (minutes to a session), short (1 to 20 days) and slow (1 to 12 months), with reversal waiting at both ends of the slow band.

> Chart: lead/lag horizon map. Live version on the Signals page (`pages/2_Signals.py`).

Use the map to match holding periods to signals. Holding past the right end of a family's window adds risk without adding edge, and exiting before the left end pays costs before the edge arrives. A 2-to-5-day burst trade should take its timing from the blue families and its universe from the slow ones: momentum and 52-week-high nearness pick which names to watch, while volume, gap and short-term alphas pick the day. Every window here is a hypothesis; the IC decay curve on your own panel is the measurement that replaces it.

## Indicator lag: how far behind price each tool runs

Every smoothed indicator reports where price was, on average, some number of bars ago. That delay is its lag, and it is exact for linear filters: the weighted average age of the bars it uses.

```latex
\text{lag} = \frac{\sum_{k\ge 0} k\,w_k}{\sum_{k\ge 0} w_k} \qquad \text{SMA}_n: \tfrac{n-1}{2} \qquad \text{EMA}, \alpha = \tfrac{2}{n+1}: \tfrac{1-\alpha}{\alpha} = \tfrac{n-1}{2} \qquad \text{decay\_linear}_n: \tfrac{n-1}{3}
```

| Indicator | Setting | Lag (bars) | Calendar lag | Note |
| --- | --- | --- | --- | --- |
| SMA or EMA | 10 day | 4.5 | about 1 week | Burst-timing scale |
| EMA | 21 day | 10 | 2 weeks |  |
| SMA | 50 day | 24.5 | about 5 weeks | Minervini and O'Neil reference line |
| SMA | 200 day | 99.5 | about 5 months | Trend Template; very slow to confirm a top |
| SMA | 30 week (Weinstein) | 14.5 weeks | about 3.5 months | Stage changes confirm months after the price turn |
| Linear-decay MA (decay\_linear in the 101 Alphas) | n | (n − 1)/3 |  | A third less lag than an SMA of the same length |
| Wilder smoothing (RSI, ATR) | 14 | 13 | about 2.5 weeks | Wilder's α = 1/14 equals an EMA of 27 |
| Bollinger midline | 20 | 9.5 | 2 weeks |  |
| MACD line | 12, 26 | between 5.5 and 12.5 | 1 to 2.5 weeks | On a steady trend the line equals 7 × the slope per bar |
| MACD signal line | 9 on MACD | about 4 more |  | Crossovers trail slope changes by roughly 2 to 3 weeks |
| Rate of change / momentum | n day | slope measured n/2 bars ago |  | 12-1 momentum describes the trend centered about 6.5 months ago |
| DEMA, Hull MA | n | near 0 on linear trends |  | Remove lag by extrapolating; overshoot at turns |
| Kernel regression, HP filter | two-sided | negative (uses future bars) |  | Look-ahead bias in backtests unless made one-sided |

### The lag-noise trade-off

For an SMA over noisy returns, noise falls like 1/√n while lag grows like n/2. Halving the noise costs four times the lag. That is why fast breakout systems use short lookbacks and accept noise, and why momentum signals with 6- to 12-month lookbacks can afford heavy smoothing: their lead window (months) is much longer than their lag.

Two practical rules for an algo:

1. An indicator is useful for timing only when its lag is shorter than the lead window of the signal it times. A 200-day MA (lag about 100 days) cannot time a 2- to 5-day burst; it can only filter the universe.
2. Two-sided smoothers (kernel regression, the HP filter, centered moving averages) belong in research plots, never in a backtest's signal. Hamilton (2018) shows how the HP filter manufactures patterns at the end of a series.

## Foundations: log prices, returns and growth types

Almost every serious price signal works in log space, because stock prices compound. A stock that grows at a steady rate is a curve on a dollar chart and a straight line on a log chart, so trends, distances and volatilities measured in logs are comparable across time and across tickers.

### Log returns vs simple returns

```latex
r_t = \ln\frac{C_t}{C_{t-1}}, \qquad R_t = \frac{C_t}{C_{t-1}} - 1, \qquad r_t = \ln(1 + R_t)
```

- Log returns add across time: the 20-day log return is the sum of 20 daily log returns. Simple returns add across a portfolio on one day. Use logs for time-series signals and simple returns for portfolio P&L.
- Log returns are symmetric: +10% then −10% in simple terms nets −1%, while +0.0953 and −0.0953 in logs nets exactly zero.
- The two diverge for big moves. A +50% gap is r = 0.405; a −50% crash is r = −0.693. Episodic-pivot thresholds stated in percent should be converted before mixing with log-return features.
- Volatility drag: if log returns have mean μ and variance σ², the median price grows at μ while the mean simple return is about μ + σ²/2. High-volatility names need more arithmetic return to match the same compounded growth.

```latex
\mathbb{E}[R] \approx \mathbb{E}[r] + \tfrac{1}{2}\sigma^2
```

### The five growth types and how to recognize them

| Growth type | Model | Straight line on | Log return over time | Trading reading |
| --- | --- | --- | --- | --- |
| Linear (arithmetic) | P\_t = a + b·t | Dollar chart | Falls as b / P\_t | Fading trend; same dollar gain is a shrinking % gain. Typical of mature, range-bound or bond-like names |
| Exponential | P\_t = P\_0·e^{g t} | Semi-log chart (log price vs time) | Constant g | Healthy Stage 2 compounding; MA slopes in % stay steady |
| Power law | P\_t = A·t^β | Log-log chart (log price vs log time) | Falls as β / t | Decelerating growth that never stops; long-run index and network-adoption curves |
| Super-exponential | P\_t = A + B(t\_c − t)^m, 0 < m < 1 | Nothing: convex even on a semi-log chart | Rising | Blow-off / bubble regime; the growth rate itself accelerates (Sornette LPPLS) |
| Logistic (saturating) | P\_t = K / (1 + e^{−g(t−t\_0)}) | Logit of P/K vs time | Falls toward zero | S-curve adoption; Stage 3 topping as price approaches a ceiling |

The test is simple: plot the same series three ways (dollar vs time, log vs time, log vs log time) and see which one is straightest. Section "Scaling & growth-type diagnostics" turns that eyeball test into regressions.

### Price process models behind the signals

- Geometric Brownian motion (GBM): log price is a random walk with drift. Implies exponential expected growth, normal log returns, volatility that scales with √T. This is the Black-Scholes world.
- Arithmetic Brownian motion: price itself is a random walk (Bachelier, 1900). Implies linear expected growth and allows negative prices. Used for spreads, rates and oil in 2020.
- Ornstein-Uhlenbeck: log price (or a spread) is pulled back to a mean at speed κ. The basis of mean-reversion and pairs signals.
- Fractional Brownian motion: increments correlated with Hurst exponent H. H > 0.5 trends, H < 0.5 mean-reverts, H = 0.5 is GBM. Your regime-conditional Hurst of about 0.59 to 0.61 sits in mildly persistent territory.

```latex
d\ln S_t = (\mu - \tfrac{1}{2}\sigma^2)dt + \sigma dW_t \quad\text{(GBM)}\qquad dX_t = \kappa(\theta - X_t)dt + \sigma dW_t \quad\text{(OU)}
```

### Stylized facts every price/volume signal must respect

Cont (2001) lists the empirical regularities any model or signal has to live with:

1. Daily returns show almost no linear autocorrelation, so raw return momentum at 1-day lags is weak.
2. Absolute and squared returns stay autocorrelated for weeks to months (volatility clustering, long memory in volatility).
3. Return distributions have heavy tails, with a tail exponent around 3 for individual stocks.
4. Volatility rises after price falls (leverage effect).
5. Volume and volatility move together, and both are heavy-tailed, so volume signals are usually built on ln(V) or on V divided by its own moving average.
6. Gains and losses are asymmetric: big drawdowns, slower rallies.

Practical rule: transform volume with a log or a ratio before it enters any correlation, and transform price with a log before it enters any regression or slope.

## Scaling & growth-type diagnostics

Two questions separate a trend you can ride from noise: does the price grow linearly, exponentially, as a power law or faster than exponentially, and do its moves scale like a random walk (√T) or faster or slower? Every tool below answers one of them, and all of them work on log prices.

| Diagnostic | Question it answers | Input | Reading | Source |
| --- | --- | --- | --- | --- |
| Three-plot regression | Linear, exponential or power-law growth? | P, ln P, ln t | Highest R² on the straightest plot | Classical; see below |
| Log-quadratic curvature | Is growth accelerating? | ln P | c > 0 super-exponential, c ≈ 0 exponential, c < 0 decelerating | Classical; used in LPPLS pre-screens |
| Box-Cox growth dial | Which power of P is linear in time? | P | λ = 1 linear, λ → 0 exponential, λ < 0 explosive | Box & Cox (1964), applied to the price path |
| Exponential-regression momentum | How strong and clean is the compounding? | ln P | Annualized slope × R² | Clenow, Stocks on the Move (2015) |
| Hurst exponent, R/S | Persistent or anti-persistent increments? | log returns | H > 0.5 trends, H < 0.5 reverts | Hurst (1951); Mandelbrot & Wallis (1969); Lo (1991) modified R/S |
| Detrended fluctuation analysis (DFA) | Hurst with trends removed | cumulative log returns | Slope of ln F(n) on ln n | Peng et al. (1994) |
| Multifractal DFA / generalized Hurst | Does H change with move size? | log returns | H(q) varies with q = multifractal | Kantelhardt et al. (2002); Di Matteo (2007) |
| Variance ratio | Does variance grow like T? | log returns | VR > 1 momentum, VR < 1 reversal | Lo & MacKinlay (1988) |
| Volatility-scaling slope | How does σ grow with horizon? | log returns | Slope of ln σ(T) on ln T = H | Direct consequence of self-similarity |
| Tail exponent (Hill, Clauset MLE) | How fat are the tails? |  | log returns |  |
| LPPLS | Faster-than-exponential bubble with a critical time? | ln P | Fit with 0.1 < m < 0.9, 6 < ω < 13 | Johansen, Ledoit & Sornette (2000); Filimonov & Sornette (2013) |
| Kaufman efficiency ratio / fractal dimension | How straight is the path? | P or ln P | ER near 1 = clean trend; D = 2 − H | Kaufman (1995); Mandelbrot (1982) |

### 1. The three-plot regression

Fit the same window three ways and compare fit quality. Time t is counted from the start of the base or move, so t ≥ 1.

```latex
\text{Linear: } P_t = a + b t \qquad \text{Exponential: } \ln P_t = a + g t \qquad \text{Power: } \ln P_t = a + \beta \ln t
```

R² values from different left-hand sides are not strictly comparable. A cleaner test fits all three on ln P (take ln of the linear fit's prediction) and compares residual sums of squares, or uses AIC. A Stage 2 leader should prefer the exponential fit; a leader rolling into Stage 3 usually drifts toward the power or linear fit first, because its percentage growth rate is falling.

### 2. Log-quadratic curvature (acceleration)

```latex
\ln P_t = a + b\,t + c\,t^2
```

The sign and t-stat of c classify the regime: c significantly positive means the log growth rate is rising (super-exponential, climax-run risk); c near zero means steady compounding; c negative means the trend is losing percentage speed. This is the scaling version of your narrative-acceleration idea (momentum\_10d − momentum\_20d), estimated with less noise because it uses every bar in the window.

### 3. Box-Cox growth dial

Find the λ that makes the transformed price most linear in time:

```latex
P_t^{(\lambda)} = \frac{P_t^{\lambda} - 1}{\lambda} = a + b\,t, \qquad P^{(0)} = \ln P
```

If P^λ is linear in t, then P = (a + bt)^{1/λ}. So λ = 1 is linear growth, λ = 0.5 is quadratic growth, λ → 0 is exponential, and λ < 0 with a positive slope is hyperbolic growth that blows up at a finite time, the same finite-time singularity LPPLS looks for. One number places a stock on the whole growth spectrum. This is a practical construction for this guide, not a published trading signal, so treat it as a research idea to test.

### 4. Exponential-regression momentum (Clenow)

Regress ln P on t over 90 trading days. Annualize the slope, then multiply by R² so that a jagged path ranks below a smooth one with the same slope.

```latex
\text{Score} = \left(e^{252\,g} - 1\right) \times R^2
```

Tags: LOG, SCALE. It is the most direct way to rank names by how exponential their growth is, and it pairs naturally with IBD RS, which only measures distance travelled.

### 5. Hurst exponent, three estimators

Rescaled range (R/S): split log returns into blocks of length n, compute the range of the cumulative deviations divided by the block standard deviation, average across blocks, and regress ln(R/S) on ln n. The slope is H. Lo (1991) showed classic R/S is biased by short-term autocorrelation and proposed a modified statistic that corrects for it.

DFA: integrate the demeaned log returns, fit a linear trend in each box of size n, take the RMS of residuals F(n), and regress ln F(n) on ln n. DFA is less fooled by slow trends than R/S, which matters for trending stocks.

Volatility-scaling slope: compute the standard deviation of T-day log returns for T = 1, 2, 5, 10, 20 and regress ln σ(T) on ln T. A random walk gives 0.5. Your War Room finding (H ≈ 0.59 to 0.61, with √T scaling losing at 5 to 10 days and the edge fading by 60 days) is exactly this diagnostic, and the horizon-dependence you saw is the signature that multifractal DFA is built to measure.

```latex
\sigma(T) = \sigma(1)\,T^{H} \;\Rightarrow\; \ln\sigma(T) = \ln\sigma(1) + H\ln T
```

### 6. Variance ratio

```latex
VR(q) = \frac{\operatorname{Var}(r_t + \dots + r_{t-q+1})}{q\,\operatorname{Var}(r_t)} \approx 1 + 2\sum_{k=1}^{q-1}\left(1 - \tfrac{k}{q}\right)\rho_k
```

VR is a weighted sum of autocorrelations. Lo and MacKinlay (1988) used it with heteroskedasticity-robust standard errors to reject the random walk for weekly US returns, driven mostly by small stocks. Read it per stock over a rolling year: VR(5) and VR(20) above 1 favor breakout and continuation entries; below 1 favor pullback and reversal entries.

### 7. Tail exponent

For the largest k absolute log returns, the Hill estimator gives the tail index α. Gabaix et al. (2003) report α near 3 for stock returns. Clauset, Shalizi and Newman (2009) warn that least-squares fits on log-log histograms are biased and give a maximum-likelihood fit plus a goodness-of-fit test. For trading, a falling α on a stock means fatter tails: wider stops or smaller size, and options look cheap relative to Black-Scholes in the wings.

### 8. LPPLS: the super-exponential bubble model

```latex
\ln P_t = A + B(t_c - t)^m + C(t_c - t)^m\cos\!\big(\omega\ln(t_c - t) - \phi\big)
```

The Johansen-Ledoit-Sornette model treats a bubble as growth faster than exponential, driven by positive feedback, ending at a critical time t\_c and decorated by log-periodic oscillations. It is always fit to log price. Filimonov and Sornette (2013) rewrote it so only three nonlinear parameters (t\_c, m, ω) need searching, which makes rolling fits practical. The LPPLS confidence indicator fits many windows and reports the share that pass the parameter filters; a rising share on a parabolic leader is a climax-run warning, not a short signal by itself.

### 9. Path-straightness measures

```latex
ER_n = \frac{|C_t - C_{t-n}|}{\sum_{i=0}^{n-1}|C_{t-i} - C_{t-i-1}|}
```

Kaufman's efficiency ratio is net move over total path length; computed on ln C it becomes scale-free. It is near 1 for a clean trend and near 0 for chop. The fractal dimension of the path is D = 2 − H, so straighter paths have lower D.

### How to use these together

1. Screen with the cheap ones: exponential-regression R², log curvature c, efficiency ratio.
2. Classify regime per stock with rolling H (DFA) and VR(5), VR(20).
3. Match the entry style to the regime: H > 0.55 and VR > 1 gets breakouts and continuation; H < 0.45 and VR < 1 gets pullback and reversal entries.
4. Flag climax risk with c > 0 plus LPPLS confidence; tighten trailing stops rather than adding.

# Part II · Signal library, fastest horizon to slowest

## Category F · Microstructure from OHLCV (minutes to 1 day)

Without tick data you can still estimate spreads, price impact and buy-sell imbalance from daily or minute bars. These numbers are less alpha than risk and cost controls, but they decide whether a signal survives trading costs, and imbalance measures do carry short-horizon information.

| Measure | Formula | Tags | Paper | Use |
| --- | --- | --- | --- | --- |
| Roll spread | 2√(−cov(ΔP\_t, ΔP\_{t−1})) | ARITH (use ln P for a relative spread) | Roll (1984) | Cost estimate; fails when covariance is positive |
| High-low spread | from two-day vs one-day ln(H/L)² | LOG | Corwin & Schultz (2012) | Cost estimate on daily bars |
| Close-high-low spread | 4·E\[(c\_t − η\_t)(c\_t − η\_{t+1})\], η = mid of ln H and ln L | LOG | Abdi & Ranaldo (2017) | More robust than Corwin-Schultz |
| Amihud illiquidity | mean | R | / dollar volume | ARITH ratio |
| Kyle's lambda | slope of Δln P on signed dollar volume | LOG | Kyle (1985) | Price impact; Amihud is its daily proxy |
| Pastor-Stambaugh gamma | coefficient on sign(r)·dollar volume in next-day return | LOG | Pastor & Stambaugh (2003) | Reversal induced by order flow |
| Bulk volume classification | V\_buy = V · Φ(ΔP / σ\_ΔP) per bar | LOG if Δ ln P | Easley, López de Prado & O'Hara (2016) | Buy/sell split without ticks |
| VPIN | Σ | V\_buy − V\_sell | / (n · bucket size) over volume buckets | RATIO |
| Close location value | ((C − L) − (H − C)) / (H − L) | RATIO | Practitioner (Chaikin) | Daily buy-pressure proxy |
| Square-root impact law | impact ≈ Y · σ · √(Q / V) | LOG, SCALE | Tóth et al. (2011); Bouchaud et al. | Cost of your own size |

### Lead/lag windows: microstructure

Microstructure effects live and die within the trading day. For a daily or weekly swing algo they belong in the execution and filter layers, not in the forecast.

| Signal | Lookback | Leads returns | Fades | Reverses | Lags price |
| --- | --- | --- | --- | --- | --- |
| Bid-ask bounce, last-bar move | 1 bar | Next bar, with opposite sign | Under an hour | It is the reversal | None |
| Order-flow imbalance (BVC on minute bars) | 1 to 30 minutes | Next minutes, mostly same-bar price change | Within the hour | Partly, as temporary impact decays | Bucket length |
| VPIN | About one day of volume buckets | Volatility over the next hours, not direction | Hours | No | One bucket window |
| Spread estimates (Corwin-Schultz, Abdi-Ranaldo) | 2 days to 1 month | Not a return predictor; a cost forecast | Updates monthly | No | Half the averaging window |
| Amihud illiquidity | 1 to 12 months | Monthly returns (illiquidity premium) | Months | No | Half the window |
| Your own order's impact | Duration of the order | Moves price against you while you trade | Partly reverts in the hours to days after the order ends | Partial | None |

Algo use: compute spread and impact once a day as a gate (skip a name when the expected round-trip cost exceeds a quarter of the signal's expected move), and use minute-bar imbalance only to time entries inside the day you have already chosen to trade. Heston, Korajczyk and Sadka (2010) show that the short-term reversal at intraday horizons comes from liquidity imbalances lasting less than an hour, so chasing the first minutes of a move pays this cost.

### Spread estimators on daily bars

```latex
\beta = \sum_{j=0}^{1}\left[\ln\tfrac{H_{t+j}}{L_{t+j}}\right]^2,\quad \gamma = \left[\ln\tfrac{H_{t,t+1}}{L_{t,t+1}}\right]^2,\quad \alpha = \frac{\sqrt{2\beta}-\sqrt{\beta}}{3-2\sqrt2} - \sqrt{\frac{\gamma}{3-2\sqrt2}},\quad S = \frac{2(e^{\alpha}-1)}{1+e^{\alpha}}
```

Corwin and Schultz use a scaling argument: true volatility in the high-low range grows with the length of the window, while the spread component does not. Comparing a two-day range with two one-day ranges separates the two. Abdi and Ranaldo use the close's distance from the midpoint of the log high and low instead, which is less sensitive to overnight moves.

```latex
\hat S^2 = 4\,\mathbb{E}\big[(c_t - \eta_t)(c_t - \eta_{t+1})\big],\qquad c_t = \ln C_t,\; \eta_t = \tfrac12(\ln H_t + \ln L_t)
```

### The square-root law: a scaling law for your own trades

Across markets, the price impact of a metaorder of size Q grows like the square root of Q relative to daily volume V, scaled by daily volatility. It is a power law with exponent 0.5, the same kind of scaling relation as the Hurst analysis. Practical use: if you buy 1% of a name's daily volume and its daily σ is 4%, expect impact of about Y × 4% × √0.01 = Y × 0.4%, so roughly 0.2% to 0.4% with Y between 0.5 and 1. For thin names from the Barchart screen, that can exceed the edge of a short-horizon alpha.

### Order-flow imbalance from bars

Bulk volume classification splits each bar's volume into buys and sells using the standardized price change. On Massive minute bars it gives an intraday imbalance series; summed over the first hour it is a cleaner version of OBV. VPIN aggregates absolute imbalance over equal-volume buckets and rose sharply before the 2010 flash crash; for a swing trader its main use is spotting one-sided, toxic flow around breakouts and gaps.

## Category G · Gaps, overnight vs intraday, episodic pivots (intraday to 3 months; CND, EP)

A daily log return splits exactly into an overnight piece and an intraday piece, and the two behave like different assets. Big price shocks also split cleanly: moves backed by news drift, moves without news reverse. Both facts sit underneath episodic-pivot trading.

```latex
r_t = \underbrace{\ln\tfrac{O_t}{C_{t-1}}}_{\text{overnight / gap}} + \underbrace{\ln\tfrac{C_t}{O_t}}_{\text{intraday}}
```

Only log returns add up like this; simple returns do not. Any gap study should be done in logs.

| Signal | Formula | Tags | Paper | Code |
| --- | --- | --- | --- | --- |
| Overnight-intraday tug of war | momentum in overnight returns, reversal in intraday returns, by investor clientele | LOG | Lou, Polk & Skouras (2019) | CND / MOM |
| Overnight sentiment | high overnight returns predict short-run continuation, then reversal | LOG | Aboody, Even-Tov, Lehavy & Trueman (2018) | CND |
| News vs no-news shocks | news-driven moves drift, no-news moves reverse | LOG | Chan (2003); Savor (2012) | EP |
| Earnings announcement return (EAR) | 3-day abnormal log return around earnings | LOG | Brandt, Kishore, Santa-Clara & Venkatachalam (2008); Chan, Jegadeesh & Lakonishok (1996) | EP |
| Post-earnings drift (SUE) | standardized earnings surprise | fundamental | Bernard & Thomas (1989) | EP |
| Intraday periodicity | a stock's return in a half-hour slot predicts the same slot on following days | LOG | Heston, Korajczyk & Sadka (2010) | intraday |
| Market intraday momentum | first half-hour return predicts last half-hour return | LOG | Gao, Han, Li & Zhou (2018) | intraday |
| Opening-range breakout | trade the break of the first 5 to 30 minutes' range in stocks in play | ARITH levels | Crabel (1990); Zarattini, Barbon & Aziz (2024, working paper) | ORB model |
| Gap zone | open vs prior high, close and low | RATIO, RANK | 101 Alphas #20 | CND |
| Gap hold | (C − O)/(H − L) on the gap day | RATIO | 101 Alphas #101 | CND |

### Lead/lag windows: gaps, intraday and events

This family spans the widest range: some effects resolve before the close, while news-backed shocks drift for months. Matching the holding period to the right row is most of the edge.

| Signal | Lookback | Leads returns | Fades | Reverses | Notes |
| --- | --- | --- | --- | --- | --- |
| Market intraday momentum | First 30 minutes | Last 30 minutes of the same day | By the close | No | Gao, Han, Li & Zhou (2018); index level |
| Opening-range breakout | First 5 to 30 minutes | Rest of the session; swing variants a few days | Mostly by the close | Failed breaks reverse fast | Your ORB model's intraday and swing heads |
| Intraday periodicity | Same half-hour slot on prior days | Same slot on following days | Still significant after at least 40 trading days | No | Heston, Korajczyk & Sadka (2010); timing tool for entries |
| Overnight return momentum | 1 night to 1 month of overnight returns | Next overnight periods | Weeks to months | Intraday returns move the other way | Lou, Polk & Skouras (2019) |
| Overnight sentiment | Recent overnight returns | Next few days, continuation | About a week | Over the following weeks | Aboody, Even-Tov, Lehavy & Trueman (2018) |
| Gap close location (#101, #20) | Gap day | Next 1 to 5 days (101 Alphas holding range) | About a week | Faded gaps tend to keep fading | Measure in your Setup ledger |
| Abnormal volume on the event | 1 day to 1 week | Following month; one study puts it at 20 to 100 trading days | Slowly | No; the effect looks permanent | Gervais, Kaniel & Mingelgrin (2001) |
| News-backed price shock | Event day | 1 to 12 months of drift | Months | No-news shocks reverse within about a month | Chan (2003); Savor (2012) |
| Earnings announcement return | 3 days around earnings | Roughly the next 60 trading days | Concentrated before the next report | No | Brandt et al. (2008); Bernard & Thomas (1989) |

Algo use: an episodic-pivot system has three clocks. The open-to-close clock decides whether the gap holds (opening range, VWAP, close location). The 1-to-5-day clock is the burst. The 20-to-100-day clock is the drift that justifies keeping a runner tranche when the event is news-backed and volume was extreme.

### Why your episodic pivots should drift

Chan (2003) found that stocks with large moves on public news keep drifting in the same direction for months, while large moves with no news tend to reverse. Savor (2012) sharpened this: price shocks accompanied by analyst reports (information) drift, shocks without them reverse. The EP filter therefore needs three price-volume parts plus a catalyst check:

1. A large gap or day move (your 8%, 15%, 25% tiers).
2. Extreme relative volume (1.3x, 1.5x, 2x tiers), which Gervais, Kaniel and Mingelgrin show predicts returns on its own.
3. A strong close inside the bar (high #101), which separates held gaps from faded ones.
4. A real catalyst, which is what your Preflight Catalyst agent checks; price and volume alone cannot tell news from noise.

### EP tiers in log terms

| EP tier | Move (simple) | Move (log) | Volume multiple | ln(volume multiple) |
| --- | --- | --- | --- | --- |
| WATCH | 8% | 0.077 | 1.3x | 0.26 |
| STANDARD | 15% | 0.140 | 1.5x | 0.41 |
| STRONG | 25% | 0.223 | 2x | 0.69 |

In log terms the tiers are roughly evenly spaced in move size but the volume tiers are not; a continuous score such as log move × ln(volume multiple), ranked within the day's gappers, would use the information the tiers throw away.

### Overnight vs intraday as a clientele signal

Lou, Polk and Skouras (2019) show the momentum premium is earned overnight while other anomalies earn intraday, and attribute the split to different investor groups trading at the open and during the day. A practical feature: the 20-day sum of overnight log returns minus the 20-day sum of intraday log returns. Persistent positive overnight drift with intraday selling is a retail-enthusiasm pattern (Aboody et al.); the reverse, steady intraday accumulation with flat opens, is the institutional pattern that fits the War Room's preference for being in names under institutional buying.

## Category E · Formulaic alpha libraries (about 1 to 6 days)

The 101 Alphas are short-horizon price-volume signals: Kakushadze (2016) reports average holding periods of about 0.6 to 6.4 days, an average pairwise correlation of 15.9%, and returns that rise with volatility but not with turnover. They are built from a small operator set, and most of them combine two or three of the categories above. Decoding them by family shows what each one is really betting on.

### The 101 Alphas by family

This grouping is by formula, made for this guide; your `ID_TO_CAT` map may place a few differently.

| Family | Core idea | Representative formulas | Alphas | Scale behavior | Code |
| --- | --- | --- | --- | --- | --- |
| Price-volume divergence | Bet against price and volume rising together | #2: −corr(rank(Δ log V, 2), rank((C−O)/O), 6); #3: −corr(rank(O), rank(V), 10); #6: −corr(O, V, 10) | 2, 3, 6, 13, 14, 15, 16, 26, 40, 44, 45, 50, 55 | #2 uses log V and a return: invariant. Those ranking raw O or H across stocks are not | VWP |
| Conditional reversal / momentum | Follow a streak, fade everything else | #9: if ΔC held one sign for 5 days follow it, else fade; #19: −sign(7-day change) × (1 + rank(1 + 250-day return)) | 4, 9, 10, 12, 19, 24, 38, 46, 49, 51 | Dollar differences ΔC: anchor-dependent unless ranked per stock | MRV / MOM |
| VWAP location | Close vs the session's average price | #41: (H·L)^0.5 − VWAP; #42: rank(VWAP − C) / rank(VWAP + C); #57: −(C − VWAP) / decay(rank(ts\_argmax(C, 30)), 2) | 5, 11, 25, 27, 32, 41, 42, 47, 57, 61, 64, 74, 84 | Dollar gaps (#41) depend on price level; ln(C/VWAP) fixes it | VWP |
| Bar shape (candle) | Where the close sits in the bar, gap vs prior bar | #101: (C − O) / (H − L + 0.001); #20: −rank(O − H\_{t−1}) × rank(O − C\_{t−1}) × rank(O − L\_{t−1}); #53: −Δ((C−L)−(H−C))/(C−L), 9 | 18, 20, 33, 53, 54, 60, 101 | #101 and #53 are ratios: invariant (except the +0.001) | CND |
| Volatility | Penalize recent volatility or reward falling volatility | #1: argmax of signed squared downside sd; #22: −Δcorr(H, V, 5) × rank(sd(C, 20)); #34: short/long sd ratio | 1, 18, 22, 34, 40 | sd of returns: invariant; sd(C) in dollars: not | VOL |
| Range position / compression | Close location in an n-day range, breakouts from it | #23: if H > 20-day mean of H then −ΔH(2); #55: −corr(rank(stochastic %K, 12), rank(V), 6); #83: range/MA5 relative to (VWAP − C) | 23, 28, 35, 55, 83 | %K-style ratios invariant; raw H deltas not | CMP |
| Volume surge gate | Act only when volume beats its average | #7: if V > adv20 then −ts\_rank( | ΔC(7) | , 60) × sign(ΔC(7)) else −1; #43: ts\_rank(V/adv20, 20) × ts\_rank(−ΔC(7), 8) | 7, 17, 30, 35, 43, 52 |
| Industry-neutral | Same building blocks, demeaned within industry | IndNeutralize(x, IndClass.industry) | 48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100 | Depends on inputs | IND |

### Lead/lag windows: formulaic alphas

The 101 Alphas were built as daily-rebalanced, short-horizon signals: Kakushadze reports average holding periods of about 0.6 to 6.4 days. That makes them fast, high-turnover signals; on a weekly swing book they act best as entry timing and as features, not as standalone holdings. The paper gives holding periods only for the set as a whole, so the per-family windows below are estimates from each family's lookback; check them against IC decay on your panel.

| Family | Typical lookback | Leads returns | Fades | Reverses | Turnover |
| --- | --- | --- | --- | --- | --- |
| Price-volume divergence (#2, #3, #6, #13, #15, #16) | 3 to 10 days | 1 to 5 days | Within about a week | Often flips sign after the first few days | High |
| Conditional reversal (#4, #9, #10, #12) | 1 to 9 days | 1 to 3 days | Days | Built as reversal already | Very high |
| VWAP location (#41, #42, #57) | 1 day | Next 1 to 2 days | Days | Mixed | Very high |
| Bar shape (#101, #20, #53, #54) | 1 to 9 days | 1 to 5 days | About a week | Depends on trade type (see Alpha Map) | High |
| Volatility (#1, #22, #34, #40) | 2 to 20 days | Days to weeks | Slower than price-volume alphas | Rarely | Medium |
| Volume-gated (#7, #17, #43) | 7 to 60 days | Several days | About a week | Mixed | Medium |
| Long-window mixes (#19 uses 250 days, #52 uses 240) | Up to a year | Weeks | Weeks | Rarely | Lower |

Delay matters. The paper distinguishes delay-0 alphas, which trade at the same close they read, from delay-1 alphas, which trade the next day. For an algo that computes after the close and enters at the next open, every alpha is effectively delay-1, so the first day of lead in a delay-0 alpha is lost. Measure IC\_k for k = 1 to 10 on your panel and keep only families whose IC is still positive at k = 2 or later.

### Which of the 101 are safe across price levels

Tu, Xiang and Huang (2026) built a type checker that certifies, from syntax alone, whether a formula's value survives rescaling a stock's prices (as happens when the split-adjustment anchor moves). It certifies 17 of the 101 and rejects 84; re-running the rejected ones on re-anchored data changed the values of 82 of them, mostly through cross-sectional ranks of raw price levels. Log returns and price ratios pass; bare prices and ranks of price levels fail.

Two practical consequences for your panel:

- A formula like rank(open) ranks stocks by share price. Inside a correlation or product it quietly adds a low-price or high-price tilt, which on a Barchart-sourced universe full of cheap biotechs can dominate the signal.
- Results can shift when Massive or yfinance re-adjusts history after a new split. Freezing an adjusted panel and re-computing after a corporate action should give identical values for a scale-safe alpha. That is a cheap unit test to add to `alpha_features.py`.

The fix is mechanical: replace bare prices with ratios to the stock's own close (O/C, H/C, VWAP/C), replace dollar differences with log differences, and keep cross-sectional ranks for returns and ratios only.

### Your #101 sign finding, explained

Alpha #101, (C − O)/(H − L), is long when the bar closes near its high: a bar-shape momentum signal. Several of its candle-family mates (#20, #53, #54, #33 used with negative signs) are written as fades. So in a PCA of the family, #101 loads opposite to the others. Before equal-weighting a CND composite, align every member so that a high value means the same thing (for example, strong close = high), then let the regression or ledger decide whether the category is momentum or reversal for each trade type.

### Qlib Alpha158

Microsoft's Qlib ships Alpha158: 9 bar-shape features (KMID = (C−O)/O, KLEN = (H−L)/O, KMID2 = (C−O)/(H−L), upper and lower shadows, KSFT), price levels divided by close, and about 29 rolling operators at windows 5, 10, 20, 30 and 60 days.

| Alpha158 group | Features | Tags | Note |
| --- | --- | --- | --- |
| Bar shape | KMID, KLEN, KMID2, KUP, KUP2, KLOW, KLOW2, KSFT, KSFT2 | RATIO | Same ideas as the CND family, all normalized |
| Trend | ROC, MA, BETA (slope of close over d / close), RSQR, RESI | RATIO | Linear regression on close, not ln close; a log version measures exponential growth directly |
| Position | MAX, MIN, QTLU, QTLD, RANK, RSV, IMAX, IMIN, IMXD | RATIO, RANK | Stochastic-style range location and days since high or low |
| Volatility | STD | RATIO | sd of close / close |
| Price-volume | CORR = corr(C, ln(V+1)), CORD = corr(C/C\_{t−1}, ln(V/V\_{t−1}+1)) | LOG volume | The cleaner version of the 101's divergence family |
| Up/down counting | CNTP, CNTN, CNTD, SUMP, SUMN, SUMD | RATIO | CNTP − CNTN is the frog-in-the-pan idea; SUMP is RSI |
| Volume | VMA, VSTD, WVMA, VSUMP, VSUMN, VSUMD | RATIO | Volume normalized by current volume |

Every Alpha158 feature divides by the current close or volume, so the set is scale-safe by design. It is a good template for rewriting the anchor-dependent 101 Alphas.

### Guotai Junan Alpha191

A 2017 Guotai Junan Securities report built a style-neutral stock selection system from close to 200 short-horizon alphas computed only from daily price and volume. Many reuse WorldQuant operators. Du, Walter and Ulrich (2026) tested them on US stocks with double-selection LASSO and found 17 of them still add explanatory power after controlling for 151 known factors. That makes Alpha191 a reasonable second library to mine once the 101 pipeline is clean.

### Machine-mined formulaic alphas

Genetic programming and reinforcement learning now search the operator grammar automatically (for example AlphaGen, Yu et al., KDD 2023, which mines a set of alphas that work well together rather than one at a time). The anchor-dependence paper is a warning for this route: a miner will happily discover price-level artifacts unless the grammar forbids them.

## Category B · Reversal & mean reversion (1 day to 1 month; MRV)

At horizons under a month, and again beyond about three years, returns tend to reverse. Short-term reversal is mostly a payment for supplying liquidity to whoever pushed the price, which is why it is strongest in illiquid names and in stressed markets.

| Signal | Formula | Tags | Paper | Code |
| --- | --- | --- | --- | --- |
| 1-month reversal | −(sum of r over last 21 days) | LOG, RANK | Jegadeesh (1990) | MRV |
| 1-week reversal | −(5-day return) | LOG, RANK | Lehmann (1990) | MRV |
| Contrarian decomposition | weights ∝ −(r\_i − market r) | ARITH | Lo & MacKinlay (1990) | MRV |
| Residual reversal | −(1-month residual return vs factors) / residual σ | LOG, RANK | Blitz, Huij, Lansdorp & Verbeek (2013) | MRV |
| Liquidity-conditioned reversal | reversal × illiquidity (Amihud) | LOG, RANK | Avramov, Chordia & Goyal (2006); Nagel (2012) | MRV + VOL |
| Long-term reversal | −(36- to 60-month return) | LOG, RANK | De Bondt & Thaler (1985) | MRV |
| OU s-score | (X\_t − m) / σ\_eq on cumulative residuals | LOG | Avellaneda & Lee (2010) | MRV |
| Pairs distance | spread of normalized log prices | LOG | Gatev, Goetzmann & Rouwenhorst (2006) | MRV |
| Cointegration spread | ln P\_A − β ln P\_B, ADF-tested | LOG | Engle & Granger (1987) | MRV |
| Half-life of reversion | −ln 2 / b from Δln P\_t = a + b ln P\_{t−1} | LOG, SCALE | OU discretization | MRV |
| Z-score to MA | (ln C − mean of ln C over n) / sd | LOG | Bollinger-band family | MRV |
| RSI(2) | 100 − 100/(1 + avg gain / avg loss), 2 days | ARITH ratio | Connors (practitioner) | MRV |
| Internal bar strength (IBS) | (C − L) / (H − L) | RATIO | Practitioner; see Category D | CND |
| 101 Alphas #4 | −ts\_rank(rank(low), 9) | RANK | Kakushadze (2016) | MRV |
| 101 Alphas #9 / #10 | follow Δclose if the last 5 (4) days all agree in sign, else fade it | ARITH | Kakushadze (2016) | MRV |
| 101 Alphas #12 | sign(Δvolume) × (−Δclose) | ARITH | Kakushadze (2016) | MRV |
| 101 Alphas #33 | rank(−(1 − open/close)) | RATIO, RANK | Kakushadze (2016) | MRV / CND |

### Lead/lag windows: reversal

Reversal has two separate horizons: days to a month (liquidity) and three to five years (overreaction). Between them sits the momentum window, which is why the classic momentum signal skips the latest month.

| Signal | Lookback | Leads returns | Fades | Reverses | Notes |
| --- | --- | --- | --- | --- | --- |
| 1-week reversal | 5 days | Next week | By about 2 weeks | It is the reversal | Lehmann (1990); strongest in illiquid names |
| 1-month reversal | 21 days | Next month | Month 2 | Momentum takes over from month 2 | Jegadeesh (1990); weak in large caps under value weighting (Hou, Xue & Zhang) |
| Residual reversal | 21 days of factor residuals | Next month | Month 2 | — | More robust than raw reversal |
| Liquidity-provision reversal | Days | Days to weeks | Fast in calm markets | — | Pays most right after volatility spikes (Nagel, 2012) |
| OU s-score vs sector ETF | 60 days to estimate | Until the spread reverts | Half-life under about 21 days in Avellaneda-Lee's filter | — | Exit rules handle the horizon |
| RSI(2), IBS, z-score to MA | 2 to 20 days | 1 to 5 days | About a week | — | Practitioner; trade only inside uptrends |
| Long-term reversal | 36 to 60 months | Next 1 to 3 years | Years | — | De Bondt & Thaler (1985); concentrated in January |

Algo use: a reversal entry should have a time stop equal to roughly two half-lives. If the spread or z-score has not reverted by then, the model was wrong about the regime (the name was trending, H > 0.5), and holding longer turns a reversal trade into an unplanned momentum short or long.

### Why short-term reversal pays

Jegadeesh (1990) and Lehmann (1990) found that last month's and last week's losers beat last week's winners. Lo and MacKinlay (1990) then showed that much of that profit comes from lead-lag effects between stocks rather than each stock overreacting. Nagel (2012) treats reversal returns as the price of providing liquidity: they rise sharply when VIX spikes and market makers pull back. That connects directly to your regime model: reversal entries should be sized up after volatility shocks, not during calm uptrends.

### The Avellaneda-Lee OU recipe

1. Regress each stock's daily log return on its sector ETF's log return over 60 days; keep the residuals.
2. Cumulate residuals into X\_t and fit an AR(1): X\_{t+1} = a + b X\_t + ε.
3. Recover OU parameters and the equilibrium spread.

```latex
\kappa = -\ln(b)\cdot 252, \quad m = \frac{a}{1-b}, \quad \sigma_{eq} = \sqrt{\frac{\operatorname{Var}(\varepsilon)}{1-b^2}}, \quad s = \frac{X_t - m}{\sigma_{eq}}
```

4. Trade only fast reverters (the paper keeps κ above 252/30, a mean-reversion time under 30 trading days and a half-life under about 21). Open long below s = −1.25, close above −0.50; open short above +1.25, close below +0.75.

Everything runs on log returns, so the signal is scale-free. In War Room terms this is a sector-relative pullback detector: a Stage 2 leader with s near −1.5 against its ETF is a dip inside relative strength, not a breakdown.

### Half-life as a growth-type test

The AR(1) slope b on log price is a direct test of whether a stock behaves like a random walk (b = 0), a mean reverter (b < 0) or an explosive process (b > 0). Its half-life ln 2 / κ tells you how long a pullback entry should be given to work. A half-life longer than your holding period means the reversion edge cannot pay you in time.

### Volume and reversal

- Price moves on high volume reverse less than moves on low volume (Campbell, Grossman & Wang, 1993; covered in Category C). Alpha #12 encodes the opposite sign of that idea over one day: fade the price change when volume rose.
- Reversal profits concentrate in illiquid stocks (Avramov, Chordia & Goyal, 2006), so a reversal signal should be read together with the Amihud ratio.

### When mean reversion fails

At the 1-week horizon reversal fights momentum, and in strong trends (H > 0.55, VR > 1) the trend wins. Your Alpha Map already found the textbook reading: MRV low helps failed-bounce shorts and MRV high helps rebounds. Reversal signals are best used as entry timing inside a momentum universe, not as a standalone stock picker.

## Category C · Volume, turnover & liquidity (1 day to 1 month; VWP, VOL)

Volume tells you who is behind a price move and how hard it was to make. The academic evidence splits into three ideas: unusually high volume attracts attention and predicts higher returns; price moves on high volume persist while those on low volume reverse; and illiquid stocks pay a premium. Almost every volume signal works on ln(V) or on V divided by its own average, because raw volume is heavy-tailed and trends with price and share count.

| Signal | Formula | Tags | Paper | Code |
| --- | --- | --- | --- | --- |
| High-volume return premium | volume today in top decile of its own last 50 days | RANK (time-series) | Gervais, Kaniel & Mingelgrin (2001) | VWP |
| Attention buying | abnormal volume, extreme returns, news | RATIO | Barber & Odean (2008) | VWP |
| Volume-conditioned autocorrelation | r\_{t+1} on r\_t × detrended log turnover | LOG | Campbell, Grossman & Wang (1993); Llorente, Michaely, Saar & Wang (2002) | MRV / VWP |
| Turnover level | V / shares outstanding, 12-month average | RATIO | Datar, Naik & Radcliffe (1998); Lee & Swaminathan (2000) | VOL |
| Volatility of turnover | sd of monthly turnover | RATIO | Chordia, Subrahmanyam & Anshuman (2001) | VOL |
| Amihud illiquidity | mean of | R\_t | / dollar volume\_t | ARITH ratio |
| Relative volume (RVOL) | V\_t / mean(V over 50 days) | RATIO | Practitioner | VWP |
| Up/down volume ratio | sum V on up days / sum V on down days, 50 days | RATIO | O'Neil / IBD Accumulation-Distribution | VWP |
| Pocket pivot | up-day V > max down-day V of last 10 days, near MAs | RATIO | Kacher & Morales (practitioner) | VWP |
| On-balance volume (OBV) | cumulative ±V by sign of ΔC | ARITH | Granville (1963) | VWP |
| Accumulation/distribution, Chaikin money flow | sum of ((C−L)−(H−C))/(H−L) × V over sum V | RATIO | Chaikin (practitioner) | VWP / CND |
| Money flow index | RSI computed on typical price × V | RATIO | Practitioner | VWP |
| VWAP distance | ln(C / VWAP) | LOG | Berkowitz, Logue & Noser (1988) on VWAP as a benchmark | VWP |
| Anchored VWAP | VWAP from an event bar (gap, IPO, earnings) | LOG | Shannon (practitioner) | VWP |
| Volume trend | MA of volume at many lags / current volume | RATIO | Liu, Zhou & Zhu (China trend factor) | VWP |
| 101 Alphas #3, #6 | −correlation(rank(open), rank(volume), 10); −correlation(open, volume, 10) | RANK | Kakushadze (2016) | VWP |
| 101 Alphas #13, #16 | −rank(covariance(rank(close or high), rank(volume), 5)) | RANK | Kakushadze (2016) | VWP |
| 101 Alphas #43 | ts\_rank(volume/adv20, 20) × ts\_rank(−Δclose over 7, 8) | RATIO, RANK | Kakushadze (2016) | VWP / MRV |
| 101 Alphas #41, #42 | (H·L)^0.5 − VWAP; rank(VWAP − C) / rank(VWAP + C) | ARITH / RANK | Kakushadze (2016) | VWP |

### Lead/lag windows: volume

Volume is one of the few inputs with documented lead over price, both within a stock (a volume shock precedes appreciation over weeks) and across stocks (heavily traded stocks absorb news first).

| Signal | Lookback | Leads returns | Fades | Reverses | Notes |
| --- | --- | --- | --- | --- | --- |
| Abnormal volume vs own last 50 days | 1 day to 1 week | Following month; another study puts the drift at 20 to 100 trading days | Slowly | No; looks permanent | Gervais, Kaniel & Mingelgrin (2001); stronger when the volume day had no extreme return |
| High-volume stocks vs low-volume stocks | Daily and weekly returns | Next day and next week of low-volume stocks | About a week | No | Chordia & Swaminathan (2000): volume leads across stocks |
| Volume × return interaction | 1 day | Next day | 1 to 2 days | High-volume moves reverse in large caps, continue in informed-trading names | Campbell, Grossman & Wang (1993); Llorente et al. (2002) |
| Turnover with momentum | 3 to 12 months | Months; high-volume winners lose momentum sooner | Within a year | High-volume winners reverse over 3 to 5 years | Lee & Swaminathan (2000), the momentum life cycle |
| Amihud illiquidity | 1 to 12 months | Monthly returns | Months | No | Premium mostly in small caps |
| RVOL intraday | Same-time-of-day average | Minutes to the session | By the close | — | Timing only |
| OBV, A/D, up/down volume ratio | 10 to 50 days | Practitioner claim: weeks | — | — | Lag equals half the smoothing window |
| Pocket pivot | 10 days | Days | — | — | Practitioner; untested |

Algo use: two volume features deserve a place in the forecast itself. The first is the abnormal-volume flag (the target of backlog item 2). The second is a cross-stock lead feature: for each low-volume name, the prior week's return of high-volume names in the same industry, which captures the Chordia-Swaminathan delay.

### The high-volume return premium

Gervais, Kaniel and Mingelgrin (2001) sort stocks by whether today's volume is extreme relative to the stock's own prior 49 days. Stocks with unusually high volume outperform over the next month, and unusually low-volume stocks underperform, regardless of the price move that came with the volume. The visibility explanation: a volume spike puts the stock on more investors' radar, raising future demand. This is the academic basis for RVOL screens and Stockbee-style volume-confirmed breakouts.

### When volume makes moves stick or fade

```latex
r_{i,t+1} = \alpha + (\beta_1 + \beta_2 V^{*}_{i,t})\,r_{i,t} + \varepsilon, \qquad V^{*} = \ln(\text{turnover}) - \text{its 200-day mean}
```

Campbell, Grossman and Wang (1993) found β₂ < 0 for indexes and large stocks: high-volume moves reverse because they reflect liquidity demand. Llorente, Michaely, Saar and Wang (2002) showed β₂ turns positive for stocks with more informed trading (small, high-spread names): high-volume moves continue because they carry information. Both use detrended log turnover. For a swing trader the regression is a per-stock test: estimate β₂ on a rolling year to learn whether a name's volume spikes tend to follow through or fade.

### Amihud illiquidity

```latex
ILLIQ_i = \frac{1}{D}\sum_{t=1}^{D}\frac{|R_{i,t}|}{\text{DollarVolume}_{i,t}}
```

The ratio is price impact per dollar traded. Amihud (2002) found illiquid stocks earn higher returns and that market-wide illiquidity shocks push prices down. Because it is a raw ratio it is extremely skewed: use ln(ILLIQ) or its cross-sectional rank. In your universe it is mostly a risk control (avoid names where your own order moves the price) and a conditioner for reversal signals.

### Accumulation signals from practice

OBV, Chaikin money flow, up/down volume ratio and pocket pivots all ask the same question: is volume heavier on up days than down days? None has strong standalone academic evidence. The academic analogue is order-flow imbalance (Category F). Treat them as confirmation features inside your conviction score, and normalize them: OBV in raw shares is meaningless across tickers, while OBV slope divided by average volume is comparable.

### VWAP as the reference price

VWAP is the average price paid by everyone during the session, so close above VWAP means late buyers were in control and most of the day's buyers are in profit. ln(C / VWAP) is scale-free; the raw difference in Alpha #41 is in dollars and needs a cross-sectional rank or division by price before it can be compared across tickers. On daily bars without true VWAP, the typical price (H + L + C)/3 is a stand-in, which turns VWAP alphas into close-location-in-range alphas, as your Alpha Map notes.

### Volume transforms that matter

- Use ln(V) or V / adv\_n, never raw V, in correlations and regressions.
- Use dollar volume (V × VWAP) for liquidity filters, share volume for accumulation signals.
- Volume follows a strong intraday U-shape and weekday pattern; compare a bar to the same time-of-day average when using intraday RVOL.
- Volume grows with market cap and price trends; detrend by the stock's own 50- to 200-day mean, as Campbell, Grossman and Wang do.

## Category D · Volatility, range & compression (1 day to 1 month; VOL, CMP)

Volatility signals do two jobs: they predict returns directly (low-volatility and lottery-stock anomalies) and they time entries (compression before expansion). The range estimators below squeeze far more information out of OHLC bars than close-to-close returns, and all of them are built on log prices.

### Lead/lag windows: volatility

Volatility is far more predictable than returns, and the lead runs mostly one way: returns lead volatility, not the reverse. Volatility signals forecast the size of the next move well and its direction poorly.

| Signal | Lookback | Leads | Fades | Reverses | Notes |
| --- | --- | --- | --- | --- | --- |
| Leverage effect | Today's return | Higher volatility after down days, over the next days | Weeks | — | Returns lead volatility |
| Volatility clustering (GARCH, HAR-RV) | 1 day, 1 week, 1 month | Next day to next month of volatility | Half-lives of weeks to months; long memory | — | Rough-vol evidence (H ≈ 0.1 in log volatility) explains the long memory |
| Compression (NR7, squeeze, low vol percentile) | 4 to 20 days | Range expansion over the next days to 2 weeks | 2 weeks | — | Direction-neutral |
| Idiosyncratic volatility | 1 month | Next month's returns (negative) | Months | — | Ang, Hodrick, Xing & Zhang (2006) |
| MAX (lottery) | 1 month | Next month's returns (negative) | Months | — | Bali, Cakici & Whitelaw (2011) |
| Realized skewness | 1 week of intraday returns | Next week's returns (negative) | Weeks | — | Amaya et al. (2015) |
| Low volatility / low beta | 1 to 5 years | Months to years of risk-adjusted return | Slow | — | Frazzini & Pedersen (2014) |

Algo use: volatility signals drive three things other than direction: position size (target volatility), stop distance (scaled by H, not √T), and option structure. The compression percentile is an entry trigger only when paired with a directional signal from Category A or G.

### Range-based volatility estimators

| Estimator | Uses | Efficiency vs close-to-close | Handles drift | Handles overnight gap | Paper |
| --- | --- | --- | --- | --- | --- |
| Close-to-close | C | 1× | Yes (demeaned) | Yes | Classical |
| Parkinson | H, L | about 5× | No | No | Parkinson (1980) |
| Garman-Klass | O, H, L, C | about 7× | No | No | Garman & Klass (1980) |
| Rogers-Satchell | O, H, L, C | about 8× | Yes | No | Rogers & Satchell (1991) |
| Yang-Zhang | O, H, L, C, prior C | up to about 14× | Yes | Yes | Yang & Zhang (2000) |

```latex
\sigma^2_{P} = \frac{1}{4\ln 2}\,\overline{\left(\ln\tfrac{H}{L}\right)^2} \qquad \sigma^2_{GK} = \overline{\tfrac12\left(\ln\tfrac{H}{L}\right)^2 - (2\ln2 - 1)\left(\ln\tfrac{C}{O}\right)^2}
```

```latex
\sigma^2_{RS} = \overline{\ln\tfrac{H}{C}\ln\tfrac{H}{O} + \ln\tfrac{L}{C}\ln\tfrac{L}{O}} \qquad \sigma^2_{YZ} = \sigma^2_{o} + k\,\sigma^2_{c} + (1-k)\,\sigma^2_{RS},\; k = \frac{0.34}{1.34 + \frac{n+1}{n-1}}
```

Here σ²\_o is the variance of overnight log returns ln(O\_t / C\_{t−1}) and σ²\_c the variance of open-to-close log returns. For gap-prone small caps in your universe, Yang-Zhang is the right default; Parkinson understates their risk because it ignores the gap.

Average true range (Wilder, 1978) is the practitioner cousin. It is in dollars (ARITH), so divide by price (ATR%) or compute it on log prices before comparing tickers or using it in stops across a universe.

### Volatility as a return predictor

| Signal | Formula | Direction | Tags | Paper |
| --- | --- | --- | --- | --- |
| Idiosyncratic volatility | sd of daily residuals from FF3, 1 month | High IVOL underperforms | LOG, RANK | Ang, Hodrick, Xing & Zhang (2006) |
| Low-volatility / betting against beta | total vol or beta rank | Low vol and low beta outperform risk-adjusted | LOG, RANK | Baker, Bradley & Wurgler (2011); Frazzini & Pedersen (2014) |
| MAX (lottery) | max daily return in the past month | High MAX underperforms | LOG/simple, RANK | Bali, Cakici & Whitelaw (2011) |
| Realized skewness | skew of intraday returns, 1 week | High skew underperforms | LOG | Amaya, Christoffersen, Jacobs & Vasquez (2015) |
| Downside volatility | sd of negative returns only | Conditioning variable | LOG | Ang, Chen & Xing (2006), downside risk |
| 101 Alphas #1 | rank(ts\_argmax(signedpower(returns < 0 ? stddev(returns, 20) : close, 2), 5)) − 0.5 | Mixed | ARITH, RANK | Kakushadze (2016) |
| 101 Alphas #34 | rank((1 − rank(sd(r, 2) / sd(r, 5))) + (1 − rank(Δclose))) | Favors falling short-term vol | RATIO, RANK | Kakushadze (2016) |

The low-volatility and MAX results cut against momentum breakout trading in one specific way: the names that go vertical on one huge day (high MAX) are, on average, the worst forward performers. The episodic-pivot exception is when the big day comes with earnings or news, extreme volume and a close near the high (Category G).

### Compression before expansion (CMP)

Volatility clusters, so a stretch of unusually small ranges forecasts a return to normal ranges. That says the move is coming, not which way. Direction has to come from trend, relative strength or volume.

| Signal | Formula | Tags | Source |
| --- | --- | --- | --- |
| NR7 / NR4 | today's H − L is the narrowest of the last 7 (4) days | ARITH (use ln H/L) | Crabel (1990), practitioner |
| Inside day | H\_t < H\_{t−1} and L\_t > L\_{t−1} | ordinal | Practitioner |
| Bollinger bandwidth squeeze | 4·sd(C, 20) / MA(C, 20) at a 6-month low | RATIO | Bollinger (practitioner) |
| Volatility contraction pattern | successive pullbacks shrinking, e.g. 25%, 12%, 6% | RATIO | Minervini (practitioner) |
| Realized-vol percentile | Yang-Zhang σ over 10 days vs its 1-year range | LOG, RANK | Combines Yang & Zhang with ranking |
| Short/long vol ratio | σ(5) / σ(60) | LOG | Practitioner; ties to Alpha #34 |
| HAR-RV forecast | RV\_{t+1} = a + b\_d RV\_d + b\_w RV\_w + b\_m RV\_m | LOG RV | Corsi (2009) |
| GARCH(1,1) | σ²\_t = ω + α ε²\_{t−1} + β σ²\_{t−1} | LOG | Bollerslev (1986) |

### Volatility scaling across horizons

The Black-Scholes convention multiplies daily σ by √T. That is only right when H = 0.5. With H ≈ 0.6, as your Hurst study found, 10-day volatility is about 10^0.6 / 10^0.5 ≈ 1.26 times the √T estimate. That matters for stop distances (a 10-day ATR-style stop set from daily σ × √10 is too tight for persistent names) and for comparing realized to implied volatility on the options desk. HAR-RV captures the same multi-horizon structure with daily, weekly and monthly RV terms and is the usual benchmark that fancier volatility models must beat.

### Rough volatility

Gatheral, Jaisson and Rosenbaum (2018) estimated the Hurst exponent of log realized volatility itself, not of price, and found H around 0.1: volatility is rough, far rougher than Brownian motion. This is the empirical basis for the rough-vol pricing models in the pricing section, and it explains why HAR-style models with a long memory in volatility forecast so well.

## Category A · Momentum & trend (1 to 12 months; MOM)

Momentum is the best-documented price-only anomaly: stocks that rose over the past 3 to 12 months, skipping the latest month, keep outperforming for months. The versions below differ in what "rose" means: total distance, distance from a high, smoothness of the path, or slope of a log-price fit.

| Signal | Formula (daily bars) | Tags | Paper | Code |
| --- | --- | --- | --- | --- |
| Cross-sectional 12-1 momentum | sum of r over t−252 to t−21 | LOG, RANK | Jegadeesh & Titman (1993) | MOM |
| Time-series momentum (TSMOM) | sign(12m excess return) × target vol / σ | LOG, RATIO | Moskowitz, Ooi & Pedersen (2012) | MOM |
| Intermediate momentum | return t−252 to t−126 vs t−126 to t−21 | LOG, RANK | Novy-Marx (2012) | MOM |
| IBD RS rating | 0.4(C/C63) + 0.2(C/C126) + 0.2(C/C189) + 0.2(C/C252), percentile | RATIO, RANK | O'Neil / IBD practice | MOM |
| 52-week-high nearness | C / max(H over 252) | RATIO | George & Hwang (2004) | MOM |
| Frog-in-the-pan (information discreteness) | sign(past return) × (%negative days − %positive days) | LOG sign, RANK | Da, Gurun & Warachka (2014) | MOM |
| Residual momentum | 12-1 sum of factor-model residuals / residual σ | LOG, RANK | Blitz, Huij & Martens (2011) | MOM, IND |
| Industry momentum | industry 6-month return | LOG, RANK | Moskowitz & Grinblatt (1999) | IND |
| Trend factor | cross-sectional regression on MA\_L / P for L = 3 to 1,000 days | RATIO | Han, Zhou & Zhu (2016) | MOM |
| Normalized trend signal | (P − MA\_n) / (σ · P) | RATIO | Lempérière et al. (2014), two centuries of trend following | MOM |
| Exponential-regression momentum | annualized slope of ln P × R² | LOG, SCALE | Clenow (2015) | MOM |
| Momentum acceleration | change in momentum: recent half minus older half | LOG | Gettleman & Marks (2006, working paper) | MOM |
| Volatility-managed momentum | momentum weight × target σ / realized σ of the strategy | LOG | Barroso & Santa-Clara (2015); Daniel & Moskowitz (2016) | sizing |
| Minervini Trend Template | 8 boolean conditions on MAs, 52-week range and RS | RATIO | Minervini practice | MOM |

### Lead/lag windows: momentum

Momentum is a slow signal with a long lead: it measures a trend centered months in the past and predicts months ahead. The main differences between versions are whether the effect later reverses and how far back their center of mass sits.

| Signal | Lookback | Centered how far back | Leads returns | Fades | Reverses |
| --- | --- | --- | --- | --- | --- |
| 12-1 cross-sectional momentum | Days 21 to 252 | About 136 trading days (6.5 months) | Months 1 to 12 | By about month 12 | Months 13 to 60 (Jegadeesh & Titman, 2001) |
| Time-series momentum | 12 months | About 126 days | Months 1 to 12 | About a year | Partly, beyond a year (Moskowitz, Ooi & Pedersen) |
| IBD RS (log form, weights 1.0/0.6/0.4/0.2 by quarter) | 252 days | About 89 trading days (4.2 months) | Weeks to months (practitioner) | — | Includes the 1-month reversal window it does not skip |
| 52-week-high nearness | 252 days | Today's price vs the high | 6 to 12 months | Slowly | No long-run reversal (George & Hwang) |
| Frog-in-the-pan, continuous momentum | 12 months | Path, not level | Months | Slowly | No reversal for continuous-information winners (Da et al.) |
| Industry momentum | 6 months | About 63 days | Strongest in the first month | Months | — |
| Trend factor | 3 to 1,000 days | Blend | 1 month (monthly rebalanced) | — | Includes reversal terms by design |
| Exponential-regression momentum | 90 days | About 45 days | Weeks to months (practitioner) | — | — |
| Momentum crash risk | Market drawdown and rebound | — | Losers rally hard in the 1 to 3 months after a bear-market rebound | — | Daniel & Moskowitz (2016) |

The IBD centroid comes from the log rewrite in this section: (1.0 × 0.5 + 0.6 × 1.5 + 0.4 × 2.5 + 0.2 × 3.5) / 2.2 ≈ 1.41 quarters ≈ 89 trading days. So IBD RS is a faster momentum signal than academic 12-1, centered about two months more recently, which suits a breakout trader who wants leaders that are leading now.

Algo use: momentum ranks change slowly, so rebalance weekly or monthly and let faster families (B, E, G) time entries into the top decile. The 13-to-60-month reversal window means a stock that has led for several years is a weaker momentum candidate than a fresh leader with the same 12-month return; the frog-in-the-pan and 52-week-high versions avoid most of that reversal.

### Why the skip month and the log matter

The most recent month carries short-term reversal (Category B), so classic momentum skips it. Summing log returns makes the 12-1 window exactly ln(C\_{t−21} / C\_{t−252}); ranking it cross-sectionally makes the log-vs-simple choice irrelevant for ordering but not for regressions or composites.

### IBD RS decoded in log space

Your IBD formula overlaps its quarters. Rewrite it with logs and quarterly log returns q1 (latest) to q4 (oldest):

```latex
0.4\ln\tfrac{C}{C_{63}} + 0.2\ln\tfrac{C}{C_{126}} + 0.2\ln\tfrac{C}{C_{189}} + 0.2\ln\tfrac{C}{C_{252}} = 1.0\,q_1 + 0.6\,q_2 + 0.4\,q_3 + 0.2\,q_4
```

So IBD RS is a linearly decaying weighted sum of quarterly log returns, with the latest quarter weighted five times the oldest. The ratio form you use now is close to this for moderate moves, but for big winners (a +200% year) the ratio form is dominated by the 12-month term. A log version ranks leaders more evenly and plugs straight into regressions. It also does not skip the last month, which is intentional for breakout trading: IBD RS deliberately keeps the recent strength that academic momentum throws away.

### 52-week-high nearness

George and Hwang (2004) found that how close a stock trades to its 52-week high predicts returns better than past returns themselves, and the profits do not reverse later. The usual explanation is anchoring: traders treat the high as resistance, so good news is absorbed slowly until price breaks through. This is the academic backbone of buying stocks near highs (Minervini's "within 25% of the 52-week high" condition, O'Neil's new-high breakouts).

### Frog-in-the-pan: smoothness beats size

```latex
ID = \operatorname{sign}(PRET) \times \left(\%\text{neg} - \%\text{pos}\right)
```

PRET is the formation-period return; %pos and %neg are the shares of positive and negative days. A low ID means the stock got there through many small up days (continuous information). Da, Gurun and Warachka (2014) show momentum falls steadily from strong continuation for continuous-information stocks to negative for discrete-information stocks with the same total return. For the War Room this argues against chasing names whose 6-month gain came from one or two gap days, unless the gap is itself the episodic-pivot setup.

### Trend factor: every moving average at once

Han, Zhou and Zhu (2016) compute MA\_L / P for lags from 3 to 1,000 days, regress next-month returns on all of them each month, average the coefficients over the prior year, and use the fitted value as the trend signal. It combines short-term reversal, momentum and long-term reversal in one number. Liu, Zhou and Zhu later added volume moving averages for China. All inputs are price ratios, so the signal is scale-free.

### Growth-type reading of momentum signals

- Distance signals (12-1 return, IBD RS, 52-week high) say how far a stock went, not how. A linear-growth stock and an exponential one can score the same.
- Path signals (frog-in-the-pan, efficiency ratio, R² of the log fit) say how smoothly it went.
- Shape signals (log curvature c, Box-Cox λ, momentum acceleration) say whether growth is speeding up or slowing.
- A robust leader screen needs one of each: high RS, smooth path, and curvature at or slightly above zero. Strongly positive curvature is the climax-run warning from the scaling section.

### Caveats

- Momentum crashes: after market rebounds from deep drawdowns, losers rip and momentum portfolios lose heavily (Daniel & Moskowitz, 2016). Scaling momentum by its own recent volatility cuts this risk (Barroso & Santa-Clara, 2015). For you, the regime model's AVOID and CASH states are the equivalent gate.
- Time-series momentum in single stocks is weaker and noisier than in futures; Huang, Li, Wang and Zhou (2020) argue much of the futures TSMOM evidence comes from pooling, not from each asset's own predictability.

## Category H · Chart patterns & technical rules (days to months)

The academic record on classic technical analysis is mixed: simple moving-average and breakout rules showed real predictive power in older data and in volatile, hard-to-value stocks, while most of the edge in index-level rules shrinks once you correct for testing many rules. Patterns defined geometrically can be detected algorithmically, and they do change the distribution of subsequent returns.

| Rule or pattern | Test | Finding (paraphrased) | Tags | Paper |
| --- | --- | --- | --- | --- |
| MA crossovers, trading-range breakouts | DJIA 1897–1986, bootstrap vs AR and GARCH nulls | Buy signals beat sell signals; nulls cannot explain it | ARITH levels | Brock, Lakonishok & LeBaron (1992) |
| Same universe of rules, out of sample | White's Reality Check over about 8,000 rules | Best rule's edge disappears after 1986 once data snooping is counted | — | Sullivan, Timmermann & White (1999) |
| Many rules with false-discovery control | FDR across thousands of rules | Little net outperformance after costs | — | Bajgrowicz & Scaillet (2012) |
| Head-and-shoulders, triangles, rectangles, double tops and bottoms | Kernel-regression smoothing of prices, then pattern matching | Patterns shift the distribution of next returns, more so on Nasdaq | LOG (on returns) | Lo, Mamaysky & Wang (2000) |
| Head-and-shoulders | Algorithmic detection on US stocks | Modest risk-adjusted predictive power | RATIO | Savin, Weller & Zvingelis (2007) |
| Support and resistance | Firms' published levels in FX | Trends tend to reverse at published levels and accelerate through them | ARITH levels | Osler (2000) |
| MA timing in the cross-section | 10-day MA rule on volatility-sorted portfolios | Strong gains in the most volatile deciles | RATIO | Han, Yang & Zhou (2013) |
| Technical indicators for the market premium | MA, momentum and OBV-based volume rules | Predict the equity premium as well as macro variables | RATIO | Neely, Rapach, Tu & Zhou (2014) |
| Theory of MA rules | Investor learning with uncertain drift | MA rules add value when the drift is uncertain | LOG | Zhu & Zhou (2009) |
| Weinstein stages | 30-week MA slope and price vs MA | Practitioner; no formal test found | RATIO | Weinstein (1988) |
| Cup with handle, flat base, VCP | Base geometry in % depth and length | Practitioner statistics only | RATIO | O'Neil; Minervini; Bulkowski |

### Lead/lag windows: technical rules and patterns

Technical rules carry two clocks at once: the lag built into their smoothing and the lead the research found after the signal fires. A rule only adds value when its lead outlasts its lag.

| Rule or pattern | Lags price by | Leads returns | Evidence |
| --- | --- | --- | --- |
| Fixed-length MA crossover (1/50, 1/150, 1/200) | 24.5 to 99.5 days of MA lag | 10 days after the signal in the test design | Brock, Lakonishok & LeBaron (1992); gone out of sample after 1986 |
| Trading-range breakout | None (uses the extreme) | 10 days after the signal | Same paper |
| 10-day MA timing on volatile portfolios | 4.5 days | Until the next crossover, typically weeks | Han, Yang & Zhou (2013) |
| MA and OBV rules for the market premium | Months | 1 month ahead | Neely, Rapach, Tu & Zhou (2014) |
| Head-and-shoulders and other kernel-detected patterns | Pattern length; kernel smoothing is two-sided | The next day's return distribution | Lo, Mamaysky & Wang (2000) |
| Support and resistance at published levels | None | Hours (intraday FX) | Osler (2000) |
| Weinstein Stage 2 (30-week MA) | 14.5 weeks | Months (practitioner) | Untested |
| Base breakouts (cup, flat base, VCP) | None for the breakout level; the base itself takes weeks to form | Weeks to months (practitioner) | Untested academically; measure in the Setup ledger |

Algo use: rules that trigger off extremes (range breakouts, new highs, pivots) have no smoothing lag, which is why breakout systems react faster than MA systems at the cost of more false signals. MA-based rules work as regime filters whose slowness is a feature; using them as triggers hands the first part of every move to faster participants.

### Patterns should be measured in percent, not dollars

A base's depth, a handle's pullback and a VCP's successive contractions are all percentages, which means they are differences of log prices. Detecting them on log prices makes one rule work across a $12 stock and a $900 stock and keeps a 30% base 30% whether it is drawn on a log or linear chart. Lo, Mamaysky and Wang smooth prices with a kernel regression before matching shapes; doing the smoothing on ln P is the natural extension for long bases.

### Why breakouts from bases might work

- Anchoring near highs (George & Hwang, 2004) slows the response to good news until resistance breaks.
- Volatility contraction (Category D) means a move is due; the breakout direction comes from RS and volume.
- High volume on the breakout day carries the visibility premium (Gervais, Kaniel & Mingelgrin, 2001).
- MA-based timing pays most in volatile, hard-to-value stocks (Han, Yang & Zhou, 2013), which is exactly the War Room universe.

### The multiple-testing problem

The single biggest lesson from this literature is that testing many rules and keeping the best one finds edges that are not there. Sullivan, Timmermann and White's correction erased the best DJIA rule's significance after 1986, and Harvey, Liu and Zhu (2016) argue a new factor needs a t-statistic above 3. Your Alpha Map and breakout model already use Benjamini-Hochberg q-values, split-half checks and clustered errors, which is the right standard; any new pattern scanner should go through the same ledger before it reaches the conviction score.

## Category X · Cross-asset lead-lag (minutes to 2 months)

News reaches some prices before others. Large, liquid, heavily followed assets absorb it first; smaller, linked or less-watched assets catch up with a delay. Every relationship below uses only the price or volume of one asset to forecast another, which makes it a natural fit for the War Room's leadership pairs.

| Leader | Follower | Lead | Tags | Paper |
| --- | --- | --- | --- | --- |
| Index futures | Cash index and ETF | Minutes (about 20 to 45 minutes in early studies; seconds today) | LOG | Kawaller, Koch & Koch (1987) |
| Options order flow, put-call volume, parity deviations | The underlying stock | Next day to next week | RATIO | Pan & Poteshman (2006); Cremers & Weinbaum (2010) |
| Large-cap stocks | Small-cap stocks | Days to a week | LOG | Lo & MacKinlay (1990) |
| High-volume stocks | Low-volume stocks | Next day and next week | LOG | Chordia & Swaminathan (2000) |
| Big firms within an industry | Small firms in the same industry | About a week | LOG | Hou (2007) |
| Customers | Their suppliers | About a month | LOG | Cohen & Frazzini (2008) |
| Technologically linked firms | Each other | About a month | LOG | Lee, Sun, Wang & Zhang (2019) |
| Upstream and downstream industries | Linked industries | About a month | LOG | Menzly & Ozbas (2010) |
| Some industries (retail, services, commercial real estate, metals, petroleum) | The whole market | Up to 2 months | LOG | Hong, Torous & Valkanov (2007); weaker after data revisions (Tse, 2015) |
| US market | Other national markets | About a month | LOG | Rapach, Strauss & Zhou (2013) |

### Why lead-lag exists, and why it shrinks

The common explanation is limited attention and gradual information diffusion: investors in the follower are not watching the leader closely. Chordia and Swaminathan attribute their effect to low-volume stocks adjusting more slowly to market-wide news, not to stale prices from thin trading. These effects shrink as more traders arbitrage them, which is why the fastest ones (futures to cash) are now measured in seconds while the slow, attention-based ones (customer to supplier, industry to market) survive at monthly horizons.

### Measuring a lead-lag pair

```latex
\rho_{XY}(k) = \operatorname{corr}\big(r^{X}_{t},\; r^{Y}_{t+k}\big), \quad k = -20,\dots,20
```

A peak at k > 0 means X leads Y by k bars. Check that ρ(k) at k > 0 exceeds ρ(−k) (the reverse direction) and that it survives Y's own autocorrelation, ideally with a Granger test. For intraday pairs that trade at different moments, use the Hayashi-Yoshida estimator to avoid fake lags from asynchronous prints.

### War Room uses

- The 11 leadership pairs (SOXX/SPY, IGV/SPY, KRE/XLF and the rest) are relative-strength ratios; adding the cross-correlation at k = 1 to 10 days would show whether each ratio leads its sector's constituents or merely describes them.
- An industry lead feature: last week's return of the industry's largest, most liquid names as an input for its smaller names (Hou; Chordia & Swaminathan).
- For the options desk, unusual put-call volume and put-call parity deviations on a name lead its stock price by days, which links the Moontower read to the stock alphas.

# Part III · Regime playbook

## Regime map

The regime decides which trade types are allowed and how much risk each gets; the setup then decides the entry. Six regimes cover the cycle, placed here by market trend and volatility.

> Diagram: regime map. Live version on the Regimes page (`pages/1_Regimes.py`).

The usual path runs clockwise: Goldilocks stalls into chop, breaks into a correction, can panic into a crisis, flushes into a rebound and returns to Goldilocks once breadth confirms. Melt-ups branch off Goldilocks and usually end in a correction or a crash, so their spec is built around exiting early. The sections below give each regime's detection rules, evidence and full trade spec.

## Measuring the regime from price and volume

Six regimes can be told apart with five price-and-volume measures on the index and your universe: trend, volatility level, volatility term structure, breadth and drawdown. The thresholds below are starting points written for this guide, not published rules; calibrate them on your own history so that each regime holds for weeks, not days.

### The detectors

| Detector | Formula | Reads | Category |
| --- | --- | --- | --- |
| Trend | SPY vs its 200-day SMA, and the 50-day SMA's 20-day log slope | Up, flat, down | A |
| Acceleration | Log curvature c of SPY over 63 days (Part I scaling section) | Speeding up or slowing | Scaling |
| Volatility level | 20-day Yang-Zhang volatility, percentile of its own last year | Calm or stressed | D |
| Volatility term structure | VIX / VIX3M | Above 1 = backwardation = acute stress | D, X |
| Breadth | Share of your universe above its 50-day SMA | Participation | C |
| Drawdown | SPY's distance below its 252-day high | Damage so far | A |
| Correlation | Average pairwise 20-day correlation of the 11 sector ETFs | Everything moving together = stress | X |
| Persistence | Variance ratio VR(5) and DFA Hurst of SPY over 126 days | Trending or reverting | Scaling |

### Regime rules (starting thresholds)

| Regime | Trend | Volatility | Term structure | Breadth | Drawdown | Other |
| --- | --- | --- | --- | --- | --- | --- |
| Goldilocks | Above a rising 200-day | Below the 50th percentile | Contango | Above 60% | Under 5% | VR(5) ≥ 1 |
| Melt-up | Above the 200-day by an unusually wide margin | Rising while price rises | Contango | Very high or narrowing | About 0% | Log curvature c > 0; leaders up 100%+ in two years |
| Chop | 50-day flat (slope near 0) | 30th to 70th percentile | Contango | 40% to 60% | 3% to 10% | VR(5) < 1, efficiency ratio low |
| Correction / bear trend | Below a falling 50-day, often below the 200-day | 50th to 85th percentile | Flat | Below 40% | 8% to 20% |  |
| Crisis | Far below the 200-day | Above the 90th percentile | Backwardation (VIX/VIX3M > 1) | Below 15% | Over 15%, or over 10% in 10 days | Sector correlation spike |
| Rebound | Still below the 200-day, 10-day return sharply positive | High but falling | Back to contango | Thrust from under 20% to over 50% within about 10 days | Recovering from a crisis low | Losers lead winners |

### What each regime allows

| Regime | Risk per trade vs normal | Direction | Main trade types | Largest grade allowed | Typical hold |
| --- | --- | --- | --- | --- | --- |
| Goldilocks | 1.0x | Long | Breakouts, episodic pivots, RS continuation | Home run | Burst 2 to 5 days; runners 20 to 60 days |
| Melt-up | 1.0x, falling as curvature rises | Long | First pullbacks in leaders, EPs, late breakouts | Triple, home runs only for early-entry leaders | Shorter: trail tighter |
| Chop | 0.5x to 0.75x | Both | Mean reversion, range edges, credit spreads | Single | 2 to 5 days |
| Correction / bear trend | 0.5x | Short-leaning | Failed-bounce shorts, breakdowns, RS holdouts on watch | Double | Shorts 3 to 10 days |
| Crisis | 0.25x or cash | Mostly flat | Index-level oversold bounces, existing trend shorts | Single | 1 to 3 days |
| Rebound | 0.5x rising to 1.0x | Long | New leaders reclaiming the 50-day, first EPs of the new cycle | Double, then upgrade | 5 to 20 days |

"Grade" uses your single / double / triple / home-run scheme: the regime caps how much room a trade gets, and the setup decides where within that cap it lands.

## The evidence: AQR and the academic record on regimes

The research supports three regime rules strongly: momentum and breakouts pay after up markets and fail in panic rebounds; trend following and short-term reversal both earn their keep in stress; and cutting risk when volatility is high improves almost every strategy. AQR's own century-long work adds a warning: switching strategies on regime calls is much harder than it looks, so the playbook tilts size and trade mix rather than flipping wholesale.

### What works where

| Strategy | Goldilocks | Melt-up | Chop | Correction | Crisis | Rebound | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cross-sectional momentum, RS leaders | Strong | Strong, crash-prone at the end | Weak | Weak | Negative | Crashes | Cooper, Gutierrez & Hameed (2004); Daniel & Moskowitz (2016) |
| Time-series trend (long and short) | Long side pays | Long side pays | Whipsaws | Short side pays | Short side pays | Whipsaws at the turn | Moskowitz, Ooi & Pedersen (2012); Hurst, Ooi & Pedersen (2017), AQR |
| Breakouts from bases | Strong | Strong | Many fail | Fail | Fail | Early ones work | Practitioner; momentum-state evidence |
| Short-term reversal, liquidity provision | Weak | Weak | Strong | Medium | Strongest, but violent | Strong | Nagel (2012) |
| Quality and low beta (defensive) | Lags | Lags badly | Neutral | Holds up | Holds up; quality gets expensive | Lags | Asness, Frazzini & Pedersen (2019), AQR; Frazzini & Pedersen (2014), AQR |
| Volatility scaling of any strategy | More risk | More risk until volatility rises | Neutral | Less risk | Much less risk | Add back gradually | Moreira & Muir (2017); Barroso & Santa-Clara (2015) |

### AQR's research, in four findings

**Trend following earns its money in crises.** Hurst, Ooi and Pedersen (2017) rebuilt a time-series momentum strategy across stocks, bonds, currencies and commodities back to 1880 and found it profitable decade after decade, with good returns in most of the worst stock-market drawdowns of the century. The single-stock version of that lesson: in corrections and crises the trend says short, and following it beats trying to catch the bottom.

**Momentum depends on the market's state, and crashes in rebounds.** Tobias Moskowitz, an AQR principal, with Kent Daniel, showed momentum crashes cluster in panic states: after market declines, when volatility is high, and at the moment the market rebounds. Past losers then behave like high-beta call options. Cooper, Gutierrez and Hameed (2004) found US momentum profits follow up markets almost exclusively. This is the research behind "aggressive breakouts in Goldilocks, not in a crash rebound."

**Quality is a crisis refuge.** In Asness, Frazzini and Pedersen's quality-minus-junk work, the premium investors pay for quality rises during crises and was lowest near the top of the dot-com bubble. In stress, longs should tilt to profitable, liquid, low-beta names and shorts should target junk.

**Timing factors is hard; tilting is safer.** Ilmanen, Israel, Lee, Moskowitz and Thapar (2021) studied value, momentum, carry and defensive premia across six asset classes over a century. Premia varied a lot over time, but the variation was not explained by macro conditions, and timing rules showed only modest predictability that implementation costs would likely erase. Asness, Chandra, Ilmanen and Israel (2017) reached a similar verdict for valuation-based timing. The practical takeaway for this playbook:

1. Use regime to scale risk and to choose which setups are allowed, not to flip the whole book long or short on one signal.
2. Prefer regime inputs that are fast and mechanical (realized volatility, drawdown, breadth) over slow macro stories.
3. Require a regime to persist before acting (see Transitions), because a regime model that flips often pays transaction costs on every flip.

### Bubbles and melt-ups

Greenwood, Shleifer and You (2019) studied industries that rose 100% or more in two years. On average such run-ups did not predict low future returns, so shorting them early is a losing bet. But they did raise the chance of a 40% crash, and features of the run-up (volatility, turnover, share issuance and the shape of the price path) helped forecast which ones would crash. That is the research basis for the melt-up spec: stay long, but tighten exits as acceleration and volatility rise.

## Regime 1 · Goldilocks: aggressive longs and breakouts

This is the regime the War Room's breakout and episodic-pivot process was built for: rising trend, calm volatility, broad participation. Momentum pays most after up markets that stay up, so risk is at full size and the best setups get home-run room.

| Field | Spec |
| --- | --- |
| Detect | SPY above a rising 200-day; 20-day volatility below its 50th percentile; VIX/VIX3M below 1; over 60% of the universe above the 50-day |
| Universe | Top decile of log IBD RS; 52-week-high nearness above 0.85; low frog-in-the-pan ID (smooth path); exponential-regression R² above 0.8 |
| Trade types | 1. Base breakouts. 2. Episodic pivots. 3. First pullback to the 10 or 21 EMA in an RS leader. |
| Entry trigger | Pivot break on relative volume of at least 1.5x; close in the top 30% of the bar (#101 above 0.4); intraday, a 30-minute pivot or opening-range break above the prior day's high |
| Initial stop | Low of the pivot or breakout day, or 1x Yang-Zhang daily range below entry, whichever is tighter; never more than 7% to 8% |
| Exits and trims | Trim a third at the grade's target (singles about +2R, doubles about +3R); raise the stop to breakeven; trail the rest on the 10 EMA, then the 21 EMA once the move is 4 weeks old |
| Time stop | Burst entries: no follow-through in 3 to 5 sessions = exit. Runners: hold while above the 21 EMA, typically 20 to 60 sessions |
| Size | 1.0x normal risk per trade; volatility targeting allows slightly more because volatility is low |
| Grade cap | Home run allowed for A-grade setups |
| Options | Call debit spreads 30 to 60 days out; implied volatility is usually cheap here, so buying premium costs least |
| Avoid | Shorting strength; fading leaders on reversal signals; mean-reversion longs in laggards |
| Signals used | A (RS, 52-week high, frog-in-the-pan), C (abnormal volume), D (compression before the break), G (gap hold, close location), H (breakouts) |
| War Room posture | BUY\_RIP, entry mode CONTINUATION |

Why it works: Cooper, Gutierrez and Hameed found momentum profits follow up markets, and Asem and Tian (2010) found they are larger when the market stays in the same state. Low volatility also means a breakout's expected move is large relative to its noise, which is the Moreira-Muir logic applied to a single trade.

## Regime 2 · Melt-up: stay aggressive, exit faster

A melt-up is Goldilocks with acceleration: prices grow faster than exponentially and volatility starts rising with price instead of against it. The edge is still long, because big run-ups do not predict low average returns, but crash odds rise, so entries stay aggressive while exits get much tighter.

| Field | Spec |
| --- | --- |
| Detect | Goldilocks trend plus log curvature c > 0 on SPY or the leading theme; volatility rising while price rises (VIX up on up days); leaders up 100% or more in two years; LPPLS confidence rising on leaders |
| Universe | The original leaders and the themes with the highest curvature; skip laggards trying to catch up late |
| Trade types | 1. First 1-to-3-day pullback to the 10 EMA in a leader. 2. Episodic pivots on news. 3. Breakouts in second-wave names, smaller size. |
| Entry trigger | Reversal bar off the 10 EMA (close in the top third, #101 above 0.3) on lighter pullback volume; no entries more than about 3x the daily range above the 21 EMA |
| Initial stop | Pullback low; tight, because a failed pullback in a melt-up often starts the reversal |
| Exits and trims | Sell into strength: trim half at +2R to +3R or on a climax signal (largest up day of the move, widest bar, exhaustion gap, record volume); trail the rest on the 5 or 10 EMA; exit on a close below the 10 EMA on rising volume |
| Time stop | 3 sessions without a new high on a pullback entry |
| Size | 1.0x at first; cut new-trade risk to 0.75x then 0.5x as curvature and volatility keep rising |
| Grade cap | Triple; home runs only for positions entered before the acceleration began |
| Options | Calls gain from spot-up, volatility-up behavior, but implied volatility gets rich: switch from long calls to call spreads, and take profits in options faster than in shares |
| Avoid | Shorting the leaders early; adding on climax days; widening stops to stay in |
| Signals used | Scaling (log curvature, LPPLS), D (volatility rising with price), C (volume climax), G (exhaustion gaps), A (RS) |
| War Room posture | BUY\_RIP, ACCELERATING; consider a TIGHT\_MA override once curvature is extreme |

Why: Greenwood, Shleifer and You found average returns after big run-ups are normal, but crash risk is elevated and run-up features (rising volatility, turnover, issuance, an accelerating price path) flag the ones that break. Your exit preference of trimming at targets and raising stops instead of selling everything is exactly the right shape here, run on a faster clock.

## Regime 3 · Chop: mean reversion and singles

In a range-bound market most breakouts fail and prices revert to the middle of the range within days. The book shrinks, trades flip to mean reversion on both sides, and every trade is a single.

| Field | Spec |
| --- | --- |
| Detect | SPY's 50-day slope near zero; VR(5) below 1 and Hurst below 0.5 over 126 days; breadth oscillating between 40% and 60%; volatility in its middle range |
| Universe | Liquid names above a flat or rising 200-day with a measurable range (at least 20 sessions between clear support and resistance) |
| Trade types | 1. Oversold longs at range support. 2. Overbought fades at range resistance. 3. Pullbacks against the sector ETF (OU s-score). 4. Defined-risk option premium sales when implied volatility is rich. |
| Entry trigger | Long: IBS below 0.2 or RSI(2) below 10 at support, or s-score below −1.25. Short: IBS above 0.8 or RSI(2) above 90 at resistance, or s-score above +1.25 |
| Initial stop | Just beyond the range edge, or 1.5x the Yang-Zhang daily range |
| Exits and trims | Exit at the range midpoint or 20-day mean (s-score back to −0.5 or +0.75); no trailing for more |
| Time stop | Two half-lives of the spread, about 3 to 5 sessions for most names |
| Size | 0.5x to 0.75x normal risk |
| Grade cap | Single |
| Options | Credit spreads or iron condors outside the range when implied exceeds realized volatility; this is where volatility trading fits best |
| Breakouts | Only with extra proof: a close outside the range on relative volume of at least 2x, then a successful retest |
| Avoid | Buying first-day breakouts; holding trades past the time stop hoping for trend |
| Signals used | B (reversal, s-score, RSI(2), IBS), E (short-horizon 101 Alphas), D (implied vs realized volatility), scaling (VR, Hurst) |
| War Room posture | NEUTRAL; entry mode TIGHT\_MA or ANTICIPATION\_ONLY |

Why: with H below 0.5 and VR below 1, moves tend to retrace, which is the condition under which the short-term reversal family in Category B earns its returns. The 101 Alphas' 1-to-6-day holding periods also match the length of swings inside a range.

## Regime 4 · Correction and bear trend: short failed bounces, watch for new leaders

In an orderly decline the trend is the trade: time-series momentum says short, and rallies into falling moving averages are selling opportunities. The long book shrinks to the few names holding relative strength, which are often the next cycle's leaders.

| Field | Spec |
| --- | --- |
| Detect | SPY below a falling 50-day, often below the 200-day; drawdown 8% to 20%; breadth below 40%; volatility between its 50th and 85th percentile; VIX/VIX3M near 1 |
| Universe | Shorts: weakest RS decile, names below a falling 50-day, prior leaders that broke their 50-day on volume, low-quality names. Longs: RS line at new highs while the index falls |
| Trade types | 1. Short failed bounces. 2. Short breakdowns from tops or bear flags. 3. Small long pilots in RS holdouts. |
| Entry trigger | Failed bounce: rally into the declining 21 or 50 EMA on falling volume, then a reversal bar (close in the bottom third, #101 below −0.4) or a close below the prior day's low. Breakdown: close below support on relative volume of at least 1.5x |
| Initial stop | Above the bounce high; shorts get smaller size rather than wider stops, because squeezes are fast |
| Exits and trims | Cover a third to a half into flushes (RSI(2) below 5, a wide-range down day closing near the low on capitulation volume); trail the rest on the 10 EMA |
| Time stop | Shorts: 3 to 10 sessions; declines are faster than advances |
| Size | 0.5x normal risk; shorts at 0.5x of that until you have a measured short-side edge |
| Grade cap | Double |
| Options | Bear put debit spreads; bear call credit spreads as implied volatility rises |
| Avoid | Buying breakouts; averaging down in former leaders; shorting into a capitulation flush |
| Signals used | A (time-series trend, weak RS), G (gap-downs, close location), C (volume on breakdowns), D (rising volatility), X (quality tilt) |
| War Room posture | NEUTRAL or AVOID; entry mode TIGHT\_MA for longs, CASH when AVOID |

Why: AQR's trend research shows the short side of time-series momentum earns most of trend following's crisis and bear-market returns. Quality-minus-junk points shorts at junk and the few longs at quality. Stocks setting RS highs during the decline are the same names the 52-week-high and momentum literature favors once the market turns up.

## Regime 5 · Crisis: mostly cash, short-term mean reversion, existing shorts

In a crisis volatility explodes, correlations go to one and both breakouts and momentum fail. Two edges survive: the trend short you already hold, and very short-horizon mean reversion, because supplying liquidity pays most when everyone wants out. Everything is small and short-dated.

| Field | Spec |
| --- | --- |
| Detect | 20-day volatility above its 90th percentile; VIX/VIX3M above 1 (backwardation); breadth below 15%; drawdown over 15%, or over 10% in 10 sessions; sector correlations spiking; War Room carry unwind (USDJPY down 1.5% or more) |
| Universe | Index and sector ETFs and the most liquid mega-caps only; no small caps (spreads and gaps widen most) |
| Trade types | 1. Hold and trail existing trend shorts. 2. Index-level oversold bounces held 1 to 3 days. 3. Hedges. |
| Entry trigger | Oversold bounce: SPY or QQQ more than 3x its daily range below the 10 EMA, RSI(2) below 5, a capitulation day (volume above 2x average, close off the low), and VIX/VIX3M rolling over from its peak. Enter near the close or on the next open |
| Initial stop | Below the capitulation low; small size makes the wide stop affordable |
| Exits and trims | Exit at the 5 or 10 EMA, or on the first strong up day; no runners |
| Time stop | 1 to 3 sessions |
| Size | 0.25x normal risk, or cash; volatility targeting cuts size automatically |
| Grade cap | Single |
| Options | Implied volatility is extreme: avoid buying outright premium; use spreads so you are not paying for the volatility spike. Defined-risk premium selling only after volatility starts falling |
| Avoid | New momentum longs; breakouts; shorting after a capitulation day (the rebound is where momentum crashes happen); averaging down |
| Signals used | D (volatility level and term structure), B (short-term reversal, RSI(2)), C (capitulation volume), X (correlation, carry) |
| War Room posture | AVOID, entry mode CASH; carry unwind is already a hard stop |

Why: Nagel (2012) found reversal returns spike when the VIX spikes, because liquidity providers are scarce. Moreira and Muir showed that cutting exposure when volatility is high raises risk-adjusted returns across factors. Daniel and Moskowitz found momentum's worst losses come in these panic states as the market rebounds, so the crisis rule is no new momentum longs and no new shorts at the lows.

## Regime 6 · Rebound: rebuild exposure with new leaders

The turn from crisis to recovery is the most dangerous moment for momentum and the most rewarding for early longs. Last cycle's winners lag, beaten-down high-beta names rip, and the new leaders reveal themselves by reclaiming their 50-day first. Size starts at half and grows only as breadth confirms.

| Field | Spec |
| --- | --- |
| Detect | Coming out of a crisis: SPY up sharply off its low (10-session return in roughly its top 5%); breadth thrust from under 20% to over 50% within about 10 sessions; VIX down 30% or more from its peak and back in contango; SPY still below its 200-day |
| Universe | Names that held up best in the decline and reclaim the 50-day first; short-lookback RS (1 to 3 months) instead of 12-1 momentum, which is still loaded with last cycle's defensive winners |
| Trade types | 1. First reclaim of the 50-day on volume in RS holdouts. 2. First episodic pivots of the new cycle (earnings gaps). 3. Early bases forming above the 50-day. |
| Entry trigger | Close above the 50-day on relative volume of at least 1.5x, after the market posts a confirmed up day; pocket-pivot volume pattern is a plus |
| Initial stop | Below the reclaim day's low; retests are common, so keep risk per trade small rather than stops wide |
| Exits and trims | Trim a third at +2R; trail on the 21 EMA so a retest does not shake you out of the position that becomes a leader |
| Time stop | 10 sessions without progress |
| Size | 0.5x, rising to 1.0x as breadth stays above 50% and SPY reclaims its 200-day |
| Grade cap | Double, upgraded to the Goldilocks cap once the regime flips |
| Options | Implied volatility is falling from a high level: call spreads; selling put spreads under support is attractive as volatility normalizes |
| Avoid | Shorting past losers (they carry betas that can exceed 3 in rebounds); using 12-1 momentum ranks; full size before confirmation |
| Signals used | A (short-lookback RS, 52-week-high nearness as it recovers), C (breadth thrust, abnormal volume), G (new-cycle EPs), D (falling volatility) |
| War Room posture | BUY\_DIP, entry mode ANTICIPATION\_ONLY moving to CONTINUATION |

Why: Daniel and Moskowitz traced momentum crashes to exactly this transition, when past losers' market betas jump and the market rallies. Asem and Tian found momentum profits are lowest when the market changes state. A breakout trader's edge here comes from the new leaders, not from last cycle's momentum ranks.

## Transitions: what to do when the regime changes

Most regime-trading losses happen at the turns, not inside a regime. The rule that handles them is asymmetric: cut risk fast on fast signals, add risk slowly on slow ones.

| Transition | Early warning (fast signals) | Action | Confirmation before the full switch |
| --- | --- | --- | --- |
| Goldilocks → Melt-up | Log curvature turns positive; volatility rises on up days | Tighten trails to the 5 or 10 EMA; no adds extended from the 21 EMA | Curvature positive for 10 sessions |
| Goldilocks or Melt-up → Correction | SPY closes below the 50-day on volume; breadth falls under 50%; volatility percentile jumps 30 points | Stop new breakouts the same day; trim runners to core; size to 0.5x | 3 sessions below the 50-day, breadth under 40% |
| Correction → Crisis | VIX/VIX3M above 1; volatility above its 90th percentile; carry unwind | Go to 0.25x or cash the same day; keep trailing existing shorts | None; de-risk immediately |
| Crisis → Rebound | Breadth thrust; VIX back in contango and down 30% from peak | Cover most shorts (momentum-crash risk); open 0.5x pilots in RS holdouts | A confirmed up day plus breadth holding above 50% |
| Rebound → Goldilocks | SPY reclaims the 200-day; volatility back below its 50th percentile | Step size up to 1.0x; restore home-run grade caps | Breadth above 60% for 10 sessions |
| Any → Chop | VR(5) falls below 1; efficiency ratio low; repeated failed breakouts | Shift to mean-reversion specs; singles only | 10 sessions of range behavior |

### Rules that keep regime calls from overtrading

1. **Asymmetry.** De-risk on the first day of evidence; re-risk only after confirmation. The cost of being late to add is a smaller gain; the cost of being late to cut can be a large loss.
2. **Hysteresis.** Enter a regime at one threshold and leave it at a looser one (for example, enter Crisis above the 90th volatility percentile, leave below the 75th), so the label does not flip on noise.
3. **Minimum dwell.** Hold a regime label for at least 5 sessions unless a hard stop (backwardation, carry unwind) fires.
4. **Blend by probability.** When a model gives regime probabilities (an HMM or your narrative transition matrix), set size as the probability-weighted average of each regime's size multiplier instead of jumping between them.
5. **Fast inputs for defense, slow for offense.** The 200-day moving average lags price by about 100 sessions (Part I, Indicator lag), so it is a poor de-risking trigger. Volatility, term structure and breadth react within days and should drive the cuts; the 200-day can confirm the re-risk.
6. **Change-point detection.** Bayesian online change-point detection (BOCPD, backlog item 13) on index volatility gives a probability that a new regime has started, which is a principled replacement for fixed thresholds.

## Wiring the playbook to the War Room regime model

The War Room's regime model is a macro narrative model: eight cross-asset states from SPX, DXY, rates, real rates and carry, turned into a posture and an entry mode. The playbook adds a second axis built only from price and volume (volatility, term structure, breadth, drawdown). Together they say both what kind of market it is and how stressed it is.

| Narrative state (War Room) | Usual price/volume regime | Playbook spec | Adjustment |
| --- | --- | --- | --- |
| Goldilocks, Soft Landing | Goldilocks | Regime 1 | Melt-up spec if curvature turns positive |
| Broad Risk-On, US Exceptionalism | Goldilocks or Melt-up | Regime 1 or 2 | Watch for narrow breadth with rising index |
| Hawkish Squeeze | Correction or Chop | Regime 3 or 4 | Bear steepener or restrictive real rate already forces TIGHT\_MA; favor names that hold above the 50-day |
| Supply Shock | Correction | Regime 4 | Commodity and energy leaders can still trend; apply Regime 1 to them only |
| Growth Scare | Correction, can become Crisis | Regime 4 or 5 | Quality tilt on longs; junk on the short side |
| Flight to Safety | Crisis if volatility confirms, else Correction | Regime 5 or 4 | Carry unwind is a hard CASH stop |
| Any risk-off state with posture BUY\_DIP | Rebound | Regime 6 | ANTICIPATION\_ONLY until breadth confirms |

### Proposed fields

| Field | Values | Feeds |
| --- | --- | --- |
| pv\_regime | GOLDILOCKS, MELT\_UP, CHOP, CORRECTION, CRISIS, REBOUND | Dashboard banner beside entry mode |
| regime\_size\_mult | 0.25 to 1.0, probability-weighted | Position sizing |
| allowed\_setups | Setup families permitted by the regime's spec | Setup ledger, Top scans filter |
| grade\_cap | SINGLE, DOUBLE, TRIPLE, HOME\_RUN | Setup grading module exits |
| regime\_days | Sessions in the current regime | Minimum dwell, state duration (backlog item 5) |

### Validate before trusting it

Run the Setup ledger and the Alpha Map split by pv\_regime, with the same BH q-value and split-half rules. The playbook predicts specific results: breakout and EP expectancy highest in Goldilocks and lowest in Crisis and Rebound; MRV-category alphas mattering most in Chop and Crisis; failed-bounce shorts paying only in Correction and Crisis. Crises are rare, so pool the whole market on Massive to get enough trades, and treat any regime with fewer than about 100 trades as untested.

# Part IV · Pricing models

## Option & derivative pricing models

Every option model is a claim about how log price moves: as a random walk (Black-Scholes, binomial trees), with jumps (Merton, Kou), with random volatility (Heston, SABR), or with volatility that depends on the price level (CEV, local vol). The growth-type and scaling questions from the signal sections reappear here as model assumptions, and the gap between your realized price/volume estimates and the option market's assumptions is where options edge lives.

### Model map

| Model | Price process | Log price? | Expected growth | Volatility | Typical use | Paper |
| --- | --- | --- | --- | --- | --- | --- |
| Bachelier | dS = μ dt + σ dW | No (ARITH) | Linear | Constant in dollars | Spreads, rates, negative prices | Bachelier (1900) |
| Black-Scholes-Merton | GBM | Yes | Exponential | Constant | European equity options | Black & Scholes (1973); Merton (1973) |
| Black-76 | GBM on the futures price | Yes | Exponential (zero drift on F) | Constant | Futures options, caps | Black (1976) |
| Garman-Kohlhagen | GBM with foreign rate as yield | Yes | Exponential | Constant | FX options | Garman & Kohlhagen (1983) |
| Displaced diffusion | ln(S + a) is GBM | Shifted log | Between linear and exponential | Constant | Bridging normal and lognormal | Rubinstein (1983) |
| Binomial CRR | Recombining ±σ√Δt steps in ln S | Yes | Exponential | Constant | American options, dividends | Cox, Ross & Rubinstein (1979) |
| Rendleman-Bartter | Binomial with drift in the steps | Yes | Exponential | Constant | Early binomial | Rendleman & Bartter (1979) |
| Jarrow-Rudd | Equal-probability binomial | Yes | Exponential | Constant | Alternative tree | Jarrow & Rudd (1983) |
| Tian | Moment-matched binomial | Yes | Exponential | Constant | Smoother convergence | Tian (1993) |
| Leisen-Reimer | Binomial via Peizer-Pratt inversion | Yes | Exponential | Constant | Fast convergence | Leisen & Reimer (1996) |
| Trinomial | Up, flat, down steps in ln S | Yes | Exponential | Constant or local | Barriers, exotics | Boyle (1986); Kamrad & Ritchken (1991) |
| Implied trees | Tree fitted to the smile | Yes | Exponential | Local, from prices | Smile-consistent American pricing | Rubinstein (1994); Derman & Kani (1994) |
| Finite differences | PDE in x = ln S | Yes | Any | Any | American, barriers | Brennan & Schwartz (1978) |
| Monte Carlo / Longstaff-Schwartz | Simulated paths, regression for exercise | Usually | Any | Any | Path-dependent and American | Boyle (1977); Longstaff & Schwartz (2001) |
| Barone-Adesi-Whaley | Quadratic approximation to the American premium | Yes | Exponential | Constant | Fast American | Barone-Adesi & Whaley (1987) |
| Bjerksund-Stensland | Flat exercise boundary approximation | Yes | Exponential | Constant | Fast American | Bjerksund & Stensland (1993, 2002) |
| CEV | dS = μS dt + σS^β dW | Not for β ≠ 1 | Depends on β | σ\_local ∝ S^(β−1) | Leverage-effect skew | Cox (1975) |
| Local volatility | dS/S = μ dt + σ(S, t) dW | Yes | Exponential | Function of price and time | Fit today's smile exactly | Dupire (1994); Derman & Kani (1994) |
| Merton jump-diffusion | GBM plus lognormal jumps | Yes | Exponential with jumps | Constant plus jumps | Short-dated skew, earnings | Merton (1976) |
| Kou | GBM plus double-exponential jumps | Yes | Exponential with jumps | Constant plus jumps | Asymmetric jumps, closed forms | Kou (2002) |
| Variance Gamma, NIG, CGMY | Pure-jump Lévy processes in ln S | Yes | Exponential | Random business time | Fat tails, skew | Madan, Carr & Chang (1998); Barndorff-Nielsen (1997); Carr, Geman, Madan & Yor (2002) |
| Heston | Variance follows a square-root mean-reverting process | Yes | Exponential | Stochastic, mean-reverting | Smile and term structure | Heston (1993) |
| Bates | Heston plus Merton jumps | Yes | Exponential with jumps | Stochastic plus jumps | Index skew | Bates (1996) |
| SABR | dF = σF^β dW, dσ = νσ dZ | β = 1 lognormal, β = 0 normal | Set by β | Stochastic | Rates, smile interpolation | Hagan et al. (2002) |
| GARCH option pricing | Log returns follow GARCH under the pricing measure | Yes | Exponential | Volatility clustering | Linking realized dynamics to prices | Duan (1995); Heston & Nandi (2000) |
| Rough volatility | Log variance driven by fractional noise with H ≈ 0.1 | Yes | Exponential | Rough, long memory | Short-dated skew, VIX | Gatheral, Jaisson & Rosenbaum (2018); Bayer, Friz & Gatheral (2016); El Euch & Rosenbaum (2019) |
| Variance swaps and the log contract | Payoff ln(S\_T / S\_0) replicated with a strip of options | Yes | Model-free | Realized variance | Pricing variance, VIX | Neuberger (1994); Demeterfi, Derman, Kamal & Zou (1999) |
| Risk-neutral density | Second strike-derivative of call prices | — | Model-free | Implied distribution | Reading market-implied odds | Breeden & Litzenberger (1978) |

### The binomial model, step by step

Cox, Ross and Rubinstein build a tree in which log price moves up or down by σ√Δt each step. That is a discrete random walk in ln S, which is why the tree converges to Black-Scholes.

```latex
u = e^{\sigma\sqrt{\Delta t}},\quad d = \frac1u,\quad p = \frac{e^{r\Delta t} - d}{u - d},\quad V_{i,j} = e^{-r\Delta t}\big[p\,V_{i+1,j+1} + (1-p)\,V_{i+1,j}\big]
```

1. Split time to expiry into N steps of Δt = T/N.
2. Price at node (i, j) is S·u^j·d^(i−j); because u·d = 1 the tree recombines, so there are only i + 1 nodes at step i.
3. Set option values at expiry to the payoff.
4. Roll back with the risk-neutral probability p, discounting each step.
5. For an American option, at every node take the larger of the rolled-back value and immediate exercise. That check is the whole reason to use a tree instead of Black-Scholes.
6. Delta and gamma come from the first two steps of the tree.

Worked example: S = K = 100, σ = 30%, r = 4%, T = 0.5 years, no dividends. Black-Scholes gives a call of 9.3904 and a European put of 7.4103.

| Tree | Steps | Call | American put |
| --- | --- | --- | --- |
| CRR | 2 | 8.4348 | 6.9512 |
| CRR | 25 | 9.4727 | 7.6688 |
| CRR | 100 | 9.3695 | 7.5721 |
| CRR | 500 | 9.3862 | 7.5820 |
| Leisen-Reimer | 25 | 9.3898 | 7.5861 |
| Leisen-Reimer | 101 | 9.3904 | 7.5852 |

CRR converges slowly and oscillates as the strike falls between nodes (25 steps overshoots). Leisen-Reimer places the nodes so the strike is handled well and reaches four-decimal accuracy with about 100 steps. The American put is worth about 0.17 more than the European one here: that is the early-exercise premium. Your Lab's `av_tree` is a vectorized CRR with Hull's escrowed-dividend treatment; switching its node construction to Leisen-Reimer would let `AV_STEPS` drop from 150 to roughly 50 with better accuracy.

### Log price vs arithmetic price in the models

- Black-Scholes, the binomial family, Heston, jumps and Lévy models all model ln S. Their implied expected growth is exponential and their volatility scales with √T.
- Bachelier models S directly: linear growth, normal not lognormal, and constant dollar volatility. It is the right model when a quantity can go negative or moves by similar dollar amounts at any level.
- CEV, SABR and displaced diffusion sit in between. SABR's β and CEV's β dial the model from arithmetic (β = 0) to logarithmic (β = 1). With β < 1, volatility rises as price falls, which produces the equity skew. This is the pricing-model version of the Box-Cox growth dial in the scaling section.

### Scaling assumptions and where they break

- √T scaling. All the diffusion models assume H = 0.5 for price. Your measured H ≈ 0.6 implies realized variance over 5 to 10 days runs higher than daily variance × T, so comparing a √T-scaled realized volatility to implied volatility understates realized at those horizons.
- Fractional Brownian motion for price is not used for pricing because, with H ≠ 0.5 and no trading costs, it allows arbitrage (Rogers, 1997). Rough-volatility models instead put the fractional scaling in volatility, where Gatheral, Jaisson and Rosenbaum measured H near 0.1.
- Fat tails. A tail exponent near 3 means Black-Scholes underprices far out-of-the-money options. Jump and Lévy models, or stochastic volatility, fix this; the negative ρ your Heston fit estimates from live chains is the market's version of it.
- The log contract. A payoff of ln(S\_T / S\_0) prices realized variance almost model-free, which is why VIX is computed from a strip of out-of-the-money options. It is the cleanest bridge between a realized-volatility estimate from OHLC bars and an option price.

### Connecting price/volume signals to option pricing

| From the signal side | To the pricing side |
| --- | --- |
| Yang-Zhang or Garman-Klass realized volatility | Compare to implied volatility for the volatility risk premium |
| HAR-RV forecast | Forward realized volatility over the option's life |
| Hurst / variance-ratio scaling | Correct √T scaling of that forecast |
| Tail exponent and MAX | Whether wings are cheap or rich vs a lognormal |
| Compression (CMP) | Long-premium timing: low realized volatility before expansion |
| Gap and earnings history | Jump size for a Merton-style earnings adjustment |
| Leverage effect in returns | Sign and size of skew (CEV β, Heston ρ) |

# Part V · Implementation

## Mapping to the War Room

The War Room already covers distance-style momentum, episodic pivots, a 57-alpha engine and solid volatility plumbing; the biggest gaps are trend-quality and growth-type measures, a scale-safety check on the alphas, and cost estimates. The stack below uses only price and volume and fits your Massive Starter data.

### What exists today

| Area | Already built | Category |
| --- | --- | --- |
| Relative strength | IBD RS (ratio form), RS 8-week pivot, RS leaders | A |
| Trend filters | Minervini Trend Template, Weinstein stage, Kell cycle | A, H |
| Event | Episodic pivot tiers, Gap family by #20 and #101, ORB model | G |
| Formulaic alphas | 57 WorldQuant alphas in MOM, MRV, VOL, CMP, CND, VWP, IND; composite, Alpha Map, rotation map | E |
| Volatility | HAR-RV on Garman-Klass plus overnight, Hurst-scaled RV study | D, scaling |
| Pricing | Vectorized CRR with escrowed dividends, Barone-Adesi-Whaley, Heston via Lewis's formula, de-Americanized IV | Pricing |
| Statistics | BH q-values, split halves, clustered errors, walk-forward | H |

### Additions, in priority order

| # | Addition | What it adds | Section | Effort |
| --- | --- | --- | --- | --- |
| 1 | Anchor-invariance test in `alpha_features.py` | Rescale one stock's prices; flag alphas whose values change; rewrite with ratios and log differences | E | Small |
| 2 | Trend-quality trio | Log IBD RS, frog-in-the-pan ID, exponential-regression slope × R² | A, scaling | Small |
| 3 | Growth-type classifier | Log curvature c, Box-Cox λ, rolling DFA H, VR(5) and VR(20) per stock; feeds backlog item 1 (entry mode) | Scaling | Medium |
| 4 | High-volume flag | Volume in the top decile of its own last 50 days; becomes the backlog item 2 volume-surge badge | C | Small |
| 5 | Yang-Zhang compression percentile | Proper OHLC volatility for gap-prone names; CMP score | D | Small |
| 6 | Overnight vs intraday split | 20-day overnight minus intraday log returns; institutional vs retail pattern | G | Small |
| 7 | Continuous EP score | log move × ln(volume multiple) × close location, ranked within the day | G | Small |
| 8 | Cost and impact filter | Abdi-Ranaldo spread plus square-root impact at your size; a Preflight gate | F | Medium |
| 9 | Climax flag | Log curvature c > 0 with LPPLS confidence on extended leaders | Scaling | Medium |
| 10 | Leisen-Reimer nodes in `av_tree` | Same accuracy with about a third of the steps | Pricing | Small |
| 11 | Volume-conditioned autocorrelation β₂ | Per-stock read on whether volume spikes follow through or fade | C | Medium |

### A price/volume-only signal stack

1. Universe and liquidity: dollar volume, Amihud rank, spread estimate. Drop names where expected impact plus spread exceeds a quarter of the average winning move.
2. Regime and scaling per stock: DFA H, VR(5), VR(20), log curvature c. Output: TREND, REVERT or RANDOM, plus a climax flag.
3. Trend quality (for TREND names): log IBD RS, 52-week-high nearness, frog-in-the-pan ID, exponential-regression score.
4. Setup timing: CMP compression percentile, pullback s-score vs sector ETF, close location, VWAP distance.
5. Event layer: EP score, overnight vs intraday split, high-volume flag.
6. Entry mode: breakout and continuation for TREND; pullback for REVERT; no trade for RANDOM unless an EP fires.
7. Validation: every new feature goes through the Setup ledger and Alpha Map with BH q ≤ 0.10 and split halves before it enters the conviction score.

### Three clocks for the War Room algo

The horizon map implies a layered design in which each layer runs on the clock its signals lead on, so slow signals never time entries and fast signals never pick the universe.

| Layer | Clock | Families | Recompute | Role |
| --- | --- | --- | --- | --- |
| Universe | Months | A (12-1, 52-week high, frog-in-the-pan, log IBD RS), X (industry lead, leadership pairs), D (low IVOL) | Weekly | Which names are worth watching |
| Setup | Days to weeks | C (abnormal volume), D (compression), B (pullback s-score), E (101 Alphas composite), X (volume and size leaders) | Daily after the close | Which names are coiled for a 2-to-5-day burst |
| Trigger | Minutes to a session | G (gap zone, opening range, VWAP, close location), F (imbalance, spread gate) | Intraday | When to enter and whether the gap is holding |
| Hold | Matches the signal that fired | Burst: 2 to 5 days; news-backed EP runner: 20 to 100 days | Daily | Time stop at the right end of the window |

Two additions follow from this structure:

- An IC-decay table per family on your Massive panel (k = 1 to 60 days), used to set each layer's recompute frequency and each setup's time stop from data rather than from the papers.
- Cross-asset lead features: last week's return of each industry's high-volume leaders as an input for its smaller names, and the 1-to-10-day cross-correlation of each leadership pair with its sector's constituents.

## Reading list

Start with the six marked ★: together they cover the formulaic alphas, momentum quality, volume, scaling and option pricing. Links go to pages checked for this draft; the rest are standard journal citations.

### Foundations and scaling

- ★ Lo, A. & MacKinlay, A.C. (1988). Stock market prices do not follow random walks: evidence from a simple specification test. Review of Financial Studies 1(1), 41–66. [MIT page](https://web.mit.edu/Alo/www/Papers/lo-mackinlay-88.html)
- Lo, A. (1991). Long-term memory in stock market prices. Econometrica 59(5).
- Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. Quantitative Finance 1(2).
- Hurst, H.E. (1951). Long-term storage capacity of reservoirs. Transactions of the ASCE 116.
- Mandelbrot, B. & Wallis, J. (1969). Robustness of the rescaled range R/S. Water Resources Research 5(5).
- Peng, C.-K. et al. (1994). Mosaic organization of DNA nucleotides (introduces DFA). Physical Review E 49.
- Kantelhardt, J. et al. (2002). Multifractal detrended fluctuation analysis. Physica A 316.
- Di Matteo, T. (2007). Multi-scaling in finance. Quantitative Finance 7(1).
- Gabaix, X., Gopikrishnan, P., Plerou, V. & Stanley, H.E. (2003). A theory of power-law distributions in financial market fluctuations. Nature 423.
- Clauset, A., Shalizi, C. & Newman, M. (2009). Power-law distributions in empirical data. SIAM Review 51(4). [arXiv 0706.1062](https://arxiv.org/abs/0706.1062)
- Johansen, A., Ledoit, O. & Sornette, D. (2000). Crashes as critical points. International Journal of Theoretical and Applied Finance 3(2).
- Filimonov, V. & Sornette, D. (2013). A stable and robust calibration scheme of the log-periodic power law model. Physica A 392(17). [arXiv 1108.0099](https://arxiv.org/abs/1108.0099)
- Box, G. & Cox, D. (1964). An analysis of transformations. Journal of the Royal Statistical Society B 26(2).
- Clenow, A. (2015). Stocks on the Move. Book.
- Kaufman, P. (1995). Smarter Trading. Book (efficiency ratio).

### Momentum and trend

- Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers. Journal of Finance 48(1).
- ★ Moskowitz, T., Ooi, Y.H. & Pedersen, L.H. (2012). Time series momentum. Journal of Financial Economics 104(2), 228–250. [SSRN](https://papers.ssrn.com/abstract=2089463)
- George, T. & Hwang, C.-Y. (2004). The 52-week high and momentum investing. Journal of Finance 59(5), 2145–2176.
- ★ Da, Z., Gurun, U. & Warachka, M. (2014). Frog in the pan: continuous information and momentum. Review of Financial Studies 27(7), 2171–2218. [RePEc](https://ideas.repec.org/a/oup/rfinst/v27y2014i7p2171-2218..html)
- Han, Y., Zhou, G. & Zhu, Y. (2016). A trend factor: any economic gains from using information over investment horizons? Journal of Financial Economics 122(2), 352–375. [EconPapers](https://econpapers.repec.org/RePEc:eee:jfinec:v:122:y:2016:i:2:p:352-375)
- Novy-Marx, R. (2012). Is momentum really momentum? Journal of Financial Economics 103(3).
- Moskowitz, T. & Grinblatt, M. (1999). Do industries explain momentum? Journal of Finance 54(4).
- Blitz, D., Huij, J. & Martens, M. (2011). Residual momentum. Journal of Empirical Finance 18(3).
- Barroso, P. & Santa-Clara, P. (2015). Momentum has its moments. Journal of Financial Economics 116(1).
- Daniel, K. & Moskowitz, T. (2016). Momentum crashes. Journal of Financial Economics 122(2).
- Lempérière, Y. et al. (2014). Two centuries of trend following. Journal of Investment Strategies 3(3).
- Huang, D., Li, J., Wang, L. & Zhou, G. (2020). Time series momentum: is it there? Journal of Financial Economics 135(3).

### Reversal and statistical arbitrage

- Jegadeesh, N. (1990). Evidence of predictable behavior of security returns. Journal of Finance 45(3).
- Lehmann, B. (1990). Fads, martingales, and market efficiency. Quarterly Journal of Economics 105(1).
- Lo, A. & MacKinlay, A.C. (1990). When are contrarian profits due to stock market overreaction? Review of Financial Studies 3(2).
- De Bondt, W. & Thaler, R. (1985). Does the stock market overreact? Journal of Finance 40(3).
- Avellaneda, M. & Lee, J.H. (2010). Statistical arbitrage in the US equities market. Quantitative Finance 10(7).
- Gatev, E., Goetzmann, W. & Rouwenhorst, K.G. (2006). Pairs trading. Review of Financial Studies 19(3).
- Nagel, S. (2012). Evaporating liquidity. Review of Financial Studies 25(7).
- Avramov, D., Chordia, T. & Goyal, A. (2006). Liquidity and autocorrelations in individual stock returns. Journal of Finance 61(5).

### Volume and liquidity

- ★ Gervais, S., Kaniel, R. & Mingelgrin, D. (2001). The high-volume return premium. Journal of Finance 56(3).
- Campbell, J., Grossman, S. & Wang, J. (1993). Trading volume and serial correlation in stock returns. Quarterly Journal of Economics 108(4).
- Llorente, G., Michaely, R., Saar, G. & Wang, J. (2002). Dynamic volume-return relation of individual stocks. Review of Financial Studies 15(4).
- Amihud, Y. (2002). Illiquidity and stock returns. Journal of Financial Markets 5(1).
- Barber, B. & Odean, T. (2008). All that glitters: the effect of attention and news on buying behavior. Review of Financial Studies 21(2).
- Lee, C. & Swaminathan, B. (2000). Price momentum and trading volume. Journal of Finance 55(5).
- Datar, V., Naik, N. & Radcliffe, R. (1998). Liquidity and stock returns. Journal of Financial Markets 1(2).
- Chordia, T., Subrahmanyam, A. & Anshuman, V.R. (2001). Trading activity and expected stock returns. Journal of Financial Economics 59(1).

### Volatility and range

- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. Journal of Business 53(1).
- Garman, M. & Klass, M. (1980). On the estimation of security price volatilities from historical data. Journal of Business 53(1).
- Rogers, L.C.G. & Satchell, S. (1991). Estimating variance from high, low and closing prices. Annals of Applied Probability 1(4).
- Yang, D. & Zhang, Q. (2000). Drift-independent volatility estimation based on high, low, open, and close prices. Journal of Business 73(3).
- Ang, A., Hodrick, R., Xing, Y. & Zhang, X. (2006). The cross-section of volatility and expected returns. Journal of Finance 61(1).
- Bali, T., Cakici, N. & Whitelaw, R. (2011). Maxing out: stocks as lotteries. Journal of Financial Economics 99(2).
- Frazzini, A. & Pedersen, L.H. (2014). Betting against beta. Journal of Financial Economics 111(1).
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics 7(2).
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics 31(3).
- Amaya, D., Christoffersen, P., Jacobs, K. & Vasquez, A. (2015). Does realized skewness predict the cross-section of equity returns? Journal of Financial Economics 118(1).

### Formulaic alphas

- ★ Kakushadze, Z. (2016). 101 formulaic alphas. Wilmott Magazine 84, 72–80. [arXiv 1601.00991](https://arxiv.org/abs/1601.00991)
- Tu, Z., Xiang, X. & Huang, J. (2026). Adjustment-anchor dependence in formulaic alpha languages: a certified grammar and a re-anchoring audit. [arXiv 2611.07751](https://arxiv.org/abs/2611.07751)
- Microsoft Qlib, Alpha158 data handler. [GitHub](https://github.com/microsoft/qlib)
- Guotai Junan Securities (2017). Multi-factor stock selection based on short-period price-volume features (Alpha191). Broker research report.
- Du, J., Walter, A. & Ulrich, M. (2026). Cross-market alpha: testing short-term trading factors in the US market via double-selection LASSO. [arXiv 2601.06499](https://arxiv.org/abs/2601.06499)
- Tulchinsky, I. et al. (2019). Finding Alphas, 2nd ed. Wiley (chapter on equity price and volume).
- Yu, S. et al. (2023). Generating synergistic formulaic alpha collections via reinforcement learning (AlphaGen). KDD 2023.

### Microstructure

- Roll, R. (1984). A simple implicit measure of the effective bid-ask spread. Journal of Finance 39(4).
- Corwin, S. & Schultz, P. (2012). A simple way to estimate bid-ask spreads from daily high and low prices. Journal of Finance 67(2).
- Abdi, F. & Ranaldo, A. (2017). A simple estimation of bid-ask spreads from daily close, high, and low prices. Review of Financial Studies 30(12).
- Kyle, A. (1985). Continuous auctions and insider trading. Econometrica 53(6).
- Pastor, L. & Stambaugh, R. (2003). Liquidity risk and expected stock returns. Journal of Political Economy 111(3).
- Easley, D., López de Prado, M. & O'Hara, M. (2012). Flow toxicity and liquidity in a high-frequency world. Review of Financial Studies 25(5).
- Tóth, B. et al. (2011). Anomalous price impact and the critical nature of liquidity in financial markets. Physical Review X 1.

### Gaps, events and intraday

- Lou, D., Polk, C. & Skouras, S. (2019). A tug of war: overnight versus intraday expected returns. Journal of Financial Economics 134(1).
- Chan, W.S. (2003). Stock price reaction to news and no-news: drift and reversal after headlines. Journal of Financial Economics 70(2).
- Savor, P. (2012). Stock returns after major price shocks: the impact of information. Journal of Financial Economics 106(3).
- Aboody, D., Even-Tov, O., Lehavy, R. & Trueman, B. (2018). Overnight returns and firm-specific investor sentiment. Journal of Financial and Quantitative Analysis 53(2).
- Heston, S., Korajczyk, R. & Sadka, R. (2010). Intraday patterns in the cross-section of stock returns. Journal of Finance 65(4).
- Gao, L., Han, Y., Li, S. & Zhou, G. (2018). Market intraday momentum. Journal of Financial Economics 129(2).
- Bernard, V. & Thomas, J. (1989). Post-earnings-announcement drift. Journal of Accounting Research 27.
- Brandt, M., Kishore, R., Santa-Clara, P. & Venkatachalam, M. (2008). Earnings announcements are full of surprises. Working paper.

### Technical rules and testing

- Brock, W., Lakonishok, J. & LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of stock returns. Journal of Finance 47(5).
- Sullivan, R., Timmermann, A. & White, H. (1999). Data-snooping, technical trading rule performance, and the bootstrap. Journal of Finance 54(5).
- Lo, A., Mamaysky, H. & Wang, J. (2000). Foundations of technical analysis. Journal of Finance 55(4).
- Neely, C., Rapach, D., Tu, J. & Zhou, G. (2014). Forecasting the equity risk premium: the role of technical indicators. Management Science 60(7).
- Han, Y., Yang, K. & Zhou, G. (2013). A new anomaly: the cross-sectional profitability of technical analysis. Journal of Financial and Quantitative Analysis 48(5).
- Bajgrowicz, P. & Scaillet, O. (2012). Technical trading revisited: false discoveries, persistence tests, and transaction costs. Journal of Financial Economics 106(3).
- Harvey, C., Liu, Y. & Zhu, H. (2016). …and the cross-section of expected returns. Review of Financial Studies 29(1).
- Hou, K., Xue, C. & Zhang, L. (2020). Replicating anomalies. Review of Financial Studies 33(5). [NBER w23394](https://www.nber.org/papers/w23394)

### Option pricing

- Black, F. & Scholes, M. (1973). The pricing of options and corporate liabilities. Journal of Political Economy 81(3).
- ★ Cox, J., Ross, S. & Rubinstein, M. (1979). Option pricing: a simplified approach. Journal of Financial Economics 7(3).
- Leisen, D. & Reimer, M. (1996). Binomial models for option valuation: examining and improving convergence. Applied Mathematical Finance 3(4).
- Jarrow, R. & Rudd, A. (1983). Option Pricing. Book.
- Boyle, P. (1986). Option valuation using a three-jump process. International Options Journal 3.
- Barone-Adesi, G. & Whaley, R. (1987). Efficient analytic approximation of American option values. Journal of Finance 42(2).
- Longstaff, F. & Schwartz, E. (2001). Valuing American options by simulation: a simple least-squares approach. Review of Financial Studies 14(1).
- Merton, R. (1976). Option pricing when underlying stock returns are discontinuous. Journal of Financial Economics 3(1–2).
- Kou, S. (2002). A jump-diffusion model for option pricing. Management Science 48(8).
- Heston, S. (1993). A closed-form solution for options with stochastic volatility. Review of Financial Studies 6(2).
- Dupire, B. (1994). Pricing with a smile. Risk 7(1).
- Hagan, P., Kumar, D., Lesniewski, A. & Woodward, D. (2002). Managing smile risk. Wilmott Magazine.
- Madan, D., Carr, P. & Chang, E. (1998). The variance gamma process and option pricing. European Finance Review 2(1).
- Gatheral, J., Jaisson, T. & Rosenbaum, M. (2018). Volatility is rough. Quantitative Finance 18(6).
- Demeterfi, K., Derman, E., Kamal, M. & Zou, J. (1999). More than you ever wanted to know about volatility swaps. Goldman Sachs Quantitative Strategies.
- Breeden, D. & Litzenberger, R. (1978). Prices of state-contingent claims implicit in option prices. Journal of Business 51(4).
- Rogers, L.C.G. (1997). Arbitrage with fractional Brownian motion. Mathematical Finance 7(1).

### Regimes (AQR and related)

- Hurst, B., Ooi, Y.H. & Pedersen, L.H. (2017). A century of evidence on trend-following investing. Journal of Portfolio Management, Fall 2017. [AQR](https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing)
- Ilmanen, A., Israel, R., Lee, R., Moskowitz, T. & Thapar, A. (2021). How do factor premia vary over time? A century of evidence. Journal of Investment Management 19(4). [SSRN](https://papers.ssrn.com/abstract=3400998)
- Asness, C., Chandra, S., Ilmanen, A. & Israel, R. (2017). Contrarian factor timing is deceptively difficult. Journal of Portfolio Management 43(5). [AQR](https://www.aqr.com/insights/research/journal-article/contrarian-factor-timing-is-deceptively-difficult)
- Asness, C., Frazzini, A. & Pedersen, L.H. (2019). Quality minus junk. Review of Accounting Studies 24(1). [SSRN](https://papers.ssrn.com/abstract=2312432)
- Asness, C., Moskowitz, T. & Pedersen, L.H. (2013). Value and momentum everywhere. Journal of Finance 68(3).
- Cooper, M., Gutierrez, R. & Hameed, A. (2004). Market states and momentum. Journal of Finance 59(3).
- Asem, E. & Tian, G. (2010). Market dynamics and momentum profits. Journal of Financial and Quantitative Analysis 45(6).
- Daniel, K. & Moskowitz, T. (2016). Momentum crashes. Journal of Financial Economics 122(2). [NBER](https://www.nber.org/papers/w20439)
- Moreira, A. & Muir, T. (2017). Volatility-managed portfolios. Journal of Finance 72(4). [NBER](https://www.nber.org/papers/22208)
- Greenwood, R., Shleifer, A. & You, Y. (2019). Bubbles for Fama. Journal of Financial Economics 131(1). [EconPapers](https://econpapers.repec.org/RePEc:eee:jfinec:v:131:y:2019:i:1:p:20-43)

### Quant process

- Grinold, R. (1989). The fundamental law of active management. Journal of Portfolio Management 15(3).
- Clarke, R., de Silva, H. & Thorley, S. (2002). Portfolio constraints and the fundamental law of active management. Financial Analysts Journal 58(5).
- López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley (purged cross-validation, embargo).
- Bailey, D. & López de Prado, M. (2014). The deflated Sharpe ratio. Journal of Portfolio Management 40(5).
- Hamilton, J. (2018). Why you should never use the Hodrick-Prescott filter. Review of Economics and Statistics 100(5).

### Lead-lag and horizons

- Jegadeesh, N. & Titman, S. (2001). Profitability of momentum strategies: an evaluation of alternative explanations. Journal of Finance 56(2).
- Chordia, T. & Swaminathan, B. (2000). Trading volume and cross-autocorrelations in stock returns. Journal of Finance 55(2). [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:55:y:2000:i:2:p:913-935)
- Hou, K. (2007). Industry information diffusion and the lead-lag effect in stock returns. Review of Financial Studies 20(4).
- Cohen, L. & Frazzini, A. (2008). Economic links and predictable returns. Journal of Finance 63(4).
- Menzly, L. & Ozbas, O. (2010). Market segmentation and cross-predictability of returns. Journal of Finance 65(4).
- Lee, C., Sun, S., Wang, R. & Zhang, R. (2019). Technological links and predictable returns. Journal of Financial Economics 132(3).
- Hong, H., Torous, W. & Valkanov, R. (2007). Do industries lead stock markets? Journal of Financial Economics 83(2). [eScholarship](https://escholarship.org/uc/item/6x49x543)
- Tse, Y. (2015). Do industries lead stock markets? A reexamination. Journal of Empirical Finance 34. [RePEc](https://ideas.repec.org/a/eee/empfin/v34y2015icp195-203.html)
- Rapach, D., Strauss, J. & Zhou, G. (2013). International stock return predictability: what is the role of the United States? Journal of Finance 68(4).
- Kawaller, I., Koch, P. & Koch, T. (1987). The temporal price relationship between S&P 500 futures and the S&P 500 index. Journal of Finance 42(5).
- Pan, J. & Poteshman, A. (2006). The information in option volume for future stock prices. Review of Financial Studies 19(3).
- Cremers, M. & Weinbaum, D. (2010). Deviations from put-call parity and stock return predictability. Journal of Financial and Quantitative Analysis 45(2).
- Heston, S., Korajczyk, R. & Sadka, R. (2010), as above. [arXiv 1005.3535](https://arxiv.org/abs/1005.3535)
- Gervais, Kaniel & Mingelgrin (2001), as above. [Working paper](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2014/04/9901.pdf)

### Data science and machine learning

- Gu, S., Kelly, B. & Xiu, D. (2020). Empirical asset pricing via machine learning. Review of Financial Studies 33(5). [NBER](https://nber.org/papers/w25398)
- Bailey, D., Borwein, J., López de Prado, M. & Zhu, Q.J. (2017). The probability of backtest overfitting. Journal of Computational Finance 20(4). [SSRN](https://papers.ssrn.com/abstract=2326253)
- López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley (triple-barrier labels, meta-labeling, sample uniqueness, purged and combinatorial cross-validation).
- Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). NeurIPS 2017.
- Hamilton, J. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. Econometrica 57(2).
- Adams, R. & MacKay, D. (2007). Bayesian online changepoint detection. arXiv 0710.3742.
- McElreath, R. (2020). Statistical Rethinking, 2nd ed. CRC Press (hierarchical models and partial pooling).

## Iteration log and next passes

Pass 1 (Dec 13, 2026) laid out every category with formulas, log/scale tags and papers. Pass 2 (same day) reorganized the guide around a quant pipeline, ordered the signal library by horizon, and added lead/lag windows, the horizon map, indicator lag and cross-asset lead-lag. Pass 3 (same day) added the regime playbook: six regimes with detection rules, AQR and academic evidence, and full entry, trade and exit specs. Pass 4 (same day) added Part VI, the data science companion, without changing earlier parts. The next passes turn it from a catalog into tested evidence on your own data.

### Known limits of this draft

- Family assignments of the 101 Alphas are by formula reading and may differ from `ID_TO_CAT`.
- Many trading-based anomalies weaken or vanish under stricter tests: Hou, Xue and Zhang (2020) could not replicate short-term reversal, share turnover or turnover volatility once microcaps were down-weighted. Effects in this guide are hypotheses for your universe, not facts about it.
- The Box-Cox growth dial and the continuous EP score are constructions for this guide and have no published track record.
- Most papers test monthly cross-sections; your holding period is days to weeks. Horizon matters for every sign.

### Planned passes

- [ ] Pass 2: pull the full 101 formula list and tag all 101 as scale-safe or not, cross-checked against the anchor-dependence paper's list
- [ ] Pass 3: compute each family's IC decay (k = 1 to 60 days) on the current watchlist from Massive daily bars and replace the paper-based windows with measured ones
- [ ] Pass 4: growth-type classifier prototype (log curvature, Box-Cox λ, DFA H, variance ratios) with a chart of a few known leaders
- [ ] Pass 5: code snippets for every new signal in the additions table, written to the War Room conventions
- [ ] Pass 6: pricing appendix with Leisen-Reimer, Merton jump earnings adjustment and a log-contract variance estimate
- [ ] Pass 7: deeper reading notes on the six starred papers

# Part VI · Data science companion

## Project overview for data science readers

This project builds and validates a system that forecasts short-horizon stock returns and trade outcomes from price and volume data alone, then decides which trade types to take in which market regime. Parts I to V are the domain research; this part states the same work in data science terms.

| Element | Summary |
| --- | --- |
| Problem | Rank about 1,500 US stocks each day by expected 2-to-20-day return, and estimate the win probability of specific trade setups, conditional on the market regime |
| Why it is hard | Low signal-to-noise (useful daily IC is 0.02 to 0.05), non-stationarity across regimes, overlapping labels, heavy tails, and a large space of candidate signals that invites overfitting |
| Data | Daily and minute OHLCV and options data from the Massive API; FRED macro series; a weekly screened watchlist; a point-in-time panel of roughly 1,700 tickers |
| Features | About 200 engineered signals in eight families (Part II), all transformed to be scale-free; 57 WorldQuant formulaic alphas compressed with PCA |
| Targets | Forward log returns at 1 to 60 days; triple-barrier labels (+20% before −7%); six market-regime labels (Part III) |
| Models | Rank-composite baseline, regularized regression, gradient-boosted trees, a small neural network, a Markov regime model, HAR volatility forecasts, Heston option-pricing calibration |
| Validation | Walk-forward with purging and embargo, Newey-West errors, Benjamini-Hochberg false-discovery control, split-half stability, permutation importance |
| Delivery | Daily GitHub Actions pipeline feeding a Streamlit dashboard, plus a separate research lab app |

### Status, stated honestly

- **Built and running:** the data pipeline and dashboard; a 57-alpha feature panel; a PCA plus regression model of 5-day forward log returns; an alpha-by-trade-type map with clustered errors and BH q-values; a breakout classifier with walk-forward validation and permutation importance; HAR-RV volatility forecasts; Heston calibration to option chains.
- **Designed in this guide, not yet measured:** IC-decay windows per signal family, the regime-conditional playbook, the growth-type classifier and the scale-safety rewrite of the formulaic alphas. The experiment plan below turns each into a test.
- **Not claimed:** live trading profitability. A portfolio reader should see a research process with controls against overfitting, not a promise of returns.

## System architecture

The system is a seven-stage pipeline in which every model, old or new, must pass one shared validation gate before its output reaches a trading decision.

> Diagram: system architecture. Live version on the Pipeline page (`pages/6_Pipeline.py`).

Stages 1 and 2 run on the daily GitHub Actions schedule; stages 3 to 6 run in the research environment and re-run when a feature or model changes; stage 7 is the Streamlit layer. The dashed loop is the part a reviewer should notice: features and models that fail validation go back for revision or are dropped, rather than being kept because they looked good in-sample.

## Data engineering

The core dataset is a long-format panel with one row per ticker per trading day. Getting it right matters more than any model choice: most published backtest failures trace back to survivorship, look-ahead or adjustment errors in this layer.

### Sources

| Source | Content | Frequency | Use |
| --- | --- | --- | --- |
| Massive API (stocks) | OHLCV, VWAP, trade counts | Daily and minute bars | All price and volume features |
| Massive API (options) | Option bars and chains | Daily | Implied volatility, skew, Heston calibration |
| FRED | Real rates, curve spreads, Fed stance | Daily | Regime model inputs |
| Barchart screener exports | Weekly candidate list | Weekly | Watchlist, theme taxonomy |
| Sector ETF bars | 11 sectors plus leadership pairs | Daily | Sector-relative residuals, regime correlation |

### Panel schema

| Column | Type | Note |
| --- | --- | --- |
| date | date | Trading day, exchange calendar |
| ticker | string | Point-in-time symbol |
| open, high, low, close | float64 | Split- and dividend-adjusted with a frozen anchor date |
| volume | float64 | Adjusted in the opposite direction to prices |
| vwap | float64 | Session VWAP; typical price as a labeled fallback |
| dollar\_volume | float64 | close × volume, for liquidity filters |
| in\_universe | bool | Membership as of that date (no look-ahead) |
| sector, industry, theme | category | As of that date |
| asof\_adjust | date | The adjustment anchor used, for reproducibility |

### Rules that prevent leakage at the data layer

1. **Point-in-time universe.** A stock enters the training data only on dates when it would have passed the screen; delisted names stay in their history.
2. **Frozen adjustments.** Store the adjustment anchor with the data and re-run the anchor-invariance test (Category E) after every corporate action.
3. **Timestamp discipline.** Features computed at the close of day t may only predict returns from the open of t + 1 onward (delay-1).
4. **Survivorship check.** Compare the panel's ticker count per year with the provider's full listing count; a shrinking count back in time signals missing dead stocks.

### Data-quality tests

| Test | Rule | Action on failure |
| --- | --- | --- |
| OHLC consistency | low ≤ open, close ≤ high | Drop the bar, log the ticker |
| Return outliers |  | daily log return |
| Stale prices | Close unchanged for 5 sessions with zero volume | Mark as non-trading |
| Gaps in history | Missing sessions inside a listing period | Forward-fill nothing; exclude windows that span the gap |
| Row parity | Watchlist and theme files have equal row counts | Fail the pipeline step |
| Scale invariance | Rescaling a stock's prices leaves every feature unchanged | Fail the feature build |

Storage follows the War Room's existing layout: Parquet for the panel and features (columnar, typed, fast to filter by date), SQLite for small relational tables, and JSON with atomic writes for dashboard snapshots.

## Feature engineering

Every signal in Part II is a feature-engineering decision with a standard data science name. Stating them that way shows the reasoning a reviewer looks for: why each transform was chosen, what it protects against, and how leakage is prevented.

| Guide concept | Data science technique | Why |
| --- | --- | --- |
| Log prices and log returns | Variance-stabilizing transform | Makes returns additive over time and closer to symmetric |
| Ratios instead of price levels | Scale-invariant features | Removes price level as a hidden confounder; passes the anchor test |
| ln(V) and V / average volume | Log transform, normalization by own history | Volume is heavy-tailed and trends with share count |
| Cross-sectional rank and z-score | Per-date rank-gauss or z-score normalization | Removes market-wide level shifts; makes features comparable across dates |
| Winsorizing at 1% and 99% | Outlier clipping | Keeps one bad print from dominating a regression |
| Sector-relative residuals | Residualization, group demeaning | Isolates stock-specific signal from sector moves |
| Rolling windows (5, 21, 63, 252) | Multi-scale time-series features | Captures the lead windows in the horizon map |
| Hurst, variance ratio, log curvature | Engineered regime and shape descriptors | Gives models the growth-type information raw returns hide |
| 57 alphas compressed to principal components | PCA for correlated features | Alphas overlap heavily; components are more stable |
| Sign alignment (alpha #101) | Feature orientation before aggregation | Prevents equal-weight composites from cancelling |
| Indicator lag table | Causal (one-sided) filters only | Two-sided smoothers leak the future |

### Normalization recipe

```latex
x^{*}_{i,t} = \Phi^{-1}\!\left(\frac{\operatorname{rank}_t(\operatorname{clip}(x_{i,t}, q_{0.01}, q_{0.99})) - 0.5}{N_t}\right)
```

Each day, clip the feature to its 1st and 99th percentiles across stocks, rank it, and map ranks to normal scores. The result has the same distribution every day, so a model trained in 2021 sees the same scale in 2026.

### A leakage-safe feature in code

```python
import numpy as np
import pandas as pd

def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker", group_keys=False)
    p["logret"] = g["close"].apply(lambda s: np.log(s).diff())
    # 12-1 momentum: log return from t-252 to t-21, known at the close of t
    p["mom_12_1"] = g["logret"].apply(lambda r: r.shift(21).rolling(231).sum())
    # abnormal volume: today's volume vs its own prior 50 days (excludes today)
    p["rvol_50"] = g["volume"].apply(lambda v: np.log(v / v.shift(1).rolling(50).mean()))
    # cross-sectional rank per date, centred on zero
    for col in ["mom_12_1", "rvol_50"]:
        p[col + "_cs"] = p.groupby("date")[col].rank(pct=True) - 0.5
    return p
```

Every rolling window looks only backward, the normalizer uses only that day's cross-section, and the target (next section) starts at t + 1.

### Feature selection without overfitting

- Rank features by out-of-sample IC inside the walk-forward loop, never on the full sample.
- Cluster features by correlation and keep one or two per cluster; the 101 Alphas' 15.9% average pairwise correlation hides tight clusters within families.
- Gu, Kelly and Xiu (2020) found every machine-learning method agreed on the same dominant signals: momentum, liquidity and volatility variants. Those families should anchor the baseline before anything exotic is added.

## Targets and labels

The project uses three kinds of target, each matched to a decision: a continuous return for ranking stocks, a barrier label for judging trades, and a regime label for choosing the playbook. Defining them carefully is where finance differs most from textbook machine learning.

| Target | Definition | Task | Decision it serves |
| --- | --- | --- | --- |
| Forward log return | ln(C\_{t+h} / O\_{t+1}) for h = 1, 5, 10, 20, 60 | Regression; cross-sectional ranking | Which names to watch and size |
| Residual forward return | Forward return minus beta × sector-ETF return | Regression | Stock-specific edge, net of the market |
| Triple-barrier label | +1 if price hits +20% before −7%, −1 if the reverse, 0 if neither within the time limit | Classification | Whether a setup is worth taking |
| Meta-label | 1 if the trade the rules already chose was profitable | Binary classification | Whether to take, and how much to size, a signal that fired |
| Regime label | One of six regimes from the Part III rules, or a latent state from an HMM | Classification or unsupervised | Which playbook applies |

### Triple-barrier and meta-labeling

López de Prado (2018) proposed labeling each event by which of three barriers price touches first: a profit-take, a stop-loss, or a time limit. Your "+20% before −7%" rule is a triple-barrier label with asymmetric barriers. Meta-labeling adds a second model on top of a rule-based signal: the rules decide the direction and the setup, and the model only predicts whether this particular instance will work. That split fits the War Room well, because the setup logic already exists and the model's job becomes sizing and filtering.

### Overlapping labels

A 20-day forward return computed every day shares 19 days with the next day's label. The labels are not independent, so naive standard errors and naive cross-validation both overstate accuracy. Three fixes are used:

1. **Sample weights by uniqueness.** Weight each label by the average inverse number of labels that overlap it on each day of its window.
2. **Newey-West or clustered errors** for every t-statistic on overlapping returns.
3. **Purging and embargo** in cross-validation (next sections).

### Label hygiene

- Entry is the next open, never the signal day's close, matching the delay-1 rule.
- Costs are subtracted inside the label (spread estimate plus square-root impact), so a model never learns to predict untradable moves.
- Delisted stocks keep their final return, including a delisting loss, instead of dropping out of the label set.

## Models

The modeling strategy climbs a ladder: every complex model must beat a simple baseline out of sample, or it is dropped. Gu, Kelly and Xiu (2020) found trees and neural networks beat linear models on stock returns mainly by capturing interactions between predictors, which is exactly the regime × signal structure this guide describes.

### Return and trade models

| Model | Task | Why it is in the ladder | Interpretability | Status |
| --- | --- | --- | --- | --- |
| Equal-weight rank composite | Rank stocks | The baseline every model must beat; no parameters to overfit | Full | Built (alpha composite) |
| PCA + linear regression | Forward 5-day log return | Handles 57 correlated alphas | High | Built (local research) |
| Ridge / elastic net | Forward returns | Shrinkage for many weak features | High | Planned |
| Gradient-boosted trees | Returns, win probability | Learns interactions such as momentum × regime | Medium, with SHAP | Built (breakout model) |
| Small neural network | Win probability | Smooth nonlinear interactions | Low to medium | Built (breakout model) |
| Meta-label classifier | Take or skip a fired setup | Sizes and filters rule-based signals | Medium | Planned |

### Regime and volatility models

| Model | Task | Note |
| --- | --- | --- |
| Empirical Markov transition matrix | Next-state probabilities over 8 narrative states | Built (regime model) |
| Gaussian hidden Markov model | Latent regimes from returns, volatility and breadth | Script written; integration planned |
| Markov-switching regression | Returns whose mean and variance change by state | Hamilton (1989) |
| Bayesian online change-point detection | Probability a new regime just began | Adams & MacKay (2007); backlog item 13 |
| HAR-RV | Multi-horizon realized-volatility forecast | Built (options lab) |
| Heston calibration | Implied-volatility surface fit by nonlinear least squares | Built (options lab) |

### Bayesian partial pooling for rare regimes

Crises are rare, so a setup's average return in a crisis rests on very few trades. A hierarchical model shrinks those thin estimates toward the setup's overall average, by an amount the data decide:

```latex
R_k \sim \mathcal{N}(\mu_{s[k],\,r[k]},\, \sigma), \quad \mu_{s,r} = \alpha_s + \beta_r + \gamma_{s,r}, \quad \gamma_{s,r} \sim \mathcal{N}(0, \tau)
```

Here R\_k is trade k's result in R multiples, s is the setup, r the regime, and τ is learned: if setups behave alike across regimes, τ shrinks and estimates pool; if regimes really matter, τ grows and each cell keeps its own estimate. The output is a posterior distribution of expectancy per setup and regime, so the playbook's "allowed setups" can be chosen by the probability that expectancy is positive rather than by a point estimate.

### Explaining the models

- **Permutation importance:** shuffle one feature on the test fold and measure the drop in AUC or IC (already in the breakout model).
- **SHAP values:** per-prediction attributions for tree models, aggregated by feature family (Lundberg & Lee, 2017).
- **Partial dependence by regime:** how a feature's effect changes from Goldilocks to Crisis; the plots that best show a portfolio reviewer the regime logic.

## Evaluation and validation

A model in this project counts as working only if it clears three bars: it predicts out of sample, it makes money after costs in a simulation, and its result survives corrections for the number of things tried. Each bar has its own metrics.

### Metrics

| Bar | Metric | What it answers |
| --- | --- | --- |
| Prediction | Rank IC and IC t-stat (Newey-West) | Does the score order stocks correctly? |
| Prediction | IC decay curve, k = 1 to 60 days | Over what window does it predict? |
| Prediction | Top-minus-bottom decile return | Is the ordering economically large? |
| Classification | AUC, Brier score, calibration curve | Are win probabilities accurate, not just ranked? |
| Economics | Expectancy in R, hit rate, payoff ratio | Does the trade rule make money per trade? |
| Economics | Net Sharpe, max drawdown, turnover | Does it survive costs and stay tolerable? |
| Robustness | Split-half sign agreement, BH q-value | Is it stable and not a multiple-testing fluke? |
| Robustness | Deflated Sharpe, probability of backtest overfitting | How much of the backtest is selection luck? |

### Validation schemes

1. **Walk-forward (expanding window).** Train on everything before a date, test on the next block, roll forward. Mirrors live use.
2. **Purged k-fold with embargo.** Remove training rows whose label windows overlap the test fold, and drop a gap after it, so overlapping labels cannot leak.
3. **Combinatorial purged cross-validation.** Many train/test splits from the same data, giving a distribution of out-of-sample results instead of one path.
4. **Untouched holdout.** The most recent 12 months stay locked until the final model is chosen, then are used once.

Bailey, Borwein, López de Prado and Zhu (2017) estimate the probability of backtest overfitting with combinatorially symmetric cross-validation: how often the configuration that was best in-sample ranks below the median out of sample. It is a single number a portfolio reviewer can read directly.

### Backtest pitfalls and the controls used

| Pitfall | Symptom | Control in this project |
| --- | --- | --- |
| Look-ahead bias | IC above 0.10, near-perfect timing | Delay-1 features, next-open entries, one-sided filters |
| Survivorship bias | Returns too high in early years | Point-in-time universe with delisted names |
| Adjustment-anchor drift | Results change after a re-download | Frozen anchor; scale-invariance unit test |
| Overlapping labels | t-stats too high | Uniqueness weights, Newey-West, purging |
| Data snooping | Best of many variants looks great, then fails | BH q-values, deflated Sharpe, holdout |
| Regime non-stationarity | Works in one period only | Split-half test; results reported per regime |
| Ignored costs | Edge vanishes live | Spread and square-root impact inside the label |
| Capacity | Edge only in names you cannot trade size in | Dollar-volume floor; impact at your position size |

## Experiment plan

Each claim in this guide becomes a pre-registered experiment: the hypothesis, metric and pass bar are written down before the data are looked at. Written this way, a null result is still a finished, reportable experiment, which is what makes the project credible as a portfolio.

| # | Hypothesis | Method | Metric | Pass bar | Source section |
| --- | --- | --- | --- | --- | --- |
| E1 | Each signal family's IC is positive inside its horizon-map window and fades after it | Marginal IC at k = 1 to 60 days per family | IC decay curve, Newey-West t | Peak inside the window with t ≥ 2.5; BH q ≤ 0.10 | Lead/lag horizon map |
| E2 | Log-form IBD RS ranks as well as or better than the ratio form | Walk-forward rank IC at 20 and 60 days | IC difference, paired by date | Log form not worse; better with t ≥ 2 | Category A |
| E3 | Scale-safe rewrites of the 101 Alphas keep their out-of-sample IC | Rewrite anchor-dependent alphas with ratios; compare | IC, and the rescaling unit test | Same or higher IC; 100% pass the rescaling test | Category E |
| E4 | Breakout and EP expectancy is highest in Goldilocks and lowest in Crisis and Rebound | Hierarchical Bayesian model of trade R by setup and regime | Posterior expectancy per cell | P(Goldilocks > Crisis) ≥ 0.9 | Part III |
| E5 | Growth-type features add information to the breakout classifier | Add log curvature, Box-Cox λ, DFA H, VR(5); compare variants | Out-of-sample AUC, paired by day | ADDS INFORMATION under the existing test (t ≥ 2.5, both halves, q ≤ 0.10) | Scaling diagnostics |
| E6 | Abnormal volume predicts returns over the following 20 to 100 days | Event study on the top-decile volume flag | Cumulative abnormal log return | Positive at 20 days with t ≥ 2.5 | Category C |
| E7 | Hurst-scaled stops cut premature stop-outs without lowering expectancy | Re-run the Setup ledger with √T vs T^H stop widths | Stop-out rate, expectancy | Fewer stop-outs, expectancy not lower | Category D |
| E8 | Regime-based sizing raises the ledger's risk-adjusted return | Constant size vs the regime size multiplier | Net Sharpe, max drawdown, deflated Sharpe | Higher deflated Sharpe, smaller drawdown | Part III |

### How each experiment is written up

1. Question and hypothesis, in one sentence each.
2. Data: universe, dates, and what was excluded and why.
3. Method: features, target, model and validation scheme.
4. Result: the one chart that answers the question, plus the metric table.
5. Verdict against the pre-set pass bar: pass, fail or inconclusive.
6. Limitations and what would change the conclusion.

Negative results stay in the write-up. A portfolio that shows E3 failing and explains why is more convincing than one that only reports wins.

## Packaging it as a portfolio

A reviewer spends a few minutes on a portfolio project, so the package should let them see the question, the method and one honest result within the first screen, with depth available for anyone who keeps reading. This guide serves as the design document; the repository and a short write-up carry the results.

### Repository layout

```text
price-volume-regimes/
  README.md              question, approach, headline results, how to run
  docs/
    design.md            this guide, exported
    experiments/         one write-up per experiment (E1 to E8)
    model_card.md
  data/                  schemas and small demo samples only, no licensed data
  src/
    ingest/              Massive and FRED loaders, adjustment anchor, quality tests
    features/            one module per signal family (A to H, X), scale-invariance tests
    labels/              forward returns, triple barrier, regime labels, uniqueness weights
    models/              baselines, linear, trees, NN, HMM, Bayesian pooling
    validation/          walk-forward, purged CV, BH, deflated Sharpe, PBO
  notebooks/             exploration, figures for each write-up
  tests/                 leakage, invariance and label tests
  app/                   Streamlit demo running on demo data
  environment.yml        pinned versions
```

### README outline

1. One-sentence problem and one-sentence result.
2. The headline chart, such as IC decay by signal family or expectancy by regime.
3. Data and universe, with dates and what is excluded.
4. Method in five bullets: features, labels, models, validation, overfitting controls.
5. Results table with confidence intervals, including the experiments that failed.
6. Limitations.
7. How to reproduce: one command on demo data.

### Model card

| Field | Content |
| --- | --- |
| Intended use | Research and ranking of swing-trade candidates; not automated execution |
| Training data | Universe, dates, frequency, adjustment anchor |
| Inputs | Feature families and their lookbacks |
| Outputs | Score, win probability, regime label, size multiplier |
| Evaluation | Out-of-sample metrics by regime, with dates |
| Known failure modes | Momentum crashes in rebounds, thin crisis samples, cost sensitivity in small caps |
| Retraining | Schedule and the drift check that triggers it |

### Reproducibility and hygiene

- Pin package versions; fix random seeds; record the data snapshot date and adjustment anchor with every result.
- Keep API keys in environment secrets, never in the repo.
- Do not publish licensed market data. Ship schemas, synthetic demo data and aggregate results instead; the existing demo modes in the War Room apps already do this.
- Make every chart in the write-up regenerable from a script.

### Presenting it

A strong two-minute version of the project follows one arc: the question (which price and volume signals predict short-horizon returns, and does the answer depend on market regime?), the hard part (low signal-to-noise, overlapping labels, overfitting risk), the method (scale-free features, purged walk-forward, false-discovery control, Bayesian pooling for rare regimes), one result with its uncertainty, and what you would do next.

## Skills map

The project covers the full data science lifecycle on a hard, noisy problem. The table points a reviewer to where each competency shows.

| Competency | Where it shows | Evidence a reviewer can check |
| --- | --- | --- |
| Problem framing | Project overview; Targets and labels | Three targets tied to three decisions |
| Data engineering | Data engineering; existing GitHub Actions pipeline | Point-in-time panel, quality tests, scheduled jobs |
| Time-series analysis | Part I scaling diagnostics; Category D | Hurst, variance ratio, HAR-RV, GARCH |
| Feature engineering | Part II; Feature engineering | About 200 scale-free features with leakage rules and unit tests |
| Statistical inference | Lead/lag tables; Evaluation | Newey-West errors, clustered errors, false-discovery control |
| Machine learning | Models | Baselines through trees and neural nets, with walk-forward validation |
| Unsupervised learning | Regime models | HMM, PCA, k-means archetypes in the Alphas tab |
| Bayesian modeling | Bayesian partial pooling | Hierarchical expectancy by setup and regime |
| Model interpretation | Explaining the models | Permutation importance, SHAP, partial dependence by regime |
| Experiment design | Experiment plan | Pre-registered hypotheses with pass bars |
| Quantitative finance | Parts I to IV | Factor research, option pricing, regime-aware sizing |
| Visualization and delivery | Dashboards; this guide's charts | Streamlit apps, horizon map, regime map |
| MLOps basics | Packaging it as a portfolio | Pinned environments, CI tests, model card, retraining rule |
