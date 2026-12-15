# Predictor: Cross-Sectional Equity Ranking with Automated Paper Trading

> Educational research project. Not financial advice. All trading is on an
> Alpaca **paper** account (simulated money), and the execution code refuses
> to run against any endpoint that is not the paper API.

## At a glance

| | |
|---|---|
| What | A LightGBM model ranks about 500 US stocks every 10 trading days and trades a paper account, automated with GitHub Actions |
| Main finding | The ranking signal is weak and not statistically significant |
| Biggest flaw found | The backtest used today's S&P 500 list. Counting a stock only after it joined cuts the long/short Sharpe from 0.55 to 0.21 |
| What the model mostly does | Favors volatile stocks. One input, 120-day volatility, ranks about as well as the whole model |
| Live, 7 Aug to 11 Dec 2026 | Account -10.7%, SPY -8.5% (simulated money) |
| Engineering | Purged walk-forward validation, a one-time untouched holdout, unit tests, paper-only safety check |

![Sharpe ratio of three portfolios at trading costs from 0 to 30 basis points](docs/cost_sensitivity.png)

*Exploratory backtest, explained under research test 3. Sharpe ratio means return per unit of risk.*

## What it does

Every 10 trading days the system scores about 500 large US stocks with a
LightGBM ranking model, goes long the top-ranked decile (50 stocks) and short
the bottom-ranked decile (50 stocks), and places the orders through the
Alpaca paper-trading API. A GitHub Actions workflow runs it on a weekday
schedule, so it operates without a laptop or server of mine switched on.

## Honest summary

The goal was not to "predict the stock market". It was to build the pipeline
the way quantitative research is done, and to test rigorously whether the
signal is real.

- **Hindsight bias in the backtest (test 9).** The stock list is today's S&P 500,
  so the backtest could buy companies years before they joined the index.
  Counting a stock only from the day it joined cut the long/short Sharpe from
  0.55 to 0.21 and the return from 6.5% to 2.3% a year. Even this is generous,
  because companies that left the index are mostly missing.
- **The model is mostly a volatility bet (test 10).** It favors volatile stocks,
  and 120-day volatility on its own ranks about as well as the full model.
  Training on scrambled answers found nothing, and rebuilding the inputs from
  past data only showed no sign of peeking into the future.
- The model shows a **weak ranking signal** (Information Coefficient of about
  0.016 in the backtest and 0.027 on a later untouched period), concentrated
  almost entirely in the top-ranked stocks. It is **not statistically
  significant**.
- Once market exposure was hedged out, the edge was **not statistically
  significant** either: alpha t-statistic 0.76 in the v1 backtest and 0.30 on
  the untouched holdout.
- The good-looking raw Sharpe on the holdout (1.28) is mostly market beta
  (SPY explains 73% of the returns) in a rising market. The book is a
  market-exposed factor tilt, **not market-neutral**.
- Two offline tests (below) found no sign of stock-selection skill: making the
  book sector- or beta-neutral removes the return, and the model does not beat
  simple rules by a statistically meaningful margin.
- Adding four company-financial ratios from SEC filings did not clearly improve
  the ranking (test 4 below).
- Neither did an earnings-improvement input (test 5), and holding for 20 days
  instead of 10 looked cheaper but not clearly better (test 6).
- A drill of the live bot's data handling (test 11) found it trades on stale or
  partial price data. Fixes are planned.
- Several early results looked much better than they were because of bugs in
  my own analysis. Finding and fixing them is documented below.
- Buying only the top-ranked stocks earned more in the backtest, but mostly by
  taking much more risk.
- Live paper trading so far (9 completed periods) is statistically inconclusive,
  and the account is -10.7% since August.

Every idea tested so far, including the failures, is in the
[experiment log](EXPERIMENTS.md).
New ideas are now tracked on new data only, under rules written in advance:
[forward test](FORWARD_TEST.md).

## Backtest results

Out-of-sample predictions from purged walk-forward validation, 10-day
rebalance, long top decile / short bottom decile, 10 bps cost per trade.

| | v1 (first build) | v2 (rebuild, currently deployed) |
|---|---|---|
| Mean IC | 0.0164 | 0.0155 |
| IC-IR | 0.083 | 0.080 |
| Raw long-short Sharpe | 0.89 | 0.67 |
| Raw annualized return | 14.9% | 7.5% |
| Max drawdown | about -20% | -16% |

Average 10-day forward return by predicted decile (v2, 1 = bottom, 10 = top):

| D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 |
|---|---|---|---|---|---|---|---|---|---|
| 0.51% | 0.50% | 0.51% | 0.51% | 0.62% | 0.65% | 0.64% | 0.75% | 0.95% | 1.22% |

Deciles 1 to 5 are essentially indistinguishable. The model separates the top
of the ranking from the rest but cannot reliably identify the worst stocks.

Market-exposure analysis (run on v1, 228 independent 10-day periods):

| Portfolio | Beta to SPY | Annualized alpha | Alpha t-stat | Sharpe |
|---|---|---|---|---|
| Raw long-short | 0.24 | 13.3% | 2.24 | 0.89 |
| Beta-neutral | -0.08 | 3.4% | 0.76 | 0.13 |

Caveats on these numbers:
- The hedge and regression scripts from v1 are **not included in this
  repository**, so the table above is reported from the original runs and
  cannot be reproduced from this repo.
- The hedge analysis was not repeated on v2, which has a near-identical IC
  and decile profile.
- In v1, IC was negative in 2018, 2022 and 2026, so the edge is
  regime-dependent.

## Untouched holdout (run once)

After the model was frozen, it was scored once on 2 Jan 2025 to 23 Jul 2026
(389 dates, about 494 stocks, 39 non-overlapping 10-day periods), a period it
was never trained or tuned on. It was run once with `holdout_eval.py`. **That
holdout is now used up.** It must not be re-run with `--force`, and any new idea
has to be judged on future data only.

| Metric | Result |
|---|---|
| Mean IC (all dates) | +0.0270 |
| Mean IC (non-overlapping periods) | +0.0240 (t = 0.89, positive in 64% of periods) |
| Long minus short, per 10-day period | +1.32% (t = 1.73) |
| Long leg vs the universe | +1.04% (t = 1.82) |
| Short leg | -0.28% |

Average 10-day forward return by predicted decile (1 = bottom, 10 = top):

| D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 |
|---|---|---|---|---|---|---|---|---|---|
| 0.44% | 0.50% | 0.58% | 0.62% | 0.56% | 0.56% | 0.54% | 0.60% | 1.25% | 1.72% |

Same shape as the backtest: only the top two deciles stand out.

Cost-adjusted long-short book at 1% per stock, 10 bps cost: return 15.3% a
year, volatility 11.9%, Sharpe 1.28, max drawdown -10.1%.

Market exposure of that book: beta to SPY +0.78 (t = 10.07), alpha +1.6% a
year (t = 0.30), R-squared 0.73.

IC by quarter: 2025 Q1 -0.121, Q2 +0.189, Q3 +0.061, Q4 +0.038; 2026 Q1
-0.016, Q2 +0.022, Q3 (partial) -0.045.

**Reading it honestly:** this is a weak, statistically insignificant ranking
signal, concentrated at the top of the ranking, and it replicates the backtest.
The raw Sharpe is mostly market beta in a rising market; the beta-independent
alpha is about zero. The same survivorship bias as the backtest applies (today's
S&P 500 list), so even these numbers are flattered.

## Exploratory research (offline, nothing here changed the live system)

Tests 1 to 3 re-use the model's saved out-of-sample scores (181 non-overlapping
10-day periods, same timing, same top/bottom-decile 50/50 book and same 10 bps
cost as the live logic). Scripts are in `research/`. They only read local data
files and never touch Alpaca. The period was inspected many times already, so
these are **exploratory**: ideas to judge on future paper trading, not proof.

**1. Does sector- or beta-neutral construction help?** (`neutral_research.py`;
sectors are today's S&P 500 sectors, 488 stocks)

| Version | Sharpe | Beta to SPY | Alpha per year | Alpha t |
|---|---|---|---|---|
| Baseline (live logic) | 0.65 | 0.37 | +1.9% | 0.56 |
| Sector-neutral | 0.42 | 0.25 | -0.2% | -0.09 |
| Beta-hedged | 0.15 | 0.05 | +1.5% | 0.35 |
| Sector and beta neutral | -0.24 | 0.00 | -1.7% | -0.55 |

Hedging out the market removes most of the return (matching the v1 finding),
and picking stocks inside each sector does worse than the baseline. So part of
the apparent edge was exposure to the market and to the right sectors, not
stock picking. No version has an alpha t-stat above 1.

**2. Does the model beat simple rules?** (`simple_baselines.py`; the direction
of each rule was fixed in advance, not chosen after seeing results)

| Strategy | IC | Sharpe | Beta | Alpha t |
|---|---|---|---|---|
| LightGBM model (live) | 0.018 | 0.66 | 0.38 | 0.60 |
| Momentum 12-1 | 0.013 | -0.08 | -0.06 | 0.13 |
| Reversal (buy last month's losers) | 0.009 | -0.25 | 0.21 | -1.46 |
| Low volatility 60d | -0.019 | -0.82 | -0.46 | -0.91 |
| Low beta | -0.023 | -0.71 | -0.51 | -0.51 |
| Near 52-week high | -0.008 | -0.73 | -0.35 | -0.83 |
| Blend of momentum, near-high, low-vol | -0.004 | -0.64 | -0.34 | -0.61 |

Random scores give an IC between -0.006 and +0.008 over 20 trials. Three more
single rules (momentum 6-1, low volatility 120d, RSI 14) also had Sharpe below
zero. The model is the only strategy with a positive Sharpe, but its alpha
(+2.0% a year, t = 0.60) cannot be told apart from zero, or from the simple
rules, and its raw return comes with a market beta of 0.38 while most simple
rules had zero or negative beta in a rising market. Reading: no evidence of
stock-selection skill, only a hint that the model combines the features
better than any single one.

**3. Trading costs, and long-only** (`cost_longonly.py`)

Sharpe ratio at different one-way trading costs (10 basis points = 0.10%):

| Book | 0 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| Long/short (live logic) | 0.84 | 0.74 | 0.65 | 0.46 | 0.27 |
| Long only (top decile) | 0.96 | 0.93 | 0.90 | 0.85 | 0.79 |
| 50% top decile, 50% short SPY | 0.92 | 0.88 | 0.83 | 0.74 | 0.66 |

Risk and return at 10 basis points:

| Book | Return per year | Volatility | Max drawdown | Beta | Alpha t |
|---|---|---|---|---|---|
| Long/short | 7.2% | 11.0% | -15.7% | 0.37 | 0.56 |
| Long only | 27.8% | 30.8% | -46.5% | 1.54 | 1.15 |
| Long with SPY short | 7.1% | 8.5% | -10.6% | 0.27 | 1.15 |
| SPY | 14.5% | 17.8% | -31.1% | 1.00 | - |
| All stocks, equal amounts | 16.7% | 19.3% | -35.5% | 1.04 | 0.77 |

- The long/short book is sensitive to costs: its Sharpe falls from 0.65 to 0.27
  if costs triple.
- Long only beat SPY by 14.4% a year, but with a beta of 1.54 and a 46.5% fall
  from peak. Its Sharpe (0.90) is close to SPY (0.82) and to holding every
  stock (0.86), and its alpha (t = 1.15) is not significant.
- Survivorship bias flatters long-only books most, and short-borrow fees are not
  modeled. This is not a reason to change the live system.

**How Sharpe is calculated** (`sharpe_check.py`)

Sharpe figures elsewhere in this README are compound yearly return divided by
yearly volatility. The standard definition uses the average period return, minus
cash interest where money must be invested. At 10 bps:

| Book | As reported | Standard |
|---|---|---|
| Long/short (live logic) | 0.65 | 0.68 |
| Long only | 0.90 | 0.89 |
| 50% top decile, 50% short SPY | 0.83 | 0.85 |
| SPY | 0.82 | 0.73 |
| All stocks, equal amounts | 0.86 | 0.78 |

Cash interest (3-month US Treasury bill, 2.3% a year on average) was subtracted
from long only, SPY and all stocks, not from the two books that are about equal
long and short. The main conclusions do not change.

**How reliable is the Sharpe?** (`trade_delay.py`, `luck_range.py`)

Figures above, such as 0.65 for long/short, come from one choice of start day.
Averaged over all 10 possible start days it is **0.56**, which is the fairer
figure.

Buying later makes little difference (long/short, 10 bps):

| Entry | Sharpe | Return per year |
|---|---|---|
| Signal close (backtest) | 0.56 | 6.5% |
| Next day's open | 0.54 | 6.3% |
| Next day's close | 0.56 | 6.4% |

Reshuffling the periods 5,000 times in three-month blocks shows how much could be
luck:

| Book | Sharpe | 95% range | Higher than SPY in |
|---|---|---|---|
| Long/short (live logic) | 0.56 | -0.14 to 1.31 | 21% of reshuffles |
| Long only | 0.91 | 0.11 to 2.03 | 65% |
| All stocks, equal amounts | 0.88 | 0.12 to 1.96 | 68% |
| SPY | 0.83 | 0.09 to 1.89 | - |

For the live method, a true Sharpe of zero cannot be ruled out. Long only does no
better against SPY than simply holding every stock.

**Does the live bot match training?** (`live_check.py`)

Each past rebalance was rebuilt from finished closing prices and compared with
what the bot logged.

| Runs | Same buy picks | Same short picks |
|---|---|---|
| While the US market was shut (3) | 99% | 98% |
| While it was open (7) | 92% | 90% |

The inputs are built correctly. But when a run happens during market hours, the
unfinished day's price is used as that day's close, which training never did.
It changed about one pick in twelve. This check does not show whether that
helped or hurt returns. The fix is planned after the 29 December 2026 review.

**4. Do company financials help?** (`edgar_coverage.py`, `fundamentals_test.py`)

Unlike tests 1 to 3, this one retrains the model, once without and once with four
ratios built from SEC EDGAR filings: earnings yield, cash-flow yield,
book-to-price and return on equity. A figure is used only from the day after it
was filed.

- **Coverage first.** Net income, equity and operating cash flow passed the pass
  mark set beforehand in every year from 2018 to 2024. Revenue did not (76% in
  2018, mark 80%), so it was left out.
- **Pass rule, fixed before the run:** a rank IC gain with t of at least 2 on
  non-overlapping periods, and a higher long/short Sharpe.

| From 2018 | Rank IC | Sharpe | Return per year | Max drawdown |
|---|---|---|---|---|
| Without ratios | 0.0130 | 0.44 | 4.9% | -15.9% |
| With ratios | 0.0142 | 0.51 | 5.6% | -18.6% |

**Result: failed.** The IC gain was 0.0017 per period (t = 0.44, 176 periods),
positive in four years and negative in three. That is too small to tell apart
from luck, so the live model is unchanged. These numbers are not directly
comparable with the tables above, because the dates and calculation differ. The
period had already been inspected, and survivorship bias applies.

**5. Does earnings improvement help?** (`earnings_test.py`)

One new input: the latest quarter's profit minus the same quarter a year earlier,
divided by company value. Fourth quarters are derived from annual reports, and the
method matched four reported Apple and Microsoft changes. A figure counts only
from the day after its SEC filing, which is later than the first earnings
announcement. The pass rule, fixed beforehand and stricter because this period had
been reused: a rank IC gain with t of at least 2.5, a higher Sharpe, and a gain in
at least 5 of 7 years.

| From 2018 | Rank IC | Sharpe | Return per year | Max drawdown |
|---|---|---|---|---|
| Without | 0.0130 | 0.44 | 4.9% | -15.9% |
| With | 0.0129 | 0.58 | 6.7% | -14.3% |

**Result: failed.** The IC did not improve (-0.0007 per period, t = -0.25), with a
gain in 4 of 7 years. The higher Sharpe is not supported by better ranking.

**6. Hold for 20 days instead of 10?** (`holding_period.py`)

Same saved scores and same book, nothing retrained, averaged over all 20 possible
start days. Pass rule, fixed beforehand: at 10 bps a higher average Sharpe, higher
on at least 16 of 20 start days, and a median t of at least 2.5 for the return gain.

| Cost per trade | Sharpe, 10 days | Sharpe, 20 days | Return per year, 10 days | Return per year, 20 days |
|---|---|---|---|---|
| 0 bps | 0.73 | 0.76 | 8.8% | 9.3% |
| 10 bps | 0.55 | 0.65 | 6.7% | 7.9% |
| 30 bps | 0.21 | 0.43 | 2.6% | 5.3% |

**Result: failed.** Twenty days had the higher Sharpe on 16 of 20 start days and
the saving grows with trading costs, but the median t of the gain was only 1.15
(range -0.48 to +2.37). The live system still rebalances every 10 days.

**7. How did it behave in the hardest periods?** (`stress_test.py`)

Return, with the worst fall inside the period in brackets (10 bps). Scores come
from models trained only on earlier data. The 2025 sell-off is left out because it
lies in the holdout.

| Period | Long/short (live) | Long only | All stocks | SPY |
|---|---|---|---|---|
| Late-2018 sell-off | -5.8% (-8.2%) | -23.3% | -18.9% | -19.3% |
| COVID crash | -10.8% (-20.3%) | -48.2% (-52.7%) | -38.3% | -33.7% |
| COVID rebound | +18.9% (-11.5%) | +104.2% | +62.7% | +57.4% |
| Vaccine rotation | +25.1% (-3.9%) | +61.4% | +24.5% | +14.0% |
| 2022 bear market | -6.1% (-12.1%) | -22.3% | -18.8% | -24.5% |

Long/short fell much less than the market because much of the market move cancels
between its long and short sides, not because it picks better. It still lost money
in every fall. Long only mostly magnified the market. Survivorship bias flatters
all of these.

**8. Three tests built to expose weaknesses** (`weakness_tests.py`)

*Monkey test.* Sharpe before costs, against 1,000 random portfolios of the same
size. "Same risk" monkeys must pick as many high and low beta stocks as the model.

| Book | Monkeys | Model | Typical monkey | Model beats |
|---|---|---|---|---|
| Long/short | any stock | 0.74 | -0.01 | 100% |
| Long/short | same risk | 0.74 | 0.56 | 100% |
| Long only | any stock | 0.97 | 0.86 | 100% |
| Long only | same risk | 0.97 | 0.91 | 99% |

The picks are not random, but most of the long/short score comes from the risk
tilt (the same-risk monkeys already reach 0.56). This is on today's list, so
hindsight (test 9) is included.

*Remove the winners* (long/short, 10 bps). The 10 best stocks added +27% of a
total +64%, and the 10 worst -8%. The best were CVNA, TSLA, VRT, APP, NVDA, SMCI,
TRGP, DXCM, APA and MRNA. Sharpe was 0.56 for all stocks, 0.36 without the 10 best
and 0.61 without the 10 worst. Information technology, energy and consumer
discretionary supplied most of the gain.

*Shelf life.* The ranking does not fade with a longer wait:

| Days ahead | Rank IC | t | Top minus bottom per 10 days |
|---|---|---|---|
| 1 | 0.0021 | 0.43 | 0.77% |
| 5 | 0.0108 | 1.00 | 0.73% |
| 10 | 0.0156 | 1.05 | 0.71% |
| 20 | 0.0231 | 1.25 | 0.76% |
| 60 | 0.0433 | 1.38 | 0.69% |

None is statistically significant. The signal is slow, so rebalancing every 10 days
is not essential.

**9. Hindsight in the stock list** (`members_only.py`)

Several of the best stocks above joined the S&P 500 only after large rises (the
join dates are in `research/sp500_join_dates.csv`). Here a stock counts only from the
day it joined. "Retrained" means the model was trained again on members only.

| Case | Stocks per date | Rank IC | Long/short Sharpe | Long/short per year | Long only | All stocks |
|---|---|---|---|---|---|---|
| Today's list, retrained | 475 | 0.0156 | 0.55 | 6.5% | 27.7% | 16.6% |
| Members only, retrained | 414 | 0.0103 | 0.21 | 2.3% | 17.9% | 13.8% |

About two thirds of the long/short return came from knowing in advance which
companies would join. The result is still generous, because companies that have
since left the index are mostly missing. Retraining on members only barely
changed the scores, so the live model is unchanged.

**10. Is the model sound inside?** (`model_checks.py`, on members-only data)

- **Look-ahead:** inputs rebuilt from past data only matched the stored values
  99.7% to 99.9% of the time. No sign of peeking into the future.
- **Scrambled answers:** models trained on shuffled results found nothing.

| | Rank IC | Long/short Sharpe |
|---|---|---|
| Real answers | 0.0103 | 0.21 |
| Scrambled, 3 runs | -0.0072, -0.0011, 0.0047 | -0.76, -0.77, -0.16 |

- **X-ray:** ranking accuracy lost when one input is shuffled, accuracy of each
  input alone, and whether the model's order follows it.

| Input | IC lost if shuffled | IC on its own | Model follows it |
|---|---|---|---|
| vol_120d | 0.0079 | 0.0149 | +0.66 |
| vol_60d | 0.0026 | 0.0108 | +0.63 |
| mom_1m_reversal | 0.0025 | -0.0174 | -0.27 |
| mom_12_1 | 0.0013 | -0.0012 | -0.16 |
| rsi_14 | 0.0011 | -0.0111 | -0.28 |
| dist_52w_high | 0.0006 | -0.0150 | -0.52 |
| mom_6_1 | 0.0005 | -0.0077 | -0.09 |
| ma_50_200_cross | -0.0020 | -0.0062 | -0.20 |
| rolling_beta | -0.0053 | 0.0161 | +0.38 |

The ranking leans on volatility: it prefers volatile stocks, and 120-day volatility
alone (IC 0.0149) is as good as the full model (0.0103). A simple volatility rule
may do as well, which is a risk-factor bet rather than stock selection.

**11. Sabotage drill on the live bot** (`sabotage_drill.py`)

The bot's own data, ranking and weighting code was run on made-up prices with
deliberate faults, using the real model. No Alpaca client is created, so no order
can be sent.

| Fault | Should | Bot did | |
|---|---|---|---|
| 5 stocks missing | trade | traded | OK |
| 30 stocks missing | stop | stopped | OK |
| Benchmark (SPY) missing | stop | stopped | OK |
| A price of zero | stop | stopped at the order step | OK |
| Prices 20 days old | stop | **traded** | weak |
| Only 3 stocks have the newest day | stop | **ranked just 3 stocks** | weak |
| Unadjusted 10-for-1 split | leave out | **bought the stock** | weak |

Yahoo normally adjusts splits and none of these faults has been seen in the live
log, but the guards are planned: refuse to trade on stale or partial data, and use
only finished daily prices.

## Live paper-trading record

Account equity as recorded by the system at each rebalance (from
`logs/rebalance_cycles.jsonl`). This is not a daily series.

| Rebalance date | Equity | Orders skipped |
|---|---|---|
| 2026-08-07 | $100,000 | 0 |
| 2026-08-21 | $102,953 | ES (cannot be shorted) |
| 2026-09-04 | $103,515 | BRK-B (symbol not found) |
| 2026-09-18 | $106,493 | 0 |
| 2026-10-02 | $112,966 | 0 |
| 2026-10-16 | $104,206 | 0 |
| 2026-10-30 | $97,918 | HD (cannot be shorted) |
| 2026-11-13 | $93,134 | 0 |
| 2026-11-27 | $88,756 | 0 |
| 2026-12-11 | $89,294 | 0 |

To see how the picks performed, I used the closing prices logged at each
rebalance to measure the 50 longs and 50 shorts until the next one (price
return only, dividends excluded; the logged close is the prior close at run
time, so figures are approximate). Percentages:

| Period | Long 50 | Short 50 | Long minus short | Account | SPY | Rank IC |
|---|---|---|---|---|---|---|
| 08-07 to 08-21 | +5.3% | -0.4% | +5.7% | +3.0% | -0.3% | +0.13 |
| 08-21 to 09-04 | -0.3% | -0.7% | +0.4% | +0.5% | +0.6% | -0.00 |
| 09-04 to 09-18 | -1.1% | -4.2% | +3.1% | +2.9% | -1.4% | +0.03 |
| 09-18 to 10-02 | +4.3% | -2.4% | +6.7% | +6.1% | +1.3% | +0.12 |
| 10-02 to 10-16 | -5.7% | +2.7% | -8.3% | -7.8% | -0.5% | -0.10 |
| 10-16 to 10-30 | -3.8% | +2.7% | -6.5% | -6.0% | -1.8% | -0.20 |
| 10-30 to 11-13 | -3.3% | +1.9% | -5.2% | -4.9% | +0.2% | -0.14 |
| 11-13 to 11-27 | -4.8% | +0.0% | -4.8% | -4.7% | -3.2% | -0.26 |
| 11-27 to 12-11 | -1.9% | -3.4% | +1.5% | +0.6% | -3.4% | +0.12 |

- **Overall:** the account is -10.7% since the start, against SPY
  -8.5% and the equal-weight universe -3.4%. It is 21%
  below its 2026-10-02 peak of $112,966.
- **Statistically inconclusive.** Mean live IC is -0.035 (standard error
  0.049, t = -0.71) and the mean long-minus-short spread is
  -0.8% per period (t = -0.44) over 9 periods. That cannot be told apart
  from zero, and it is within about 1 standard error of the backtest's
  weak +0.016.
- **Regime dependence.** The long-minus-short spread averaged +4.0% in the first
  four periods, -6.2% in the next four, and was +1.5% in the latest one.
- **Not market-neutral in practice.** The longs are concentrated in
  high-momentum technology, semiconductor and crypto-related stocks and the
  shorts in utilities, REITs and other defensives. Over the 9 periods the
  long basket fell about 11% and the short basket only about 4%.
- The account's profit and loss matches the long-minus-short basket returns
  to within about 1 point after the first period, so the logs are a
  reliable record.

## Method

**Universe:** 500 tickers in `data/universe.txt` (the S&P 500 constituents
that survived the data and liquidity filters, plus SPY as the market
benchmark).

**Features (9, all price-derived):** 12-1 month momentum, 6-1 month momentum,
1-month reversal, 60-day and 120-day volatility, 120-day rolling beta vs SPY,
distance from the 52-week high, RSI(14), and a 50/200-day moving-average
crossover. Each feature is converted to a cross-sectional percentile rank
within each date, so stocks are compared with each other, not with their own
history. A liquidity filter drops stocks under $5M average daily dollar
volume.

**Label:** 10-day forward return, converted to a percentile rank within each
date, then binned into 5 relevance levels for the ranker.

**Model:** LightGBM `LGBMRanker`, LambdaRank objective, one query group per
date (200 trees, learning rate 0.05, 31 leaves, seed 42).

**Validation:** expanding-window walk-forward cross-validation with
**purging** (training samples whose 10-day label window overlaps the test
period are removed) and a 10-day **embargo** after each test fold. 5 splits
are configured; the first has no prior history, so 4 folds are evaluated.

**Evaluation:** daily Spearman Information Coefficient, decile table, and a
cost-adjusted long-short backtest sampled every 10th trading day.

**Deployed model:** a frozen file, `models/best_model.pkl` (the final
walk-forward fold). It is not retrained automatically; retraining is a
deliberate manual step. The price data used for training ends in
December 2024, so all live trading happens after the data the model saw.

## Repository layout

| File | Purpose |
|---|---|
| `Pipeline.py` | Downloads 2015-2025 prices and builds the base dataset |
| `patch_add_spy.py` | Adds SPY (needed for rolling beta; `Pipeline.py` does not fetch it) |
| `features.py` | Feature engineering and cross-sectional ranking |
| `cv_splitter.py` | Purged walk-forward splitter and label construction |
| `train_model.py` | Trains the ranker, saves the model and out-of-sample predictions |
| `evaluate.py` | IC, decile table and cost-adjusted backtest |
| `extract_universe.py` | Writes `data/universe.txt` from the feature dataset |
| `holdout_eval.py` | One-off evaluation of the frozen model on Jan 2025 to Jul 2026, a period it never saw |
| `live_report.py` | Rebuilds the live-versus-SPY table from `logs/rebalance_cycles.jsonl` (read-only; downloads SPY with yfinance when the log lacks it) |
| `research/` | Offline research scripts (sector lookup, neutral-portfolio test, simple-rule baselines, cost and long-only test, SEC coverage check, fundamentals, earnings, holding-period, stress, weakness, members-only and model tests, sabotage drill); not used by the live run |
| `tests/` | Unit tests: paper-endpoint safety, order logic, purge/embargo leakage checks, holdout metrics |
| `production_trading_daemon.py` | Live feature building, scoring and portfolio construction |
| `execution_engine.py` | Alpaca paper API client with the paper-only safety check |
| `run_once.py` | Single-cycle entry point used by the automation |
| `main.py` | Local looping entry point (not used by the automation) |
| `.github/workflows/daily-trading.yml` | Weekday schedule |
| `logs/` | Rebalance state and per-cycle records, committed by the workflow |
| `models/`, `data/universe.txt` | The deployed model and ticker list |

**Not part of the validated pipeline or the automated run** (nothing in the
live path imports them): `Implementation.py` (an earlier classifier that was
superseded), `deep_temporal_attention_network.py`, `finbert_nlp_stream.py`,
`risk_engine.py`, `diagnose.py`. `portfolio_exporter.py` is only used by
`main.py`. The transformer and FinBERT files also need `torch`,
`transformers` and `edgartools`, which are not in `requirements.txt`.

## Reproducing the research

Large data files (`data/*.parquet`) are gitignored and regenerated locally.
The workflow uses Python 3.11.

```
pip install -r requirements.txt
python Pipeline.py            # download prices
python patch_add_spy.py       # add the SPY benchmark
python features.py
python train_model.py
python evaluate.py
python extract_universe.py
```

`lightgbm` and `scikit-learn` are pinned in `requirements.txt`; the saved
model may fail to load under other versions.

Run the unit tests (no network or API keys needed):

```
python -m unittest discover -s tests -v
```

The research scripts need the data files above:

```
python research/fetch_sectors.py
python research/neutral_research.py
python research/simple_baselines.py
python research/cost_longonly.py
python research/edgar_coverage.py     # asks for a contact email, required by the SEC
python research/fundamentals_test.py  # needs the SEC data from the line above
python research/earnings_test.py      # needs both lines above
python research/holding_period.py
python research/sharpe_check.py       # downloads US Treasury rates
python research/trade_delay.py
python research/luck_range.py
python research/live_check.py       # downloads the latest log and prices
python research/stress_test.py
python research/weakness_tests.py
python research/members_only.py     # needs research/sp500_join_dates.csv
python research/model_checks.py     # about 15 minutes
python research/sabotage_drill.py   # live code on made-up prices, no orders
python research/shadow_forward.py     # reads the latest log from GitHub
```

The untouched-holdout check downloads about three years of prices. It has
already been run once (results above) and refuses to run again without
`--force`. Do not override that: the holdout is used up.

```
python holdout_eval.py
```

## Running the live system

Set these as environment variables locally, or as repository secrets on
GitHub:

```
ALPACA_API_KEY
ALPACA_SECRET_KEY
APCA_API_BASE_URL=https://paper-api.alpaca.markets
```

`run_once.py` runs one cycle. The workflow triggers it Monday to Friday at
14:00 UTC (GitHub often starts runs hours late). Each run checks how many
trading days have passed since the last rebalance (stored in
`logs/rebalance_state.json`) and only trades once 10 have passed. Every
rebalance is appended to `logs/rebalance_cycles.jsonl`, and the workflow
commits the logs back to the repository. If more than 15% of the universe
fails to download, the cycle refuses to trade.

Each stock is sized at 1% of equity (`MAX_POSITION_PCT`, default 0.01), so
the book is about 50% long and 50% short by value. That is not the same as
market-neutral: the holdout shows a beta of about 0.78 to SPY. SPY is used as the beta benchmark but is
never traded. At each rebalance, any held position that is not in the target
portfolio is also closed.

Safety checks: the endpoint must be exactly `https://paper-api.alpaca.markets`
(the engine refuses to start otherwise), position size is capped at 5% of
equity, a rebalance that would send more than 400 orders or trade more than
5x equity is refused before any order is sent, and stocks that already have
an open order are skipped.

## Bugs found and fixed

- **Fundamentals silently empty.** The value and quality features had 0%
  real data across the whole history because of a field-matching failure
  against the data source. I dropped them instead of keeping a broken feature.
- **Inflated statistical significance.** A regression on every stock-day
  instead of one return per 10-day period gave t = 7.46 next to R-squared of
  0.0009, which is impossible. Fixed to use independent periods.
- **Backtest compounding overlapping windows.** Daily sampling of 10-day
  returns produced a -79% drawdown next to an 11% volatility. Fixed by
  sampling every 10th trading day.
- **Unbounded leverage in beta-neutral sizing.** Dividing by near-zero betas
  produced a -6000% drawdown. Fixed with a beta floor and a leverage cap.
- **Missing benchmark.** SPY was not in the universe, so rolling beta was NaN
  for every row and the training set was empty.
- **Live and research features out of sync.** The live code first used 7
  different features on 10 tickers while the model expected 9 features ranked
  across about 500. It now imports the feature functions from `features.py`.
- **One rejected order crashed the whole cycle.** A stock that could not be
  shorted aborted all remaining orders. Each order is now handled
  independently and failures are logged.

## Limitations

- **Survivorship bias.** The backtest uses today's S&P 500 list, not
  point-in-time membership, so past performance is flattered. Counting only
  members at the time (test 9) cut the long/short Sharpe from 0.55 to 0.21, and
  companies that left the index are still mostly missing.
- **Weak data guards in the live bot.** It trades on stale or partial price data
  (test 11).
- **Price-only features.** The live model uses no fundamentals, news or
  alternative data. Four SEC ratios were tested and did not clearly help.
- **Weak short leg.** Bottom-decile stocks are not reliably worse than
  average.
- **Regime dependence.** The signal has negative years.
- **Out-of-sample reuse.** The original out-of-sample period was inspected many
  times while debugging. A separate holdout (Jan 2025 to Jul 2026) was then used
  once and is now spent, so new ideas can only be judged on future paper
  trading.
- **Market exposure.** At 1% sizing the book still has a beta of about 0.78 to
  SPY on the holdout (roughly double that at the old 2% sizing), so most of its
  raw return comes from the market, not from the ranking.
- **Live sizing changed.** Until the 2026-12-11 rebalance, live positions were
  2% each (100% long, 100% short), about twice the backtest's size. From then
  on they match the backtest (1% each), so the live record is not directly
  comparable before and after.
- **Factor tilt.** The long and short baskets are concentrated in particular
  styles and sectors, so the book is not market-neutral in factor terms.
- **High-priced stocks.** With 1% positions and whole shares only, a few stocks
  priced above about 1% of equity round to zero shares and are skipped.
- **Unscored holdings are closed.** A held stock that is missing from a day's
  scored universe (for example after a data failure) is closed at that
  rebalance, and re-opened later if it ranks again.
- **Paper fills.** Paper trading does not capture real slippage, borrow costs
  or market impact. The backtest assumes a flat 10 bps per trade.
- **Unfinished prices in live runs.** Runs during US market hours use the price
  at that moment as the day's close (about one pick in twelve differs).
- **Trade timing.** The backtest buys at the closing price the model reads.
  Buying at the next day's open or close barely changed the result, but
  borrow fees and market impact are still not modeled.
- **A misleading feature name.** `mom_1m_reversal` is the last month's return,
  not a reversal measure. The name is kept because the live code uses it.

## Change log

- **Before the 2026-12-11 rebalance:** position size cut from 2% to 1% per
  stock to match the backtest; SPY is still used for beta and ranking but is
  no longer traded; `BRK-B` and `BF-B` are sent to Alpaca as `BRK.B` and
  `BF.B`; and positions that are not in the target portfolio are now closed
  (I first thought a WBD short had been left open after it dropped out of the
  data; I later checked the Alpaca account and no WBD position existed, so
  this is protection for the future, not a fix for something that happened).
- **Safety hardening (a second update before the same rebalance):** the paper
  check now compares the exact hostname, where before a live-host URL that
  merely contained the paper hostname as text would have passed. Added the
  position-size cap, the order-count and trade-value limits, skipping of
  stocks with open orders, unit tests, and `holdout_eval.py`.
- **2026-12:** documentation and offline research only: added the
  untouched-holdout results, corrected the WBD note, added `live_report.py` and
  the `research/` scripts with their results, including the cost and long-only
  test, and the SEC fundamentals, earnings-improvement and 20-day holding tests
  (all three failed). No trading code changed.
- **2026-08 to 2026-11:** initial deployment, version pinning, and handling
  of rejected orders (see the bugs section).

## Possible next steps

- Sector- and beta-neutral ranking, tested as a separate v2 before any change
  to the live model
- Fix the live bot's data guards: refuse stale or partial data, use only
  finished daily prices
- Full point-in-time universe including companies that left the index (needs
  paid or hand-built data)
- Compare the model with a plain volatility rule on forward data
- Options for the market exposure (beta about 0.78): leave it and document it,
  a beta hedge, or a long-only variant, each tested first on a separate paper
  account and never directly on the live one
- Judge every new idea on forward paper trading only, since the holdout is used

## License

MIT. See [LICENSE](LICENSE).

Index join dates in `research/sp500_join_dates.csv` come from
[datasets/s-and-p-500-companies](https://github.com/datasets/s-and-p-500-companies),
compiled from Wikipedia, under CC BY-SA 4.0.
