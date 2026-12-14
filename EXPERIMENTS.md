# Experiment log

Every idea tested on this project, including the ones that failed. Details are in
the [README](README.md). All past-data results carry survivorship bias, and the
2017 to 2024 period has been reused many times, so none of them is proof.

| # | Question | Pass rule set before the run? | Result | Decision |
|---|---|---|---|---|
| H | Does the frozen model work on unseen data (2025 to July 2026)? Run once | No pass mark | IC 0.027 (t = 0.89), alpha t = 0.30 | Not significant. Holdout is used up |
| 1 | Does a sector- or beta-neutral book help? | No pass mark | Sharpe 0.65 falls to between -0.24 and 0.42 | Not adopted |
| 2 | Does the model beat simple rules? | Rule directions fixed, no pass mark | Only positive Sharpe, but alpha t = 0.60 | No clear evidence of skill |
| 3 | Do trading costs matter, and is long-only better? | No pass mark | Sharpe 0.27 at 30 bps; long-only beta 1.54, alpha t = 1.15 | Live system unchanged |
| 4a | Is SEC data complete enough to use? | Yes | Three of four figures passed; revenue did not | Revenue left out |
| 4 | Do four company-financial ratios help? | Yes | IC 0.0130 to 0.0142 (t = 0.44) | **Failed** |
| 5 | Does earnings improvement help? | Yes | IC 0.0130 to 0.0129 (t = -0.25) | **Failed** |
| 6 | Is holding 20 days better than 10? | Yes | Sharpe 0.55 to 0.65, median t = 1.15 | **Failed** |

Tests 1 to 6 are scripts in `research/`. H is `holdout_eval.py`.

## Reality checks

These test the reported numbers, not new ideas, so they have no pass rule.

| Check | Result |
|---|---|
| Buy at the next day's open or close instead of the signal close | Sharpe 0.56 becomes 0.54 or 0.56 |
| Reshuffle the past periods 5,000 times (long/short) | 95% range for Sharpe -0.14 to 1.31; higher than SPY in 21% of reshuffles |
| Rebuild past live rebalances from finished closing prices | Picks match 98 to 99% when the market was shut, 90 to 92% when open |

The more ideas are tried on the same data, the more likely one looks good by
luck. New ideas should be judged mainly on live paper results from now on.
