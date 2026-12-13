# Forward test rules

Written on 13 December 2026, before any of the results. Past-data tests have been
repeated too often to prove anything, so new evidence has to come from new data.

**What is tracked** (`research/shadow_forward.py`), from the bot's rebalance of
11 December 2026 onwards. It uses the scores and prices the bot logs, places no
orders and changes nothing in the live system.

| Version | Meaning |
|---|---|
| Long/short | The live method: 50% in the top decile, 50% short the bottom decile |
| Long only | 100% in the top decile |
| 20-day | The long/short book, rebalanced every second time only |

| Risk-sized (added 13 December 2026, counts from 25 December 2026) | Same long/short stocks, but money in proportion to 1 / each stock's daily volatility over the previous 60 trading days; each side still 50% |

All use a 10 basis point cost on whatever is traded.

**When it is judged.** Not before 24 completed 10-day periods (about one year).
Results seen earlier change nothing.

**What counts as promising** (t-statistic of 2.5 or more in each case):

- Long only: return beyond what its link to "all stocks, equal amounts" explains.
- Long/short: return beyond what its link to the same benchmark explains.
- Risk-sized: return beyond what its link to the plain long/short explains, over
  24 periods from its own start date.
- 20-day: higher return than the 10-day version over the same 12 blocks.

"Promising" is not proof, and is never by itself a reason to use real money.

**Limits.** These are calculated returns, not real fills. Short-borrow fees are
not included. A stock split between rebalances would distort a result, so the
script warns about very large moves. The version rules will not be changed; any
new idea is added as a new row with its own start date.
