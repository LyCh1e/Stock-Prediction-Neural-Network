# Possible improvements

The goal is an average error of ±0.5% on days the network has not seen. It is not reached with the current data. This document shows where things stand and what could be tried, most promising first. How the network works is described in [neural-network.md](neural-network.md).

## Where things stand

Measured on 1,800 past forecasts: six stocks, 300 trading days each, trained only on the days before.

| Forecast | Average error | Within 0.5% | Within 1% | Direction right |
|---|---|---|---|---|
| Assuming no change | 1.48% | 28% | 48% | |
| Neural network | 1.51% | 26% | 48% | 53% |
| Default 50% strategy mix | 1.50% | 28% | 48% | 50% |
| Strategies alone | 1.55% | 27% | 48% | 49% |

None of the 90 training runs behind this got its error down to 0.5%.

| Stock | Network | Assuming no change |
|---|---|---|
| SPY | 0.70% | 0.70% |
| AAPL | 1.14% | 1.11% |
| MSFT | 1.46% | 1.46% |
| AMZN | 1.59% | 1.58% |
| META | 2.01% | 1.86% |
| NVDA | 2.15% | 2.16% |

## The bottleneck

The error is about as large as the stock's normal daily move, so the network finds almost nothing in past prices that says where the next close will be. It is not the size of the network: up to 256 nodes and up to 4 layers gave 1.57% to 1.59% on unseen days, against 1.57% for 30 nodes. Left to train longer, the larger ones remembered old days better (1.0% error) but did worse on new days (1.9%).

What did help so far was learning daily changes instead of prices, and three years of data instead of six months. The previous network was off by 3.7% in an earlier test.

## What to try

The ideas below have not been tested here. The expected effect is a judgement, not a measurement.

| # | Idea | Why it could help | Effort |
|---|---|---|---|
| 1 | Forecast later in the day, from prices during the session | Less time is left for the price to move. This is the most realistic way to a smaller error, but it is an easier question: the close of the same day | Medium; needs intraday prices |
| 2 | Add information that is not in the stock's own prices: index futures, the VIX, interest rates, other stocks in the sector | Much of a stock's move follows the market | Medium |
| 3 | Add known events: earnings dates, central bank meetings | The largest misses often fall on such days. The dates tell the network when to expect a large move, though not its direction | Medium; earnings dates need a source |
| 4 | Train one network on many stocks together | Far more examples than about 700 days of one stock, so less memorising | Medium |
| 5 | Forecast a likely range instead of a single price, for example with quantile loss | Daily volatility is easier to forecast than direction. The range would say honestly how far off the price may be | Small |
| 6 | Average several networks with different starting weights | Evens out chance differences between training runs | Small |
| 7 | Dropout or weight decay | Reduces memorising, mainly for larger networks | Small |
| 8 | News and social media sentiment | Could explain sudden moves, but the news is often in the price already | Large; needs a paid source |
| 9 | Networks made for sequences (LSTM, transformer) | They treat the days as a series. Without better data they are likely to hit the same limit | Large |

## How to judge a change

1. Compare it with "assuming no change" on the same days. A lower error than 1.48% is the first real step.
2. Test only on days the network did not learn from, over several periods and stocks.
3. Decide on one test before running it. After many attempts, one looks good by chance.
4. Be suspicious of a sudden large gain: it usually means that information from the future has slipped into the input.

An average error of 0.5% for the next day's close would be far better than any result in this project so far. SPY, the calmest of the six, moves 0.7% on an average day.
