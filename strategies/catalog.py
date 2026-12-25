# The trading strategies a forecast can combine, taken from the Arcane-Index finance wiki.
# Each one turns daily OHLCV history into a signal per day: +1 buy, -1 sell, 0 no opinion,
# NaN not enough history. A signal only uses data up to and including its own day.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Param:
    id:      str
    label:   str
    default: float
    min:     float
    max:     float
    step:    float = 1.0


@dataclass(frozen=True)
class Strategy:
    id:       str
    name:     str
    kind:     str
    rule:     str        # what it does, in one line
    evidence: str        # what the wiki says about it
    source:   str        # wiki pages
    signal:   Callable[[pd.DataFrame, Dict[str, float]], pd.Series]
    params:   List[Param] = field(default_factory=list)
    enabled:  bool = False   # part of the default mix


# ---------------------------------------------------------------------- #
# Building blocks                                                        #
# ---------------------------------------------------------------------- #

def _sma(series: pd.Series, days: float) -> pd.Series:
    return series.rolling(int(days)).mean()


# Relative Strength Index with Wilder smoothing.
def _rsi(close: pd.Series, days: int) -> pd.Series:
    delta = close.diff()
    smooth = {"alpha": 1 / days, "adjust": False, "min_periods": days}
    gain = delta.clip(lower=0).ewm(**smooth).mean()
    loss = (-delta.clip(upper=0)).ewm(**smooth).mean()
    return (100 * gain / (gain + loss)).where(gain + loss > 0, 50.0).where(gain.notna())


# +1 where `buy`, -1 where `sell`, else 0; NaN until `ready` has a value.
def _state(buy: pd.Series, sell: pd.Series, ready: pd.Series) -> pd.Series:
    return (buy.astype(float) - sell.astype(float)).where(ready.notna())


# Hold a position from an entry until an exit or for `max_days`; returns 1 while held.
def _hold(enter: pd.Series, leave: pd.Series, ready: pd.Series, max_days: Optional[int] = None) -> pd.Series:
    held, age, out = False, 0, np.zeros(len(enter))
    for i, (e, x) in enumerate(zip(enter.to_numpy(bool), leave.to_numpy(bool))):
        age += 1
        if held and (x or (max_days is not None and age >= max_days)):
            held = False
        elif not held and e and not x:
            held, age = True, 0
        out[i] = held
    return pd.Series(out, index=enter.index).where(ready.notna())


# ---------------------------------------------------------------------- #
# Signals                                                                #
# ---------------------------------------------------------------------- #

def _long_trend(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    average = _sma(df["close"], p["days"])
    return _state(df["close"] > average, df["close"] < average, average)


def _momentum(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    change = df["close"].pct_change(int(p["days"]))
    return _state(change > 0, change < 0, change)


def _all_time_high(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    close, previous = df["close"], df["close"].shift(1)
    true_range = pd.concat(
        [df["high"] - df["low"], (df["high"] - previous).abs(), (df["low"] - previous).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(20).mean()

    # Highs count on a weekly closing basis. The latest week is only complete on a Friday.
    index = pd.DatetimeIndex(df.index)
    week  = pd.Series(index.to_period("W"), index=df.index)
    week_end = week != week.shift(-1)
    if len(week_end):
        week_end.iloc[-1] = index[-1].weekday() == 4
    weekly = close.where(week_end)
    enter  = weekly.notna() & (weekly > weekly.cummax().ffill().shift(1))

    held, peak, out = False, 0.0, np.zeros(len(df))
    for i, (c, a, e) in enumerate(zip(close.to_numpy(), atr.to_numpy(), enter.to_numpy(bool))):
        if held:
            peak = max(peak, c)
            held = not c < peak - p["stop"] * a
        elif e and not np.isnan(a):
            held, peak = True, c
        out[i] = held
    # A year of history before calling anything an all-time high.
    return pd.Series(out, index=df.index).where(close.shift(252).notna())


def _donchian(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    # Channels of the previous days: today's bar must not be part of the range it breaks.
    high = lambda days: df["high"].rolling(int(days)).max().shift(1)
    low  = lambda days: df["low"].rolling(int(days)).min().shift(1)
    close, ready = df["close"], high(max(p["entry"], p["exit"]))
    longs  = _hold(close > high(p["entry"]), close < low(p["exit"]),  ready)
    shorts = _hold(close < low(p["entry"]),  close > high(p["exit"]), ready)
    return longs - shorts


def _ema_cross(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    ema = lambda days: df["close"].ewm(span=int(days), adjust=False, min_periods=int(days)).mean()
    fast, slow = ema(p["fast"]), ema(p["slow"])
    return _state(fast > slow, fast < slow, slow)


def _ibs(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    span = df["high"] - df["low"]
    ibs  = ((df["close"] - df["low"]) / span.where(span > 0)).fillna(0.5)
    return _state(ibs < p["buy"], ibs > p["sell"], ibs)


def _rsi2(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    close, trend = df["close"], _sma(df["close"], p["trend"])
    dip = (close > trend) & (_rsi(close, 2) < p["buy"])
    return _hold(dip, close > _sma(close, p["exit"]), trend, max_days=10)


def _down_days(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    close, trend = df["close"], _sma(df["close"], p["trend"])
    falling = (close.diff() < 0).astype(int).rolling(int(p["down"])).sum() == int(p["down"])
    return _hold(falling & (close > trend), close > _sma(close, p["exit"]), trend, max_days=10)


def _bollinger(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    close  = df["close"]
    middle = _sma(close, p["days"])
    width  = p["width"] * close.rolling(int(p["days"])).std(ddof=0)
    return _state(close < middle - width, close > middle + width, middle)


def _bear_rsi(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    close, trend, rsi = df["close"], _sma(df["close"], p["trend"]), _rsi(df["close"], 2)
    return -_hold((close < trend) & (rsi > p["sell"]), rsi < p["cover"], trend, max_days=10)


def _money_flow(df: pd.DataFrame, p: Dict[str, float]) -> pd.Series:
    span   = df["high"] - df["low"]
    where  = ((2 * df["close"] - df["low"] - df["high"]) / span.where(span > 0)).fillna(0.0)
    volume = df["volume"].astype(float)
    total  = volume.rolling(int(p["days"])).sum()
    cmf    = (where * volume).rolling(int(p["days"])).sum() / total.where(total > 0)
    return _state(cmf > p["buffer"], cmf < -p["buffer"], cmf)


# ---------------------------------------------------------------------- #
# Catalog                                                                #
# ---------------------------------------------------------------------- #

_TREND_DAYS = Param("trend", "Trend days", 200, 50, 250, 10)
_EXIT_DAYS  = Param("exit", "Exit average", 5, 3, 20)

STRATEGIES: List[Strategy] = [
    Strategy(
        "long_trend", "Long-term trend", "Trend",
        "Buy above the long moving average, sell below it.",
        "S&P 500 days above the 200-day average earned 0.06% to 0.10%, days below it lost 0.07% to 0.20%, "
        "in every decade since the 1960s before costs. Mainly useful for reducing risk.",
        "moving-average-trading-evidence, faber-tactical-asset-allocation-10-month-sma",
        _long_trend, [Param("days", "Average days", 200, 50, 250, 10)], enabled=True,
    ),
    Strategy(
        "momentum", "12-month momentum", "Trend",
        "Buy if the price rose over the period, sell if it fell.",
        "Peer-reviewed: the past 12 months predicted the next month in all 58 futures markets tested. "
        "Tested on futures, not single stocks. Short periods have stopped working since 2008.",
        "moskowitz-ooi-pedersen-2012-time-series-momentum",
        _momentum, [Param("days", "Period days", 252, 20, 252)], enabled=True,
    ),
    Strategy(
        "all_time_high", "All-time high", "Trend",
        "Buy a weekly close at a new high, hold until it falls far from its peak.",
        "24,000 US stock trades: 49% won, with an average win 2.6 times the average loss. "
        "The wiki does not give the period of the average range (ATR); 20 days is used here.",
        "wilcox-crittenden-2005-trend-following-stocks",
        _all_time_high, [Param("stop", "Stop (ATR)", 10, 3, 15)],
    ),
    Strategy(
        "donchian", "Donchian breakout", "Trend",
        "Buy a break of the recent high, sell a break of the recent low, leave on the exit range.",
        "Very profitable in 1960s and 70s futures, about zero by 1982 to 1984. Typically wins 30 to 40% of trades.",
        "donchian-channels, irwin-brorsen-1985-donchian-system",
        _donchian, [Param("entry", "Entry days", 20, 10, 100), Param("exit", "Exit days", 10, 5, 50)],
    ),
    Strategy(
        "ema_cross", "9/20 EMA cross", "Trend",
        "Buy while the fast average is above the slow one, sell while below.",
        "The 9/20 pair is convention, with no direct test found. A crypto test of similar crosses only "
        "matched buy-and-hold, with smaller losses along the way.",
        "ema-9-20-200-roles, mroziewicz-slepaczuk-2026-ema-crossover",
        _ema_cross, [Param("fast", "Fast days", 9, 3, 19), Param("slow", "Slow days", 20, 20, 200)],
    ),
    Strategy(
        "ibs", "Internal bar strength", "Bounce",
        "Buy a close near the day's low, sell a close near its high.",
        "Index funds gained 0.35% on average the day after a reading under 0.2 and lost 0.13% after one "
        "over 0.8. Weaker after 2015 and sensitive to trading costs.",
        "pagonidis-2013-ibs-effect, ibs-es-futures-replication-2026",
        _ibs, [Param("buy", "Buy below", 0.2, 0.05, 0.45, 0.05), Param("sell", "Sell above", 0.8, 0.55, 0.95, 0.05)],
        enabled=True,
    ),
    Strategy(
        "rsi2", "RSI(2) pullback", "Bounce",
        "In an uptrend, buy a sharp dip and hold until the price is back above its short average.",
        "S&P 500, 2016 to 2026: 71% of 73 trades won, but it made 1.7% a year against 13.5% for "
        "buy-and-hold.",
        "rsi2-index-dip-buying-backtests-2026",
        _rsi2, [Param("buy", "RSI below", 5, 2, 20), _TREND_DAYS, _EXIT_DAYS],
    ),
    Strategy(
        "down_days", "Multiple days down", "Bounce",
        "In an uptrend, buy after several falling days in a row and hold until a bounce.",
        "75% of about 200 trades won on both S&P 500 and Nasdaq futures. Low confidence: the exact rules "
        "were behind a paywall, so three days and the exit used here are assumptions.",
        "connors-alvarez-2009-multiple-days-down-replication",
        _down_days, [Param("down", "Days down", 3, 2, 7), _TREND_DAYS, _EXIT_DAYS], enabled=True,
    ),
    Strategy(
        "bollinger", "Bollinger reversal", "Bounce",
        "Buy a close under the lower band, sell a close over the upper band.",
        "Trading against the bands did better than trading with them, but band rules did not beat "
        "buy-and-hold after costs.",
        "bollinger-bands, lento-gradojevic-wright-2007-bollinger-bands",
        _bollinger, [Param("days", "Band days", 20, 10, 50), Param("width", "Width (σ)", 2, 1, 3, 0.1)],
    ),
    Strategy(
        "bear_rsi", "Bear-market RSI", "Bounce",
        "In a downtrend, sell a sharp rally until it fades. Never buys.",
        "European index futures, 2000 to 2026: 59 to 60% of trades won, for 1.2 to 1.4% a year. Low "
        "confidence: the thresholds were behind a paywall, so the ones used here are assumptions.",
        "short-only-rsi-index-futures-2026",
        _bear_rsi, [Param("sell", "RSI above", 90, 70, 98), Param("cover", "Cover below", 30, 5, 50), _TREND_DAYS],
    ),
    Strategy(
        "money_flow", "Chaikin money flow", "Volume",
        "Buy when volume favours closes near the high, sell when it favours the low.",
        "Meant to confirm other signals rather than stand alone. There is little research on volume "
        "indicators, and results depend heavily on the settings.",
        "volume-indicators",
        _money_flow, [Param("days", "Period days", 20, 10, 60), Param("buffer", "Buffer", 0.05, 0, 0.3, 0.01)],
    ),
]
