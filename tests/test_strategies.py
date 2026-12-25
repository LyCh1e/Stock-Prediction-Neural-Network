# Tests for the trading strategies and how they are combined. No network access needed.

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strategies.catalog import STRATEGIES
from strategies.mix import blend, combine, current_score, default_mix, evaluate, signals, track_record

BY_ID = {s.id: s for s in STRATEGIES}


def bars(close, spread=1.0) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close + spread, "low": close - spread, "close": close, "volume": 1000},
        index=pd.bdate_range("2020-01-01", periods=len(close)),
    )


def random_bars(rows=700) -> pd.DataFrame:
    rng   = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, rows)))
    df = bars(close)
    df["high"] = close * (1 + rng.uniform(0, 0.02, rows))
    df["low"]  = close * (1 - rng.uniform(0, 0.02, rows))
    df["volume"] = rng.integers(1000, 5000, rows)
    return df


def run(strategy_id, df, **params):
    s = BY_ID[strategy_id]
    return s.signal(df, {**{p.id: p.default for p in s.params}, **params})


def only(*ids, **mix):
    result = default_mix()
    for key, entry in result["strategies"].items():
        entry["enabled"] = key in ids
    return {**result, **mix}


class Signals(unittest.TestCase):

    def test_no_strategy_looks_ahead(self):
        df = random_bars()
        full = signals(df, default_mix())
        for cut in (450, 523, 611):
            early = signals(df.iloc[:cut], default_mix())
            # The weekly rule treats a cut-off week as unfinished, so compare up to the last Friday.
            for name in full:
                rows = early.index if name != "all_time_high" else early.index[:-5]
                pd.testing.assert_series_equal(early[name][rows], full[name][rows])

    def test_every_strategy_gives_signals_within_range(self):
        table = signals(random_bars(2500), default_mix())
        for name in table:
            values = set(table[name].dropna().unique())
            self.assertTrue(values <= {-1.0, 0.0, 1.0}, name)
            self.assertTrue(values - {0.0}, f"{name} never gave a signal")

    def test_trend_strategies_follow_a_trend(self):
        rising, falling = bars(np.linspace(100, 300, 400)), bars(np.linspace(300, 100, 400))
        for name in ("long_trend", "momentum", "donchian", "ema_cross"):
            with self.subTest(name):
                # The spread hides one-day breakouts of the channel, so make bars thin.
                self.assertEqual(run(name, rising.assign(high=rising.close, low=rising.close)).iloc[-1], 1)
                self.assertEqual(run(name, falling.assign(high=falling.close, low=falling.close)).iloc[-1], -1)

    def test_ibs(self):
        df = bars([100, 100, 100]).assign(high=[110, 110, 100], low=[99, 90, 100])
        self.assertEqual(list(run("ibs", df)), [1, 0, 0])   # near the low, middle, no range at all
        self.assertEqual(run("ibs", df.assign(low=[60, 60, 60], high=[101, 101, 101])).iloc[0], -1)

    def test_down_days_buys_a_dip_in_an_uptrend_until_the_bounce(self):
        close = list(np.linspace(100, 300, 250)) + [298, 296, 294, 293, 301]
        self.assertEqual(list(run("down_days", bars(close)).iloc[-5:]), [0, 0, 1, 1, 0])

    def test_dips_in_a_downtrend_are_not_bought(self):
        df = bars(np.linspace(300, 100, 400))
        for name in ("rsi2", "down_days"):
            self.assertEqual(run(name, df).fillna(0).abs().sum(), 0)

    def test_missing_history_is_not_a_signal(self):
        self.assertTrue(run("long_trend", bars([1] * 199)).isna().all())


class Combination(unittest.TestCase):

    def setUp(self):
        row = {s.id: 0.0 for s in STRATEGIES}
        self.table = pd.DataFrame([
            {**row, "ibs": 1.0, "momentum": 1.0},
            {**row, "ibs": 1.0, "momentum": -1.0},
            {**row, "ibs": 1.0},
            {**row, "ibs": 1.0, "momentum": np.nan},
            {**row, "ibs": np.nan, "momentum": np.nan},
        ])

    def test_average_counts_silence_as_zero_and_skips_missing_data(self):
        score = combine(self.table, only("ibs", "momentum"))
        np.testing.assert_allclose(score, [1, 0, 0.5, 1, np.nan])

    def test_weights(self):
        mix = only("ibs", "momentum")
        mix["strategies"]["ibs"]["weight"] = 3
        self.assertAlmostEqual(combine(self.table, mix).iloc[1], 0.5)

    def test_agreement_needs_every_opinion_to_match(self):
        score = combine(self.table, only("ibs", "momentum", rule="agreement"))
        np.testing.assert_allclose(score, [1, 0, 1, 1, np.nan])

    def test_nothing_enabled_or_no_influence_leaves_the_forecast_alone(self):
        df = random_bars(300)
        self.assertIsNone(current_score(df, only()))
        self.assertIsNone(current_score(df, only("ibs", influence=0)))
        self.assertIsNone(current_score(df, None))

    def test_parameters_are_limited_to_their_range(self):
        mix = only("long_trend")
        mix["strategies"]["long_trend"]["params"] = {"days": -5}
        self.assertEqual(signals(random_bars(300), mix)["long_trend"].isna().sum(), 49)

    def test_track_record(self):
        close = pd.Series([100, 110, 99, 99])           # next day: +10%, -10%, 0%
        record = track_record(pd.Series([1.0, -1.0, 0.0, 1.0]), close)
        self.assertEqual((record["days"], record["right"]), (2, 1.0))
        self.assertAlmostEqual(record["move"], 0.10)

    def test_evaluate_reports_every_strategy(self):
        report = evaluate(random_bars(), default_mix())
        self.assertEqual(set(report["readings"]), set(BY_ID))


class Blend(unittest.TestCase):

    def test_influence_moves_the_forecast_between_network_and_strategies(self):
        history = random_bars(300)
        price   = float(history.close.iloc[-1])
        case = lambda c: {"open": c, "high": c, "low": c, "close": c, "target_price": c, "profit_potential": 0}
        prediction = {
            "current_price": price,
            "prediction": {"open": 1, "high": 1, "low": 1, "close": price * 0.8, "uncertainty": 1,
                           "confidence_interval_95": {"lower": 1, "upper": 1}},
            "scenarios": {"best_case": case(price * 0.9), "average_case": case(price * 0.8),
                          "worst_case": case(price * 0.7),
                          "realistic_range": {k: 1 for k in ("lower_bound", "upper_bound", "expected",
                                                             "range_width", "range_pct")}},
        }
        close = lambda share: blend(prediction, history, only(influence=share), 0.0)["scenarios"]["average_case"]
        self.assertAlmostEqual(close(50)["close"], price * 0.9)
        self.assertAlmostEqual(close(50)["profit_potential"], -10)
        self.assertAlmostEqual(close(100)["close"], price)
        self.assertEqual(prediction["scenarios"]["average_case"]["close"], price * 0.8)  # not modified


if __name__ == "__main__":
    unittest.main()
