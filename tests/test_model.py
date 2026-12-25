# Regression tests for the data and model layers. No network access needed.
# Run from the project root: python -m unittest discover tests

import json
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import worker
from data.fetcher import YahooFinanceFetcher
from data.indicators import TechnicalIndicators
from ml.learner import Learner
from ml.network import NeuralNetwork
from ml.predictor import StockPredictor
from ml.scenario_range import apply_range
from ml.trainer import _FEATURE_COLS, ModelTrainer
from storage.history_repository import CsvHistoryRepository
from storage.model_repository import JsonModelRepository

LOOKBACK = 10


def price_frame(start: float, rows: int = 90) -> pd.DataFrame:
    rng   = np.random.default_rng(1)
    close = start * np.exp(np.cumsum(rng.normal(0.001, 0.01, rows)))
    df = pd.DataFrame({
        "open": close * 0.99, "high": close * 1.01, "low": close * 0.98, "close": close,
        "volume": rng.integers(1_000_000, 2_000_000, rows),
    }, index=pd.bdate_range("2026-01-01", periods=rows, name="date"))
    return TechnicalIndicators.calculate(df, min_window=5)


class InputLayout(unittest.TestCase):

    def test_prediction_input_is_laid_out_like_training_input(self):
        trainer  = ModelTrainer()
        features = trainer.features(price_frame(100), LOOKBACK)
        scaler   = trainer.fit_scaler(features)
        X = trainer.sequences(features, scaler, LOOKBACK).X
        # The last training window ends one day before the last row.
        built = StockPredictor(trainer)._build_input(features.iloc[:-1], scaler, LOOKBACK)
        np.testing.assert_allclose(built, X[-1:])


class Network(unittest.TestCase):

    def test_gradients_match_the_loss_at_any_depth(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(6, 4)), rng.normal(size=(6, 5))
        for hidden in ((7,), (6, 5), (5, 4, 3)):
            network = NeuralNetwork(4, hidden)
            network.weights[-1] = rng.normal(size=network.weights[-1].shape)
            # With biases at zero, inactive nodes would sit exactly on the kink of the ReLU.
            network.biases = [rng.normal(size=b.shape) for b in network.biases]
            loss = lambda: np.sum((network.predict(X) - y) ** 2) / len(X)
            with mock.patch.object(network, "_adam") as adam:
                network.train_step(X, y)
            for parameter, gradient in zip(network._parameters(), adam.call_args.args[0]):
                old = parameter[0, 0]
                parameter[0, 0] = old + 1e-6; up = loss()
                parameter[0, 0] = old - 1e-6; down = loss()
                parameter[0, 0] = old
                self.assertAlmostEqual(gradient[0, 0], (up - down) / 2e-6, places=5)

    def test_saved_weights_are_restored_only_into_the_same_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "models.json")
            models, network = JsonModelRepository(path), NeuralNetwork(4, (6, 5))
            network.weights[-1] += 1
            models.save("TEST", network, {"scaler": 1})
            other = NeuralNetwork(4, (6, 5))
            X = np.ones((1, 4))
            self.assertEqual(models.restore_weights("TEST", other), {"scaler": 1})
            np.testing.assert_allclose(other.predict(X), network.predict(X))
            self.assertIsNone(models.restore_weights("TEST", NeuralNetwork(4, (6,))))
            # A file from before the network had adjustable layers.
            with open(path, "w") as fh:
                json.dump({"TEST": {"input_size": 4, "hidden_size": 6, "W1": [], "scaler_params": {}}}, fh)
            self.assertIsNone(models.restore_weights("TEST", other))


    def test_the_five_most_recent_versions_are_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "models.json")
            with open(path, "w") as fh:
                json.dump({"TEST": {"W1": []}, "OTHER": {"W1": []}}, fh)   # an older file
            models, network = JsonModelRepository(path), NeuralNetwork(4, (6,))
            for version in range(7):
                network.biases[-1][:] = version
                models.save("TEST", network, {"scaler": 1})
                models.save("TEST", network, {"scaler": 1})   # unchanged, so not another version
            with open(path) as fh:
                saved = json.load(fh)
            self.assertEqual([v["biases"][-1][0][0] for v in saved["TEST"]], [2, 3, 4, 5, 6])
            self.assertEqual(saved["OTHER"], {"W1": []})
            restored = NeuralNetwork(4, (6,))
            models.restore_weights("TEST", restored)
            self.assertEqual(restored.biases[-1][0, 0], 6)


class Learning(unittest.TestCase):

    def test_an_untrained_network_forecasts_no_change(self):
        learner = Learner(LOOKBACK)
        learner.learn(price_frame(100, 200), 20, target=1.0)
        self.assertEqual(learner.state, "reached")
        self.assertAlmostEqual(learner.error, learner.no_change)

    def test_training_stops_when_it_no_longer_helps(self):
        learner = Learner(LOOKBACK)
        learner.learn(price_frame(100, 200), 40, target=0.0)
        self.assertEqual(learner.state, "levelled_off")

    def test_learns_a_pattern_that_can_be_learned(self):
        # Prices go up 2% and down 2% in turn: far off without learning, easy with it.
        rows  = 400
        close = 100 * np.exp(np.cumsum(np.where(np.arange(rows) % 2, 0.02, -0.02)))
        df = pd.DataFrame({
            "open": close, "high": close, "low": close, "close": close, "volume": 1_000_000.0,
        }, index=pd.bdate_range("2024-01-01", periods=rows, name="date"))
        learner = Learner(LOOKBACK)
        learner.learn(TechnicalIndicators.calculate(df, min_window=5), 200, target=0.005)
        self.assertEqual(learner.state, "reached")
        self.assertGreater(learner.no_change, 0.015)
        self.assertLessEqual(learner.error, 0.005)

    def test_the_measuring_days_do_not_influence_the_weights(self):
        def trained(change_last_day):
            np.random.seed(0)
            df = price_frame(100, 200)[["open", "high", "low", "close", "volume"]]
            if change_last_day:
                df.loc[df.index[-1], ["open", "high", "low", "close"]] *= 1.05
            learner = Learner(LOOKBACK)
            learner.learn(TechnicalIndicators.calculate(df, min_window=5), 60, target=0.0)
            return learner
        a, b = trained(False), trained(True)
        np.testing.assert_array_equal(a.network.weights[0], b.network.weights[0])
        self.assertNotEqual(a.error, b.error)


class Range(unittest.TestCase):

    def test_best_and_worst_are_the_target_away_from_the_forecast(self):
        case = lambda: {"open": 99.0, "high": 102.0, "low": 98.0, "close": 100.0, "target_price": 100.0}
        prediction = {"current_price": 100.0,
                      "scenarios": {f"{n}_case": case() for n in ("best", "average", "worst")}}
        for width, best, worst in ((0.0, 100, 100), (0.01, 101, 99), (1.0, 200, 0)):
            result = apply_range(prediction, width)["scenarios"]
            self.assertAlmostEqual(result["best_case"]["close"], best)
            self.assertAlmostEqual(result["worst_case"]["close"], worst)
        self.assertEqual(prediction["scenarios"]["best_case"]["close"], 100.0)


class DataFiles(unittest.TestCase):

    def test_workbooks_are_moved_into_their_folder_without_overwriting(self):
        start = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                for name, text in (("stock_data.xlsx", "old"), ("prediction_score.xlsx", "old")):
                    with open(name, "w") as fh:
                        fh.write(text)
                os.mkdir("spreadsheets")
                with open("spreadsheets/prediction_score.xlsx", "w") as fh:
                    fh.write("new")
                states = {item["name"]: item["state"] for item in worker.ensure_files({})}
                self.assertEqual(states["spreadsheets/stock_data.xlsx"], "ok")
                self.assertEqual(states["spreadsheets/stock_predictions.xlsx"], "new")
                self.assertFalse(os.path.exists("stock_data.xlsx"))
                with open("spreadsheets/stock_data.xlsx") as fh:
                    self.assertEqual(fh.read(), "old")
                with open("spreadsheets/prediction_score.xlsx") as fh:
                    self.assertEqual(fh.read(), "new")
                self.assertTrue(os.path.exists("prediction_score.xlsx"))
            finally:
                os.chdir(start)


class History(unittest.TestCase):

    def test_only_the_five_most_recent_days_are_kept(self):
        def entry(day, hour=9):
            price = day + hour / 100
            return {"date": datetime(2026, 5, day, hour), "avg": price, "best": price, "worst": price}
        with tempfile.TemporaryDirectory() as folder:
            history = CsvHistoryRepository(os.path.join(folder, "history.csv"))
            history.save("OTHER", [entry(1)])
            history.save("TEST", [entry(8, 15), entry(8, 9)] + [entry(day) for day in range(1, 8)])
            kept = history.load("TEST")
            self.assertEqual([e["date"].day for e in kept], [4, 5, 6, 7, 8])
            self.assertEqual(kept[-1]["avg"], 8.15)
            self.assertEqual(len(pd.read_csv(history._filepath)), 6)   # the other symbol is untouched


class Indicators(unittest.TestCase):

    def test_no_feature_row_is_lost_to_gaps(self):
        df = price_frame(100)
        self.assertEqual(int(df[_FEATURE_COLS].isna().sum().sum()), 0)


class Fetcher(unittest.TestCase):

    def _fetcher(self, history) -> YahooFinanceFetcher:
        fetcher = YahooFinanceFetcher.__new__(YahooFinanceFetcher)
        fetcher._yf = types.SimpleNamespace(Ticker=lambda _: types.SimpleNamespace(history=history))
        return fetcher

    def test_failed_download_raises_instead_of_inventing_prices(self):
        def fail(**_):
            raise ConnectionError("offline")
        with self.assertRaisesRegex(RuntimeError, "TEST.*offline"):
            self._fetcher(fail).fetch_stock_data("TEST")

    def test_empty_download_raises(self):
        with self.assertRaisesRegex(RuntimeError, "TEST"):
            self._fetcher(lambda **_: pd.DataFrame()).fetch_stock_data("TEST")


if __name__ == "__main__":
    unittest.main()
