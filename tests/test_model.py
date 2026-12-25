# Regression tests for the data and model layers. No network access needed.
# Run from the project root: python -m unittest discover tests

import os
import sys
import threading
import types
import unittest
from collections import defaultdict
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import worker
from data.fetcher import YahooFinanceFetcher
from data.indicators import TechnicalIndicators
from ml.predictor import StockPredictor
from ml.trainer import _FEATURE_COLS, ModelTrainer
from services.trading_service import StockTradingService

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
        df = price_frame(100)
        trainer = ModelTrainer()
        X, _, scaler = trainer.prepare_data(df, LOOKBACK)
        # The last training window ends one day before the last row.
        features = df[_FEATURE_COLS].dropna().iloc[:-1]
        built = StockPredictor(trainer)._build_input(features, scaler, LOOKBACK)
        np.testing.assert_allclose(built, X[-1:])


class ResumeTraining(unittest.TestCase):

    def test_resumed_model_uses_the_scaler_it_was_retrained_with(self):
        trainer = ModelTrainer()
        _, _, old_scaler = trainer.prepare_data(price_frame(100), LOOKBACK)
        fetcher = mock.Mock()
        fetcher.fetch_stock_data.return_value = price_frame(300)
        _, _, new_scaler = trainer.prepare_data(price_frame(300), LOOKBACK)

        backend = worker.Backend.__new__(worker.Backend)
        backend._channel      = mock.Mock()
        backend._service      = StockTradingService(fetcher, trainer, StockPredictor(trainer))
        backend._models       = mock.Mock(**{"restore_weights.return_value": old_scaler})
        backend._history      = mock.Mock(**{"load.return_value": []})
        backend._exporter     = mock.Mock()
        backend._symbol_locks = defaultdict(threading.Lock)
        backend.excel_lock    = threading.Lock()
        with mock.patch.object(backend, "_predict_and_save", return_value={}) as save:
            backend.train({"symbol": "TEST", "lookback": LOOKBACK, "epochs": 20})
        self.assertEqual(save.call_args.args[1].scaler_params, new_scaler)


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
