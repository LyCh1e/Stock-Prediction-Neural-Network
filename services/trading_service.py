# Orchestrates data fetching, training, and prediction for one symbol.
# Coordinates the data/ML layers; no persistence, no registry management.

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import pandas as pd

from core.interfaces import IDataFetcher
from ml.network import NeuralNetwork
from ml.predictor import StockPredictor
from ml.trainer import ModelTrainer
from strategies.mix import blend, current_score


# Coordinates data fetching, training, prediction, and adaptive updates for a symbol.
class StockTradingService:

    def __init__(
        self,
        fetcher: IDataFetcher,
        trainer: ModelTrainer,
        predictor: StockPredictor,
        lookback_window: int = 10,
    ) -> None:
        self._fetcher        = fetcher
        self._trainer        = trainer
        self._predictor      = predictor
        self.lookback_window = max(3, lookback_window)

    # ------------------------------------------------------------------ #
    # Public interface                                                   #
    # ------------------------------------------------------------------ #

    # Fetch OHLCV data, build sequences, run training, and return (data_points, raw_df, scaler_params).
    def train(
        self,
        symbol: str,
        network: NeuralNetwork,
        epochs: int = 200,
        lookback_window: Optional[int] = None,
    ) -> Tuple[int, pd.DataFrame, Dict]:
        lookback   = lookback_window if lookback_window is not None else self.lookback_window
        end_date   = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
        df         = self._fetcher.fetch_stock_data(symbol, start_date, end_date)

        X, y, scaler_params = self._trainer.prepare_data(df, lookback)
        self._trainer.train(network, X, y, epochs=epochs)

        return len(df), df, scaler_params

    # Fetch fresh sentiment and run the predictor to produce a next-day prediction result dict.
    # With a price history and a strategy mix, the strategies are blended into the forecast.
    def predict(
        self,
        symbol: str,
        df: pd.DataFrame,
        network: NeuralNetwork,
        scaler_params: Dict,
        include_scenarios: bool = True,
        lookback_window: Optional[int] = None,
        history: Optional[pd.DataFrame] = None,
        mix: Optional[Dict] = None,
    ) -> Dict:
        lookback  = lookback_window if lookback_window is not None else self.lookback_window
        sentiment = self._fetcher.get_market_sentiment(symbol)
        result    = self._predictor.predict_next_day(
            symbol, df, network, scaler_params, sentiment,
            lookback, include_scenarios,
        )
        if include_scenarios:
            result["network_close"] = result["scenarios"]["average_case"]["close"]
            score = None if history is None else current_score(history, mix)
            if score is not None:
                result = blend(result, history, mix, score)
            result["recommendation"] = self._fetcher.get_trading_recommendation(symbol, result)
        return result

    # Fetch recent data and do one incremental learning step to keep the model current.
    def adaptive_update(
        self,
        symbol: str,
        network: NeuralNetwork,
        scaler_params: Dict,
        lookback_window: Optional[int] = None,
    ) -> None:
        lookback   = lookback_window if lookback_window is not None else self.lookback_window
        end_date   = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=max(30, lookback * 3))).strftime("%Y-%m-%d")
        df         = self._fetcher.fetch_stock_data(symbol, start_date, end_date)

        X_recent, y_recent = self._trainer.recent_sequences(
            df, lookback, scaler_params, n=3
        )
        if len(X_recent) > 0:
            network.incremental_update(X_recent, y_recent)

    # Fetch the full daily price history, which the long-term strategies need.
    def fetch_history(self, symbol: str) -> pd.DataFrame:
        end_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        return self._fetcher.fetch_stock_data(symbol, "1980-01-01", end_date)

    # Fetch the last `days` of OHLCV data for symbol from the configured fetcher.
    def fetch_data(self, symbol: str, days: int = 180) -> pd.DataFrame:
        end_date   = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        return self._fetcher.fetch_stock_data(symbol, start_date, end_date)
