# Responsible for data preparation: turns OHLCV history into normalised sequences and back.
# The network learns the change from one day to the next, not the price itself: prices drift
# out of the range a model was trained on, daily changes do not.

from __future__ import annotations

from typing import Dict, NamedTuple

import numpy as np
import pandas as pd

from data.indicators import ensure_indicators

_FEATURE_COLS = [
    "open", "high", "low", "close", "volume",
    "sma_20", "rsi", "volume_ratio", "volatility",
    "macd", "macd_signal", "momentum",
]
_OUTPUT_COLS = _FEATURE_COLS[:5]


# One row per day that can be forecast.
class Sequences(NamedTuple):
    X:      np.ndarray   # the normalised days before it, flattened day by day
    y:      np.ndarray   # its normalised change of open, high, low, close, volume
    last:   np.ndarray   # values of the day before
    actual: np.ndarray   # its own values


# Stateless helper, also used for inference.
class ModelTrainer:

    # Feature rows of df without gaps.
    def features(self, df: pd.DataFrame, lookback_window: int) -> pd.DataFrame:
        return ensure_indicators(df, lookback_window)[_FEATURE_COLS].dropna()

    # Mean and spread per feature, and spread of the daily changes, from the given rows only.
    def fit_scaler(self, features: pd.DataFrame) -> Dict:
        changes = self._changes(features.to_numpy(float)[:, :5])
        return {
            **{
                col: {"mean": float(features[col].mean()), "std": float(features[col].std(ddof=0)) + 1e-8}
                for col in _FEATURE_COLS
            },
            "change": {col: float(changes[:, i].std()) + 1e-8 for i, col in enumerate(_OUTPUT_COLS)},
        }

    def sequences(self, features: pd.DataFrame, scaler_params: Dict, lookback_window: int) -> Sequences:
        normalised = self._normalise_with_params(features, scaler_params)
        values     = features.to_numpy(float)[:, :5]
        days       = range(lookback_window, len(features))
        return Sequences(
            X      = np.array([normalised[i - lookback_window : i].ravel() for i in days]),
            y      = self._changes(values)[lookback_window - 1:] / self._change_scale(scaler_params),
            last   = values[lookback_window - 1 : -1],
            actual = values[lookback_window:],
        )

    # Turn network output into open, high, low, close and volume, given the day before.
    def denormalize(self, output: np.ndarray, scaler_params: Dict, last: np.ndarray) -> np.ndarray:
        return last * (1 + output * self._change_scale(scaler_params))

    # ------------------------------------------------------------------ #
    # Private helpers                                                    #
    # ------------------------------------------------------------------ #

    # Relative change from each row to the next.
    @staticmethod
    def _changes(values: np.ndarray) -> np.ndarray:
        return values[1:] / np.maximum(values[:-1], 1e-8) - 1 if len(values) > 1 else values[1:]

    @staticmethod
    def _change_scale(scaler_params: Dict) -> np.ndarray:
        return np.array([scaler_params["change"][col] for col in _OUTPUT_COLS])

    @staticmethod
    def _normalise_with_params(features: pd.DataFrame, scaler_params: Dict) -> np.ndarray:
        mean = np.array([scaler_params[col]["mean"] for col in _FEATURE_COLS])
        std  = np.array([scaler_params[col]["std"]  for col in _FEATURE_COLS])
        return (features[_FEATURE_COLS].to_numpy(float) - mean) / std
