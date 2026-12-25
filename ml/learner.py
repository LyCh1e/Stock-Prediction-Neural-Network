# Keeps training one stock's network until its forecasts are within a target error, or until
# more training no longer helps.
#
# The latest days are never trained on. The older half of them decides which weights to keep
# and when progress has ended; the newer half only measures how far off the network is.

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from ml.network import NeuralNetwork
from ml.trainer import ModelTrainer, Sequences

# About three years: enough daily changes to learn from without reaching back too far.
HISTORY_DAYS = 750
HOLDOUT_DAYS = 20
CHECK_EVERY  = 20
# One round ends here even if it is still improving; the next update carries on.
MAX_EPOCHS   = 5000

IMPROVING, REACHED, LEVELLED_OFF = "improving", "reached", "levelled_off"


class Learner:

    def __init__(self, lookback_window: int, hidden_sizes: Sequence[int] = (30,)) -> None:
        self.lookback = lookback_window
        # Best weights so far. An untrained network forecasts no change, so training only
        # moves away from that if it helps.
        self.network  = NeuralNetwork(lookback_window * 12, hidden_sizes)
        self.scaler_params: Dict = {}
        self.error:     Optional[float] = None   # average miss on the measuring days, a fraction
        self.no_change: Optional[float] = None   # the same for assuming today's price
        self.state      = IMPROVING
        self._trainer   = ModelTrainer()
        self._day       = None                   # last day of the data in use

    # Continue from saved weights. Returns False if they are missing or do not fit.
    def resume(self, repository, symbol: str) -> bool:
        return repository.restore_weights(symbol, self.network) is not None

    # Train until the target is reached or `patience` epochs in a row brought no improvement.
    # A new trading day starts the search again. `target` is a fraction.
    def learn(self, df: pd.DataFrame, patience: int, target: float) -> None:
        if df.index[-1] != self._day:
            self._load(df)
        self._update_state(target, patience)
        for _ in range(0, MAX_EPOCHS, CHECK_EVERY):
            if self.state != IMPROVING:
                break
            for _ in range(CHECK_EVERY):
                self._current.train_step(self._train.X, self._train.y)
            self._stale += CHECK_EVERY
            miss = self._miss(self._current, self._select)
            if miss < self._best - 1e-6:
                self._best, self._stale = miss, 0
                self.network = self._current.copy()
                self.error   = self._miss(self.network, self._measure)
            self._update_state(target, patience)

    # ------------------------------------------------------------------ #
    # Private helpers                                                    #
    # ------------------------------------------------------------------ #

    def _load(self, df: pd.DataFrame) -> None:
        features = self._trainer.features(df, self.lookback).iloc[-HISTORY_DAYS:]
        days     = len(features) - self.lookback
        holdout  = min(HOLDOUT_DAYS, days // 5)
        if holdout < 3:
            raise ValueError(
                f"Insufficient data. Need at least {self.lookback + 15} days, got {len(features)}"
            )
        self.scaler_params = self._trainer.fit_scaler(features.iloc[: -2 * holdout])
        data = self._trainer.sequences(features, self.scaler_params, self.lookback)
        part = lambda start, stop: Sequences(*(values[start:stop] for values in data))
        self._train   = part(None, -2 * holdout)
        self._select  = part(-2 * holdout, -holdout)
        self._measure = part(-holdout, None)

        self._current = self.network.copy()
        self._best    = self._miss(self.network, self._select)
        self._stale   = 0
        self.error    = self._miss(self.network, self._measure)
        self.no_change = float(np.mean(np.abs(self._measure.last[:, 3] / self._measure.actual[:, 3] - 1)))
        self._day     = df.index[-1]

    # Average distance between forecast and actual close, as a fraction of the close.
    def _miss(self, network: NeuralNetwork, data: Sequences) -> float:
        close  = self._trainer.denormalize(network.predict(data.X), self.scaler_params, data.last)[:, 3]
        actual = data.actual[:, 3]
        miss   = float(np.mean(np.abs(close / actual - 1)))
        return miss if np.isfinite(miss) else float("inf")

    def _update_state(self, target: float, patience: int) -> None:
        if max(self._best, self.error) <= target:
            self.state = REACHED
        elif self._stale >= patience:
            self.state = LEVELLED_OFF
        else:
            self.state = IMPROVING
