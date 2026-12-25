# Python side of the application: a long-lived worker process driven by the Rust app.
# Owns everything data- and network-related (Yahoo Finance, indicators, training, inference, data files).
# Scheduling, scoring, symbol tracking and the UI live in Rust (src/).
#
# Protocol: one JSON object per line.
#   stdin   {"id": 1, "method": "train", "params": {...}}
#   stdout  {"id": 1, "result": {...}}  or  {"id": 1, "error": "message"}
#           {"event": "log" | "status", "message": "..."}     (unsolicited)
#
# Only the standard library is imported at module level so that missing packages
# can be reported to the UI instead of crashing the worker on startup.

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List

_PACKAGES = ["numpy", "pandas", "requests", "yfinance", "openpyxl"]

_DATA_FILES = [
    ("prediction_score.xlsx",    "Score Data"),
    ("stock_data.xlsx",          "Sheet1"),
    ("stock_models_history.csv", None),
    ("stock_models.json",        None),
    ("stock_predictions.xlsx",   "Sheet1"),
]

_MAX_WORKERS = 8


# Writes protocol messages to the real stdout. Everything else that prints goes to stderr.
class Channel:

    def __init__(self, stream) -> None:
        self._stream = stream
        self._lock   = threading.Lock()

    def send(self, message: Dict) -> None:
        line = json.dumps(message, allow_nan=False)
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()

    def event(self, kind: str, message: str) -> None:
        self.send({"event": kind, "message": message})


# Live state of one trained symbol. `lookback` is the value the network was trained with,
# so editing a symbol's settings cannot desynchronise it from the weights.
@dataclass
class Session:
    network:       Any
    scaler_params: Dict
    lookback:      int
    raw_df:        Any
    prediction:    Dict


# ---------------------------------------------------------------------- #
# Startup checks (standard library only until packages are known good)   #
# ---------------------------------------------------------------------- #

def check_packages(_: Dict) -> List[Dict]:
    results = []
    for package in _PACKAGES:
        try:
            importlib.import_module(package)
            results.append({"name": package, "state": "ok"})
        except ImportError:
            results.append({"name": package, "state": "error"})
    return results


def ensure_files(_: Dict) -> List[Dict]:
    from openpyxl import Workbook

    results = []
    for path, sheet in _DATA_FILES:
        state = "ok"
        try:
            if not os.path.exists(path):
                state = "new"
                if path.endswith(".xlsx"):
                    workbook = Workbook()
                    workbook.active.title = sheet  # type: ignore[union-attr]
                    workbook.save(path)
                else:
                    with open(path, "w", encoding="utf-8") as fh:
                        fh.write("Symbol,Date,Avg,Best,Worst\n" if path.endswith(".csv") else "{}")
        except Exception:
            state = "error"
        results.append({"name": path, "state": state})
    return results


# ---------------------------------------------------------------------- #
# Data + network operations                                              #
# ---------------------------------------------------------------------- #

class Backend:

    def __init__(self, channel: Channel) -> None:
        from data.fetcher import YahooFinanceFetcher
        from ml.predictor import StockPredictor
        from ml.trainer import ModelTrainer
        from services.trading_service import StockTradingService
        from storage.excel_exporter import ExcelExporter
        from storage.history_repository import CsvHistoryRepository
        from storage.model_repository import JsonModelRepository

        trainer = ModelTrainer()
        self._channel  = channel
        self._service  = StockTradingService(YahooFinanceFetcher(), trainer, StockPredictor(trainer))
        self._models   = JsonModelRepository()
        self._history  = CsvHistoryRepository()
        self._exporter = ExcelExporter()

        self._sessions: Dict[str, Session] = {}
        self._histories: Dict[str, tuple] = {}   # symbol -> (day fetched, full price history)
        self._symbol_locks: Dict[str, threading.Lock] = defaultdict(threading.Lock)
        # Workbooks are updated read-modify-write, so every access is serialised here.
        self.excel_lock = threading.Lock()

    # Fetch data, train (or resume from saved weights), predict and persist.
    def train(self, params: Dict) -> Dict:
        from ml.network import NeuralNetwork

        symbol, lookback, epochs = params["symbol"], params["lookback"], params["epochs"]
        with self._symbol_locks[symbol]:
            network = NeuralNetwork(input_size=lookback * 12, hidden_size=30)
            # Only the weights are resumed. Training rescales to current prices, so predictions
            # must use the scaler it returns, not the one saved with the weights.
            if self._models.restore_weights(symbol, network) is not None:
                self._channel.event("status", f"Updating {symbol} (resumed from saved model)…")
                _, raw_df, scaler_params = self._service.train(
                    symbol, network, epochs=max(20, epochs // 5), lookback_window=lookback
                )
            else:
                self._channel.event("status", f"Training {symbol} from scratch…")
                _, raw_df, scaler_params = self._service.train(
                    symbol, network, epochs=epochs, lookback_window=lookback
                )

            result = self._predict_and_save(
                symbol, Session(network, scaler_params, lookback, raw_df, {}), params.get("strategies")
            )
            self._save_stock_data(symbol, raw_df)
            result["history"] = _history_to_json(self._history.load(symbol))
            return result

    # Fetch fresh data and predict with the current network.
    def predict(self, params: Dict) -> Dict:
        symbol = params["symbol"]
        with self._symbol_locks[symbol]:
            session = self._session(symbol)
            raw_df  = self._service.fetch_data(symbol)
            return self._predict_and_save(
                symbol, Session(session.network, session.scaler_params, session.lookback, raw_df, {}),
                params.get("strategies"),
            )

    # One incremental learning step, then predict.
    def update(self, params: Dict) -> Dict:
        symbol = params["symbol"]
        with self._symbol_locks[symbol]:
            session = self._session(symbol)
            self._service.adaptive_update(
                symbol, session.network, session.scaler_params, lookback_window=session.lookback
            )
            raw_df = self._service.fetch_data(symbol)
            return self._predict_and_save(
                symbol, Session(session.network, session.scaler_params, session.lookback, raw_df, {}),
                params.get("strategies"),
            )

    # Fetch fresh OHLCV data and save it to stock_data.xlsx.
    def refresh_data(self, params: Dict) -> Dict:
        symbol = params["symbol"]
        with self._symbol_locks[symbol]:
            session = self._session(symbol)
            session.raw_df = self._service.fetch_data(symbol)
            self._save_stock_data(symbol, session.raw_df)
            return {"closes": _closes_to_json(session.raw_df)}

    # ------------------------------------------------------------------ #
    # Strategies                                                         #
    # ------------------------------------------------------------------ #

    def strategy_catalog(self, _: Dict) -> Dict:
        from strategies.mix import default_mix, describe
        return {"strategies": describe(), "default_mix": default_mix()}

    # Today's signals and the track record of a mix, without changing any forecast.
    def evaluate_strategies(self, params: Dict) -> Dict:
        from strategies.mix import evaluate

        symbol  = params["symbol"]
        session = self._sessions.get(symbol)
        return evaluate(self._price_history(symbol, session.raw_df if session else None), params["strategies"])

    # ------------------------------------------------------------------ #
    # Files                                                              #
    # ------------------------------------------------------------------ #

    def save_history(self, params: Dict) -> None:
        entries = [{**e, "date": datetime.fromisoformat(e["date"])} for e in params["entries"]]
        self._history.save(params["symbol"], entries)

    # Everything the Rust scorer needs: archived predictions and actual closes per symbol.
    def score_inputs(self, params: Dict) -> Dict:
        result = {}
        with self.excel_lock:
            for symbol in params["symbols"]:
                stock_data = self._exporter.load_stock_data(symbol)
                result[symbol] = {
                    "excel_history": _history_to_json(self._exporter.load_pred_history(symbol)),
                    "csv_history":   _history_to_json(self._history.load(symbol)),
                    "closes":        [] if stock_data is None else _closes_to_json(stock_data),
                }
        return result

    def write_scores(self, params: Dict) -> str:
        with self.excel_lock:
            return self._exporter.export_scores(params["sheets"])

    def migrate_scores(self, _: Dict) -> int:
        with self.excel_lock:
            return self._exporter.migrate_scores_from_predictions()

    def write_predictions(self, params: Dict) -> str:
        stocks = {
            symbol: {"prediction": self._sessions[symbol].prediction}
            for symbol in params["symbols"] if symbol in self._sessions
        }
        with self.excel_lock:
            return self._exporter.update_predictions(stocks)

    # ------------------------------------------------------------------ #
    # Private helpers                                                    #
    # ------------------------------------------------------------------ #

    def _session(self, symbol: str) -> Session:
        if symbol not in self._sessions:
            raise ValueError(f"{symbol} not yet trained")
        return self._sessions[symbol]

    def _save_stock_data(self, symbol: str, raw_df) -> None:
        with self.excel_lock:
            self._exporter.update_stock_data({symbol: {"raw_df": raw_df}})

    # Full price history, fetched once a day, with the latest rows taken from recent_df.
    def _price_history(self, symbol: str, recent_df=None):
        import pandas as pd

        columns = ["open", "high", "low", "close", "volume"]
        today, cached = datetime.now().date(), self._histories.get(symbol)
        if cached is None or cached[0] != today:
            cached = (today, self._service.fetch_history(symbol)[columns].dropna())
            self._histories[symbol] = cached
        history = cached[1]
        if recent_df is None:
            return history
        recent = recent_df[columns].dropna()
        return pd.concat([history[history.index < recent.index[0]], recent])

    # Predict from the session's data, then make it the live session and save its weights.
    def _predict_and_save(self, symbol: str, session: Session, mix: Dict | None) -> Dict:
        history    = self._price_history(symbol, session.raw_df) if mix else None
        prediction = self._service.predict(
            symbol, session.raw_df, session.network, session.scaler_params,
            lookback_window=session.lookback, history=history, mix=mix,
        )
        prediction = self._calibrate(symbol, prediction)
        scenarios  = prediction["scenarios"]
        summary = {
            "current_price":  prediction["current_price"],
            "confidence":     prediction["confidence"],
            "sentiment":      prediction["sentiment_analysis"]["sentiment"],
            "recommendation": prediction["recommendation"].replace("_", " "),
            "best":           scenarios["best_case"]["close"],
            "avg":            scenarios["average_case"]["close"],
            "worst":          scenarios["worst_case"]["close"],
            "network":        prediction["network_close"],
            "strategy_score": prediction.get("strategy", {}).get("score"),
        }
        if not all(math.isfinite(summary[k]) for k in ("current_price", "confidence", "best", "avg", "worst")):
            raise ValueError("model produced a non-finite prediction; nothing was saved")

        session.prediction = prediction
        self._sessions[symbol] = session
        try:
            self._models.save(symbol, session.network, session.scaler_params)
            self._channel.event("log", f"{symbol}: model saved")
        except Exception as exc:
            self._channel.event("log", f"Warning: could not save model for {symbol}: {exc}")
        return {"prediction": summary, "closes": _closes_to_json(session.raw_df)}

    # Widen the best/worst bands from historical errors when enough scored predictions exist.
    def _calibrate(self, symbol: str, prediction: Dict) -> Dict:
        from ml.calibration import apply_calibration, load_calibration
        from storage.excel_exporter import SCORES_FILE

        with self.excel_lock:
            calibration = load_calibration(symbol, SCORES_FILE)
        if calibration is None:
            return prediction
        try:
            calibrated = apply_calibration(prediction, calibration)
        except Exception as exc:
            self._channel.event("log", f"{symbol}: calibration skipped — {exc}")
            return prediction
        self._channel.event(
            "log",
            f"{symbol}: bands calibrated from {calibration['n']} historical predictions "
            f"(in-range rate {calibration['in_range_rate'] * 100:.0f}%)",
        )
        return calibrated


# ---------------------------------------------------------------------- #
# Serialisation                                                          #
# ---------------------------------------------------------------------- #

def _history_to_json(history: List[Dict]) -> List[Dict]:
    return [
        {**e, "date": e["date"].isoformat(timespec="seconds")}
        for e in history
        if all(math.isfinite(e[k]) for k in ("avg", "best", "worst"))
    ]


def _closes_to_json(df) -> List[List]:
    return [
        [date.strftime("%Y-%m-%d"), float(close)]
        for date, close in zip(df.index, df["close"])
        if math.isfinite(close)
    ]


# ---------------------------------------------------------------------- #
# Request loop                                                           #
# ---------------------------------------------------------------------- #

def main() -> None:
    # Keep the protocol stream private: stray prints from libraries must not corrupt it.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    requests = open(sys.stdin.fileno(), encoding="utf-8", closefd=False)
    channel  = Channel(protocol)

    backend: Backend | None = None

    def handle(request_id: int, method: Callable[[Dict], Any], params: Dict) -> None:
        try:
            response = {"id": request_id, "result": method(params)}
            channel.send(response)
        except Exception as exc:
            channel.send({"id": request_id, "error": str(exc) or type(exc).__name__})

    startup = {"check_packages": check_packages, "ensure_files": ensure_files}
    methods = ("train", "predict", "update", "refresh_data", "save_history",
               "strategy_catalog", "evaluate_strategies", "score_inputs", "write_scores",
               "migrate_scores", "write_predictions")

    pool = ThreadPoolExecutor(max_workers=_MAX_WORKERS)
    for line in requests:
        request = json.loads(line)
        request_id, name, params = request["id"], request["method"], request.get("params") or {}
        if name in startup:
            handle(request_id, startup[name], params)
        elif name in methods:
            try:
                backend = backend or Backend(channel)
            except Exception as exc:
                channel.send({"id": request_id, "error": f"backend failed to start: {exc}"})
                continue
            pool.submit(handle, request_id, getattr(backend, name), params)
        else:
            channel.send({"id": request_id, "error": f"unknown method: {name}"})

    # stdin closed: the app is gone. Exit without waiting for network calls, but never
    # in the middle of a workbook write.
    if backend is not None:
        backend.excel_lock.acquire()
    os._exit(0)


if __name__ == "__main__":
    main()
