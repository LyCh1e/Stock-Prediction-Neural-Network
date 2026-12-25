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


# Live state of one trained symbol. The learner keeps the lookback it was created with, so
# editing a symbol's settings cannot desynchronise it from the weights.
@dataclass
class Session:
    learner:    Any
    raw_df:     Any
    prediction: Dict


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


# Create the data files that are missing. Workbooks from before they had their own folder are moved there.
def ensure_files(_: Dict) -> List[Dict]:
    from openpyxl import Workbook
    from storage.excel_exporter import PREDICTIONS_FILE, SCORES_FILE, STOCK_DATA_FILE

    data_files = [
        (SCORES_FILE,                "Score Data"),
        (STOCK_DATA_FILE,            "Sheet1"),
        ("stock_models_history.csv", None),
        ("stock_models.json",        None),
        (PREDICTIONS_FILE,           "Sheet1"),
    ]
    results = []
    for path, sheet in data_files:
        state = "ok"
        try:
            folder, name = os.path.split(path)
            if folder:
                os.makedirs(folder, exist_ok=True)
                if os.path.exists(name) and not os.path.exists(path):
                    os.replace(name, path)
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

        self._channel  = channel
        self._service  = StockTradingService(YahooFinanceFetcher(), StockPredictor(ModelTrainer()))
        self._models   = JsonModelRepository()
        self._history  = CsvHistoryRepository()
        self._exporter = ExcelExporter()

        self._sessions: Dict[str, Session] = {}
        self._histories: Dict[str, tuple] = {}   # symbol -> (day fetched, full price history)
        self._symbol_locks: Dict[str, threading.Lock] = defaultdict(threading.Lock)
        # Workbooks are updated read-modify-write, so every access is serialised here.
        self.excel_lock = threading.Lock()

    # Fetch data, start or resume the network, train, predict and persist.
    def train(self, params: Dict) -> Dict:
        from ml.learner import Learner

        symbol = params["symbol"]
        with self._symbol_locks[symbol]:
            learner = Learner(params["lookback"], [params["nodes"]] * params["layers"])
            resumed = learner.resume(self._models, symbol)
            action  = "Updating {} (resumed from saved model)…" if resumed else "Training {} from scratch…"
            self._channel.event("status", action.format(symbol))
            raw_df  = self._service.fetch_data(symbol)
            result  = self._learn_and_predict(symbol, learner, raw_df, params)
            self._save_stock_data(symbol, raw_df)
            result["history"] = _history_to_json(self._history.load(symbol))
            return result

    # Fetch fresh data and predict with the current network.
    def predict(self, params: Dict) -> Dict:
        return self._refresh(params, learn=False)

    # Fetch fresh data, train on unless there is nothing left to gain, then predict.
    def update(self, params: Dict) -> Dict:
        return self._refresh(params, learn=True)

    def _refresh(self, params: Dict, learn: bool) -> Dict:
        symbol = params["symbol"]
        with self._symbol_locks[symbol]:
            learner = self._session(symbol).learner
            raw_df  = self._service.fetch_data(symbol)
            return self._learn_and_predict(symbol, learner, raw_df, params, learn)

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

    # Train, forecast, and make the result the live session. Saves the weights.
    def _learn_and_predict(self, symbol: str, learner, raw_df, params: Dict, learn: bool = True) -> Dict:
        from data.indicators import TechnicalIndicators
        from ml.learner import HISTORY_DAYS
        from ml.scenario_range import apply_range

        history = self._price_history(symbol, raw_df)
        # Some extra days let the indicators settle before the first one that counts.
        recent  = TechnicalIndicators.calculate(history.iloc[-HISTORY_DAYS - 50:].copy(), min_window=5)
        target  = params["target"] / 100
        if learn:
            before = learner.state
            learner.learn(recent, params["epochs"], target)
            if learner.state != before and learner.state != "improving":
                reason = "target reached" if learner.state == "reached" else "more training no longer helps"
                self._channel.event("log", f"{symbol}: {reason}, average error {learner.error * 100:.2f}%")

        prediction = self._service.predict(
            symbol, recent, learner.network, learner.scaler_params, lookback_window=learner.lookback,
            history=history, mix=params.get("strategies"), error=learner.error,
        )
        prediction = apply_range(prediction, target)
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
            "error":          learner.error,
            "no_change":      learner.no_change,
            "learning":       learner.state,
        }
        numbers = ("current_price", "confidence", "best", "avg", "worst", "error")
        if not all(math.isfinite(summary[k]) for k in numbers):
            raise ValueError("model produced a non-finite prediction; nothing was saved")

        self._sessions[symbol] = Session(learner, raw_df, prediction)
        if learn:
            try:
                self._models.save(symbol, learner.network, learner.scaler_params)
            except Exception as exc:
                self._channel.event("log", f"Warning: could not save model for {symbol}: {exc}")
        return {"prediction": summary, "closes": _closes_to_json(raw_df)}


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
