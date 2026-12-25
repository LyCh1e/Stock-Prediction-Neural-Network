# JSON persistence of trained model weights and scaler params.
# Save/load only — no training, prediction, or GUI knowledge.

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from core.interfaces import IModelRepository
from ml.network import NeuralNetwork

_LOCK = threading.Lock()   # module-level lock shared by all instances

MAX_VERSIONS = 5   # per symbol


# Persists the most recent versions of each NeuralNetwork and its scaler parameters as JSON.
class JsonModelRepository(IModelRepository):

    def __init__(self, filepath: str = "stock_models.json") -> None:
        self._filepath = filepath

    # ------------------------------------------------------------------ #
    # IModelRepository implementation                                    #
    # ------------------------------------------------------------------ #

    # Add a version of the model to JSON, writing atomically via a temp file. The oldest ones are
    # dropped. Nothing is written if the model is the same as the newest version.
    def save(self, symbol: str, model: NeuralNetwork, scaler_params: Dict) -> None:
        entry = {
            "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input_size":   int(model.input_size),
            "hidden_sizes": list(model.hidden_sizes),
            "lr":           float(model.learning_rate),
            "scaler_params": scaler_params,
            "weights": [w.tolist() for w in model.weights],
            "biases":  [b.tolist() for b in model.biases],
        }
        tmp = self._filepath + ".tmp"
        try:
            with _LOCK:
                all_models = self._read_all()
                versions   = self._versions(all_models, symbol)
                changing   = entry.keys() - {"timestamp"}
                if versions and all(versions[-1].get(key) == entry[key] for key in changing):
                    return
                all_models[symbol] = [*versions, entry][-MAX_VERSIONS:]
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(all_models, fh)
                os.replace(tmp, self._filepath)
        except Exception as exc:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise exc

    # Read and return the newest version for symbol from the JSON file, or None if absent.
    def load(self, symbol: str) -> Optional[Dict]:
        if not os.path.exists(self._filepath):
            return None
        try:
            versions = self._versions(self._read_all(), symbol)
            return versions[-1] if versions else None
        except Exception:
            return None

    # Load saved weights into model in-place; return scaler_params, or None if they are missing or the
    # network has another shape (as do files from before it had adjustable layers).
    def restore_weights(self, symbol: str, model: NeuralNetwork) -> Optional[Dict]:
        entry = self.load(symbol)
        if entry is None:
            return None

        shape = (entry.get("input_size"), tuple(entry.get("hidden_sizes", ())))
        if shape != (model.input_size, model.hidden_sizes):
            return None

        model.weights = [np.array(w) for w in entry["weights"]]
        model.biases  = [np.array(b) for b in entry["biases"]]
        return entry.get("scaler_params", {})

    # ------------------------------------------------------------------ #
    # Private                                                            #
    # ------------------------------------------------------------------ #

    # Saved versions of symbol, oldest first. Older files hold a single one, not in a list.
    @staticmethod
    def _versions(all_models: Dict, symbol: str) -> List[Dict]:
        versions = all_models.get(symbol, [])
        return versions if isinstance(versions, list) else [versions]

    # Read and return the entire JSON file as a dict, or {} if it doesn't exist.
    def _read_all(self) -> Dict:
        if not os.path.exists(self._filepath):
            return {}
        with open(self._filepath, "r", encoding="utf-8") as fh:
            return json.load(fh)
