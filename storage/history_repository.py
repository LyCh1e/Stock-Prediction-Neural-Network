# CSV persistence of prediction history — save/load pred_history per symbol.

from __future__ import annotations

import math
import os
import threading
from datetime import datetime
from typing import Dict, List

import pandas as pd

from core.interfaces import IHistoryRepository

_LOCK = threading.Lock()

MAX_ENTRIES = 5   # per symbol, one for each day


# Keeps the most recent predictions of each symbol in a CSV file.
class CsvHistoryRepository(IHistoryRepository):

    def __init__(self, filepath: str = "stock_models_history.csv") -> None:
        self._filepath = filepath

    # ------------------------------------------------------------------ #
    # IHistoryRepository implementation                                  #
    # ------------------------------------------------------------------ #

    # Write the most recent predictions for symbol to CSV, replacing any existing rows for that symbol.
    def save(self, symbol: str, pred_history: List[Dict]) -> None:
        if not pred_history:
            return

        rows = []
        for p in _most_recent(pred_history):
            try:
                avg   = float(p["avg"])
                best  = float(p["best"])
                worst = float(p["worst"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (math.isfinite(avg) and math.isfinite(best) and math.isfinite(worst)):
                continue
            if avg <= 0 or best <= 0 or worst < 0:
                continue
            dt = p["date"]
            rows.append({
                "Symbol": symbol,
                "Date":   dt.strftime("%Y-%m-%d %H:%M:%S") if hasattr(dt, "strftime") else str(dt),
                "Avg":    round(avg,   4),
                "Best":   round(best,  4),
                "Worst":  round(worst, 4),
            })

        df_new = pd.DataFrame(rows)
        df_new = df_new.sort_values("Date")
        tmp    = self._filepath + ".tmp"

        try:
            with _LOCK:
                if os.path.exists(self._filepath):
                    existing = pd.read_csv(self._filepath)
                    existing = existing[existing["Symbol"] != symbol]
                    df_hist  = pd.concat([existing, df_new], ignore_index=True)
                else:
                    df_hist = df_new

                df_hist.to_csv(tmp, index=False)
                os.replace(tmp, self._filepath)
        except Exception as exc:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise exc

    # Read and return the prediction history rows for symbol from CSV as a list of dicts.
    def load(self, symbol: str) -> List[Dict]:
        if not os.path.exists(self._filepath):
            return []
        try:
            df = pd.read_csv(self._filepath)
            df = df[df["Symbol"] == symbol]
            records = []
            for _, row in df.iterrows():
                try:
                    avg   = float(row["Avg"])
                    best  = float(row["Best"])
                    worst = float(row["Worst"])
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(avg) and math.isfinite(best) and math.isfinite(worst)):
                    continue
                if avg <= 0 or best <= 0 or worst < 0:
                    continue
                try:
                    dt = datetime.strptime(str(row["Date"]), "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    dt = datetime.strptime(str(row["Date"])[:10], "%Y-%m-%d")
                records.append({
                    "date":  dt,
                    "avg":   avg,
                    "best":  best,
                    "worst": worst,
                })
            return _most_recent(records)
        except Exception:
            return []


# The last prediction of each day, for the latest MAX_ENTRIES days, oldest first.
def _most_recent(history: List[Dict]) -> List[Dict]:
    by_day = {entry["date"].date(): entry for entry in sorted(history, key=lambda e: e["date"])}
    return list(by_day.values())[-MAX_ENTRIES:]
