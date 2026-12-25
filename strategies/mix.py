# Combines strategies into one score and blends it into the network's forecast.
#
# A mix is the JSON object kept in strategies.json by the Rust app:
#   {"influence": 0-100, "rule": "average" | "agreement",
#    "strategies": {id: {"enabled": bool, "weight": number, "params": {id: number}}}}

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.catalog import STRATEGIES, Strategy

DEFAULT_INFLUENCE = 50
# A unanimous signal forecasts a move of this many typical (20-day volatility) daily moves.
FULL_SIGNAL_MOVE = 0.5
# Track records cover the last ten years.
RECORD_DAYS = 2520


def default_mix() -> Dict:
    return {
        "influence": DEFAULT_INFLUENCE,
        "rule": "average",
        "strategies": {
            s.id: {"enabled": s.enabled, "weight": 1.0, "params": {p.id: p.default for p in s.params}}
            for s in STRATEGIES
        },
    }


# Definitions for the UI, without the Python functions.
def describe() -> List[Dict]:
    return [
        {
            **{key: getattr(s, key) for key in ("id", "name", "kind", "rule", "evidence", "source")},
            "params": [vars(p) for p in s.params],
        }
        for s in STRATEGIES
    ]


# Signals per day of every strategy in the mix, one column each.
def signals(history: pd.DataFrame, mix: Dict) -> pd.DataFrame:
    return pd.DataFrame(
        {s.id: s.signal(history, _params(s, mix)) for s in STRATEGIES}, index=history.index
    )


# Combined score per day in [-1, 1]; NaN where no enabled strategy has enough history.
def combine(table: pd.DataFrame, mix: Dict) -> pd.Series:
    weights = pd.Series({s.id: _weight(s, mix) for s in STRATEGIES}, dtype=float)
    weights = weights[weights > 0]
    active  = table[weights.index]
    known   = active.notna().mul(weights, axis=1)
    total   = active.fillna(0.0).mul(weights, axis=1).sum(axis=1)
    if mix.get("rule") == "agreement":
        # Only strategies with an opinion vote, and one dissenting voice means no signal.
        voting = active.fillna(0.0).ne(0).mul(weights, axis=1).sum(axis=1)
        score  = (total / voting.where(voting > 0)).fillna(0.0)
        score  = score.where(np.isclose(score.abs(), 1.0), 0.0).round()
        return score.where(known.sum(axis=1) > 0)
    # Strategies without an opinion today count as zero, those without data not at all.
    return total / known.sum(axis=1).where(known.sum(axis=1) > 0)


# How often a signal was right about the next day. None if it never gave one.
def track_record(score: pd.Series, close: pd.Series) -> Optional[Dict]:
    following = close.pct_change().shift(-1)
    data = pd.DataFrame({"score": score, "next": following}).iloc[-RECORD_DAYS - 1:].dropna()
    data = data[data["score"] != 0]
    if data.empty:
        return None
    gained = np.sign(data["score"]) * data["next"]
    return {"days": len(data), "right": float((gained > 0).mean()), "move": float(gained.mean())}


# Today's signals and past record of a mix on one stock.
def evaluate(history: pd.DataFrame, mix: Dict) -> Dict:
    table, close = signals(history, mix), history["close"]
    score  = combine(table, mix)
    recent = close.pct_change().iloc[-RECORD_DAYS:].dropna()
    return {
        "score":    _number(score.iloc[-1]),
        "record":   track_record(score, close),
        "readings": {
            s.id: {"signal": _number(table[s.id].iloc[-1]), "record": track_record(table[s.id], close)}
            for s in STRATEGIES
        },
        # What always being invested would have done over the same days.
        "baseline": {"days": len(recent), "right": float((recent > 0).mean()), "move": float(recent.mean())},
    }


# Next-day price the strategies expect on their own.
def strategy_price(history: pd.DataFrame, score: float) -> float:
    close      = history["close"]
    volatility = float(close.pct_change().iloc[-20:].std())
    return float(close.iloc[-1]) * (1 + score * FULL_SIGNAL_MOVE * volatility)


# Today's score, or None if the mix has nothing to say about this stock.
def current_score(history: pd.DataFrame, mix: Optional[Dict]) -> Optional[float]:
    if not mix or _influence(mix) == 0:
        return None
    return _number(combine(signals(history, mix), mix).iloc[-1])


# Move the whole forecast to the weighted average of the network's and the strategies' price.
def blend(prediction: Dict, history: pd.DataFrame, mix: Dict, score: float) -> Dict:
    share   = _influence(mix)
    result  = copy.deepcopy(prediction)
    current = float(result["current_price"])
    network = float(result["scenarios"]["average_case"]["close"])
    factor  = ((1 - share) * network + share * strategy_price(history, score)) / network

    for name in ("best_case", "average_case", "worst_case"):
        scenario = result["scenarios"][name]
        for key in ("open", "high", "low", "close", "target_price"):
            scenario[key] *= factor
        change = (scenario["close"] - current) / current * 100
        scenario["profit_potential"] = max(-50, min(100, change))
    bounds = result["scenarios"]["realistic_range"]
    for key in ("lower_bound", "upper_bound", "expected", "range_width", "range_pct"):
        bounds[key] *= factor

    forecast = result["prediction"]
    for key in ("open", "high", "low", "close", "uncertainty"):
        forecast[key] *= factor
    for key in ("lower", "upper"):
        forecast["confidence_interval_95"][key] *= factor
    forecast["expected_change"]     = forecast["close"] - current
    forecast["expected_change_pct"] = forecast["expected_change"] / current * 100

    result["strategy"] = {"score": score, "influence": share}
    return result


# ---------------------------------------------------------------------- #
# Reading a mix: anything missing or out of range falls back to the catalog
# ---------------------------------------------------------------------- #

def _entry(strategy: Strategy, mix: Dict) -> Dict:
    return mix.get("strategies", {}).get(strategy.id, {})


def _params(strategy: Strategy, mix: Dict) -> Dict[str, float]:
    given = _entry(strategy, mix).get("params", {})
    return {p.id: min(p.max, max(p.min, float(given.get(p.id, p.default)))) for p in strategy.params}


def _weight(strategy: Strategy, mix: Dict) -> float:
    entry = _entry(strategy, mix)
    return max(0.0, float(entry.get("weight", 1.0))) if entry.get("enabled", False) else 0.0


def _influence(mix: Dict) -> float:
    return min(100.0, max(0.0, float(mix.get("influence", DEFAULT_INFLUENCE)))) / 100


def _number(value: Any) -> Optional[float]:
    return float(value) if math.isfinite(value) else None
