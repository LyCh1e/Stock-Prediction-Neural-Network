# Sets the best and worst case to a fixed percentage around the average case.

from __future__ import annotations

import copy
from typing import Dict


# `width` is a fraction: 0.005 puts the best and worst close 0.5% above and below the average.
def apply_range(prediction: Dict, width: float) -> Dict:
    result  = copy.deepcopy(prediction)
    average = float(result["scenarios"]["average_case"]["close"])
    current = float(result["current_price"])
    for name, close in (("best_case", average * (1 + width)), ("worst_case", average * (1 - width))):
        case = result["scenarios"][name]
        # The day's open, high and low keep the shape of the average case.
        for key in ("open", "high", "low"):
            case[key] = float(result["scenarios"]["average_case"][key]) * close / average
        case["close"] = case["target_price"] = close
        case["profit_potential"] = (close - current) / current * 100
    return result
