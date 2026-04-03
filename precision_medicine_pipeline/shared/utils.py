from __future__ import annotations

import math
import re
from typing import Any


def is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def to_float(value: Any) -> float | None:
    if is_empty(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower().replace(",", ".")
        match = re.search(r"[-+]?\d*\.?\d+", text)
        if not match:
            return None
        try:
            return float(match.group())
        except ValueError:
            return None
    return None


def to_binary(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"yes", "y", "true", "t", "1", "current", "positive"}:
            return 1
        if text in {"no", "n", "false", "f", "0", "never", "negative"}:
            return 0
    return 0


def normalize_activity_level(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"low", "sedentary", "inactive"}:
        return "low"
    if text in {"moderate", "medium", "average"}:
        return "moderate"
    if text in {"high", "active", "very active"}:
        return "high"
    return "unknown"


def normalize_smoking_status(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"never", "never smoked", "non-smoker", "nonsmoker"}:
        return "never"
    if text in {"former", "ex-smoker", "past"}:
        return "former"
    if text in {"current", "smoker", "yes"}:
        return "current"
    return "unknown"


def compute_bmi(height_cm: Any, weight_kg: Any) -> float | None:
    h = to_float(height_cm)
    w = to_float(weight_kg)
    if h is None or w is None or h <= 0 or w <= 0:
        return None
    return w / ((h / 100.0) ** 2)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def clip_probability(p: float) -> float:
    return max(0.0, min(1.0, p))


def classify_risk_level(score: float) -> str:
    if score < 0.3:
        return "low"
    if score <= 0.6:
        return "moderate"
    return "high"
