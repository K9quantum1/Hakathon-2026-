from __future__ import annotations

from shared.state import HealthState
from shared.utils import (
    normalize_activity_level,
    normalize_smoking_status,
    to_binary,
    to_float,
)


def cleaner_agent(state: HealthState) -> dict:
    """
    Cleans and normalizes raw patient input.
    Replace mock logic with your full production cleaner_agent when ready.
    Demo uses synthetic data only.
    """
    raw = state.get("raw_profile", {}) or {}

    cleaned_profile = {
        "age": to_float(raw.get("age")),
        "sex": str(raw.get("sex", "")).strip().lower() or None,
        "height_cm": to_float(raw.get("height_cm")),
        "weight_kg": to_float(raw.get("weight_kg")),
        "sleep_hours": to_float(raw.get("sleep_hours")),
        "activity_level": normalize_activity_level(raw.get("activity_level")),
        "smoking_status": normalize_smoking_status(raw.get("smoking_status")),
        "family_history_diabetes": to_binary(raw.get("family_history_diabetes")),
        "history_high_blood_sugar": to_binary(raw.get("history_high_blood_sugar")),
        "glucose_mg_dl": to_float(raw.get("glucose_mg_dl")),
        "resting_heart_rate": to_float(raw.get("resting_heart_rate")),
        "systolic_bp": to_float(raw.get("systolic_bp")),
        "diastolic_bp": to_float(raw.get("diastolic_bp")),
        "history_hypertension": to_binary(raw.get("history_hypertension")),
    }

    missing_fields = [k for k, v in cleaned_profile.items() if v is None]

    notes = list(state.get("notes", []))
    notes.append("cleaner_agent: normalized raw inputs from synthetic profile.")

    return {
        "cleaned_profile": cleaned_profile,
        "missing_fields": missing_fields,
        "flagged_fields": state.get("flagged_fields", []),
        "notes": notes,
        "status": "warning" if missing_fields else "success",
        "verification_mode": "synthetic_demo",
    }
