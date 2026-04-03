from __future__ import annotations

from shared.state import HealthState
from shared.utils import (
    compute_bmi,
    normalize_activity_level,
    normalize_smoking_status,
    to_binary,
    to_float,
)


def phenotype_agent(state: HealthState) -> dict:
    """
    Groups the cleaned profile into a health-pattern phenotype label.
    Uses transparent rule-based scoring — replace with Workbench-trained model later.
    Demo uses synthetic data only.
    """
    cleaned = state.get("cleaned_profile", {}) or {}

    bmi = compute_bmi(cleaned.get("height_cm"), cleaned.get("weight_kg"))
    sleep = to_float(cleaned.get("sleep_hours")) or 0.0
    glucose = to_float(cleaned.get("glucose_mg_dl")) or 0.0
    resting_hr = to_float(cleaned.get("resting_heart_rate")) or 0.0
    activity_low = normalize_activity_level(cleaned.get("activity_level")) == "low"

    metabolic_score = 0
    metabolic_score += 1 if (bmi is not None and bmi >= 30) else 0
    metabolic_score += 1 if glucose >= 126 else 0
    metabolic_score += 1 if to_binary(cleaned.get("family_history_diabetes")) == 1 else 0
    metabolic_score += 1 if to_binary(cleaned.get("history_high_blood_sugar")) == 1 else 0

    sleep_sedentary_score = 0
    sleep_sedentary_score += 1 if (sleep > 0 and sleep < 6) else 0
    sleep_sedentary_score += 1 if activity_low else 0

    cardio_score = 0
    cardio_score += 1 if resting_hr >= 90 else 0
    cardio_score += 1 if normalize_smoking_status(cleaned.get("smoking_status")) == "current" else 0
    cardio_score += 1 if to_binary(cleaned.get("history_hypertension")) == 1 else 0

    scores = {
        "metabolic_risk_cluster": metabolic_score,
        "poor_sleep_sedentary_cluster": sleep_sedentary_score,
        "cardiovascular_risk_cluster": cardio_score,
        "healthy_baseline_cluster": 0,
        "insufficient_data": 0,
    }

    if len(state.get("missing_fields", [])) >= 6:
        label = "insufficient_data"
    else:
        label = max(scores, key=scores.get)
        if scores[label] == 0:
            label = "healthy_baseline_cluster"

    reasoning = [f"Assigned '{label}' using transparent rule-based phenotype scoring."]
    if bmi is not None:
        reasoning.append(f"Derived BMI = {round(bmi, 2)}.")

    notes = list(state.get("notes", []))
    notes.append("phenotype_agent: assigned phenotype label from cleaned features.")

    return {
        "phenotype_label": label,
        "phenotype_reasoning": reasoning,
        "phenotype_scores": scores,
        "verification_mode": "synthetic_demo",
        "notes": notes,
    }
