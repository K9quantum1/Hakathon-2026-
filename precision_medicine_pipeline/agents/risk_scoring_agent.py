from __future__ import annotations

from shared.state import HealthState
from shared.utils import (
    clip_probability,
    compute_bmi,
    normalize_activity_level,
    normalize_smoking_status,
    sigmoid,
    to_binary,
    to_float,
)


# ----------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------
def build_feature_vector(
    cleaned_profile: dict, phenotype_label: str
) -> dict[str, float | int | str]:
    age = to_float(cleaned_profile.get("age"))
    bmi = compute_bmi(cleaned_profile.get("height_cm"), cleaned_profile.get("weight_kg"))
    glucose = to_float(cleaned_profile.get("glucose_mg_dl"))
    sleep_hours = to_float(cleaned_profile.get("sleep_hours"))
    resting_hr = to_float(cleaned_profile.get("resting_heart_rate"))
    systolic_bp = to_float(cleaned_profile.get("systolic_bp"))
    diastolic_bp = to_float(cleaned_profile.get("diastolic_bp"))
    activity_level = normalize_activity_level(cleaned_profile.get("activity_level"))
    smoking_status = normalize_smoking_status(cleaned_profile.get("smoking_status"))

    return {
        "age": age if age is not None else 0.0,
        "bmi": bmi if bmi is not None else 0.0,
        "glucose_mg_dl": glucose if glucose is not None else 0.0,
        "sleep_hours": sleep_hours if sleep_hours is not None else 0.0,
        "resting_heart_rate": resting_hr if resting_hr is not None else 0.0,
        "systolic_bp": systolic_bp if systolic_bp is not None else 0.0,
        "diastolic_bp": diastolic_bp if diastolic_bp is not None else 0.0,
        "family_history_diabetes": to_binary(cleaned_profile.get("family_history_diabetes")),
        "history_high_blood_sugar": to_binary(cleaned_profile.get("history_high_blood_sugar")),
        "history_hypertension": to_binary(cleaned_profile.get("history_hypertension")),
        "activity_low": int(activity_level == "low"),
        "activity_high": int(activity_level == "high"),
        "smoking_current": int(smoking_status == "current"),
        "smoking_former": int(smoking_status == "former"),
        "phenotype_metabolic": int(phenotype_label == "metabolic_risk_cluster"),
        "phenotype_sleep_sedentary": int(phenotype_label == "poor_sleep_sedentary_cluster"),
        "phenotype_cardiovascular": int(phenotype_label == "cardiovascular_risk_cluster"),
    }


# ----------------------------------------------------------------
# Placeholder scoring functions
# Future Workbench integration point:
#   load LogisticRegression / RandomForest / XGBoost trained in the
#   approved environment and reuse build_feature_vector() so the
#   interface stays stable.
# Real model training and calibration should be performed inside
# the Workbench using approved aggregate/model outputs.
# ----------------------------------------------------------------
def score_diabetes_risk(features: dict) -> float:
    logit = -2.0
    logit += 0.02 * float(features["age"])
    logit += 0.06 * max(float(features["bmi"]) - 25.0, 0.0)
    logit += 0.035 * max(float(features["glucose_mg_dl"]) - 90.0, 0.0)
    logit += 0.55 * int(features["family_history_diabetes"])
    logit += 0.85 * int(features["history_high_blood_sugar"])
    logit += 0.18 * int(features["activity_low"])
    logit += 0.12 * int(features["phenotype_metabolic"])
    if 0 < float(features["sleep_hours"]) < 6.0:
        logit += 0.12
    return clip_probability(sigmoid(logit))


def score_cardiovascular_risk(features: dict) -> float:
    logit = -2.2
    logit += 0.025 * float(features["age"])
    logit += 0.018 * max(float(features["resting_heart_rate"]) - 70.0, 0.0)
    logit += 0.012 * max(float(features["systolic_bp"]) - 120.0, 0.0)
    logit += 0.01 * max(float(features["diastolic_bp"]) - 80.0, 0.0)
    logit += 0.55 * int(features["smoking_current"])
    logit += 0.20 * int(features["smoking_former"])
    logit += 0.40 * int(features["history_hypertension"])
    logit += 0.20 * int(features["phenotype_cardiovascular"])
    return clip_probability(sigmoid(logit))


def score_hypertension_risk(features: dict) -> float:
    logit = -2.1
    logit += 0.03 * float(features["age"])
    logit += 0.03 * max(float(features["bmi"]) - 25.0, 0.0)
    logit += 0.03 * max(float(features["systolic_bp"]) - 115.0, 0.0)
    logit += 0.03 * max(float(features["diastolic_bp"]) - 75.0, 0.0)
    logit += 0.60 * int(features["history_hypertension"])
    logit += 0.15 * int(features["activity_low"])
    if 0 < float(features["sleep_hours"]) < 6.0:
        logit += 0.1
    return clip_probability(sigmoid(logit))


# ----------------------------------------------------------------
# Per-risk explanation helpers
# ----------------------------------------------------------------
def explain_risk_contributors(features: dict, risk_name: str) -> list[str]:
    reasons: list[str] = []

    if risk_name == "diabetes_risk":
        if float(features["bmi"]) >= 30:
            reasons.append("Higher BMI increased the score.")
        if float(features["glucose_mg_dl"]) >= 110:
            reasons.append("Elevated glucose increased the score.")
        if int(features["family_history_diabetes"]) == 1:
            reasons.append("Family history of diabetes increased the score.")
        if int(features["history_high_blood_sugar"]) == 1:
            reasons.append("Prior high blood sugar history increased the score.")
        if 0 < float(features["sleep_hours"]) < 6:
            reasons.append("Low sleep modestly increased the score.")
        if int(features["phenotype_metabolic"]) == 1:
            reasons.append("Metabolic phenotype label increased the score.")

    elif risk_name == "cardiovascular_risk":
        if int(features["smoking_current"]) == 1:
            reasons.append("Smoking status increased the score.")
        if float(features["resting_heart_rate"]) >= 85:
            reasons.append("Elevated resting heart rate increased the score.")
        if float(features["systolic_bp"]) >= 130 or float(features["diastolic_bp"]) >= 85:
            reasons.append("Blood pressure levels increased the score.")
        if int(features["history_hypertension"]) == 1:
            reasons.append("Hypertension history increased the score.")
        if int(features["phenotype_cardiovascular"]) == 1:
            reasons.append("Cardiovascular phenotype label increased the score.")

    elif risk_name == "hypertension_risk":
        if float(features["age"]) >= 50:
            reasons.append("Age increased the score.")
        if float(features["bmi"]) >= 28:
            reasons.append("Higher BMI increased the score.")
        if float(features["systolic_bp"]) >= 125 or float(features["diastolic_bp"]) >= 80:
            reasons.append("Blood pressure readings increased the score.")
        if int(features["history_hypertension"]) == 1:
            reasons.append("Blood pressure-related history increased the score.")
        if int(features["activity_low"]) == 1:
            reasons.append("Low activity level modestly increased the score.")

    if not reasons:
        reasons.append("No strong risk-elevating signals detected from available features.")
    return reasons


# ----------------------------------------------------------------
# LangGraph node
# ----------------------------------------------------------------
def risk_scoring_agent(state: HealthState) -> dict:
    """
    Produces diabetes, cardiovascular, and hypertension risk probabilities.
    Uses placeholder transparent scoring — swap in a trained model later.
    Demo uses synthetic data only.
    """
    cleaned = state.get("cleaned_profile", {}) or {}
    phenotype_label = str(state.get("phenotype_label", "")).strip()

    features = build_feature_vector(cleaned, phenotype_label)

    risk_scores = {
        "diabetes_risk": round(score_diabetes_risk(features), 4),
        "cardiovascular_risk": round(score_cardiovascular_risk(features), 4),
        "hypertension_risk": round(score_hypertension_risk(features), 4),
    }

    risk_reasoning = {
        name: explain_risk_contributors(features, name) for name in risk_scores
    }

    model_metadata = {
        "scoring_mode": "transparent_placeholder_rules",
        "model_type": "replaceable_with_logistic_regression_random_forest_or_xgboost",
        "verification_mode": "synthetic_demo",
        "notes": "Real training/calibration should happen inside the Researcher Workbench.",
    }

    notes = list(state.get("notes", []))
    notes.append("risk_scoring_agent: computed risk scores with placeholder logic.")

    return {
        "risk_scores": risk_scores,
        "risk_reasoning": risk_reasoning,
        "model_metadata": model_metadata,
        "notes": notes,
        "verification_mode": "synthetic_demo",
    }
