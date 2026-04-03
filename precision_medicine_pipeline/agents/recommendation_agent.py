from __future__ import annotations

from shared.state import HealthState
from shared.utils import classify_risk_level


# Recommendations are for informational purposes only.
# Clinical decisions should be made by a healthcare professional.
# No participant-level All of Us data is used.


def recommendation_agent(state: HealthState) -> dict:
    """
    Converts risk scores and explanation summary into safe, personalized,
    non-diagnostic recommendations and priority actions.
    Demo uses synthetic data only.
    """
    risk_scores = state.get("risk_scores", {}) or {}
    risk_reasoning = state.get("risk_reasoning", {}) or {}
    phenotype_label = str(state.get("phenotype_label", "")).strip()
    explanation_summary = state.get("explanation_summary", {}) or {}

    # Classify each risk as low / moderate / high.
    risk_level_summary: dict[str, str] = {
        name: classify_risk_level(float(score)) for name, score in risk_scores.items()
    }

    recommendations: list[str] = []

    # ---- Diabetes recommendations ----
    diabetes_level = risk_level_summary.get("diabetes_risk")
    if diabetes_level == "high":
        recommendations.append(
            "Consider discussing blood sugar testing with a healthcare provider."
        )
        recommendations.append(
            "Improving diet consistency and activity levels may help reduce risk over time."
        )
    elif diabetes_level == "moderate":
        recommendations.append(
            "Regular physical activity and balanced meal routines may help lower diabetes risk."
        )

    # ---- Cardiovascular recommendations ----
    cardio_level = risk_level_summary.get("cardiovascular_risk")
    if cardio_level in {"high", "moderate"}:
        recommendations.append(
            "Monitoring heart rate and activity patterns may be beneficial for cardiovascular health."
        )
        recommendations.append(
            "Reducing smoking or exposure may improve cardiovascular outcomes."
        )

    # ---- Hypertension recommendations ----
    htn_level = risk_level_summary.get("hypertension_risk")
    if htn_level == "high":
        recommendations.append(
            "Tracking blood pressure trends and discussing them with a healthcare professional may be helpful."
        )
    elif htn_level == "moderate":
        recommendations.append(
            "Maintaining consistent sleep, movement, and stress-management habits may support blood pressure health."
        )

    # ---- Phenotype-contextual recommendations ----
    if phenotype_label == "poor_sleep_sedentary_cluster":
        recommendations.append(
            "Improving sleep consistency may positively impact metabolic health."
        )
        recommendations.append("Increasing daily movement may reduce long-term risk.")
    elif phenotype_label == "metabolic_risk_cluster":
        recommendations.append(
            "Gradual weight-management and nutrition consistency may improve metabolic risk factors."
        )
    elif phenotype_label == "cardiovascular_risk_cluster":
        recommendations.append(
            "A regular aerobic activity routine may support heart and vascular health."
        )

    # ---- Tie recommendations to model reasoning ----
    for reasons in risk_reasoning.values():
        if reasons:
            lead = reasons[0].lower()
            if "sleep" in lead:
                recommendations.append(
                    "Sleep optimization may be a useful focus area based on current risk drivers."
                )
            elif "smoking" in lead:
                recommendations.append(
                    "Reducing smoking exposure is a high-impact preventive step for long-term health."
                )
            elif "blood pressure" in lead:
                recommendations.append(
                    "Home blood pressure monitoring and routine follow-up may support prevention."
                )

    # ---- Top-risk focus line from explanation agent ----
    if explanation_summary:
        top_risk = explanation_summary.get("top_risk")
        if top_risk and top_risk in risk_level_summary:
            recommendations.append(
                f"Focus first on {top_risk.replace('_', ' ')} actions "
                f"since it is currently the highest modeled risk."
            )

    # Deduplicate while preserving insertion order.
    recommendations = list(dict.fromkeys(recommendations))

    # ---- Priority actions: top 2–3 highest-risk items ----
    sorted_risks = sorted(risk_scores.items(), key=lambda kv: kv[1], reverse=True)
    priority_actions: list[str] = []

    for risk_name, score in sorted_risks:
        level = classify_risk_level(float(score))
        if level == "high":
            if risk_name == "diabetes_risk":
                priority_actions.append(
                    "Prioritize blood sugar-focused lifestyle improvements and medical discussion."
                )
            elif risk_name == "cardiovascular_risk":
                priority_actions.append(
                    "Prioritize cardiovascular habits: movement, smoking reduction, and heart-rate tracking."
                )
            elif risk_name == "hypertension_risk":
                priority_actions.append(
                    "Prioritize blood pressure monitoring and preventive routine adjustments."
                )
        elif level == "moderate" and len(priority_actions) < 2:
            if risk_name == "diabetes_risk":
                priority_actions.append(
                    "Strengthen preventive nutrition, activity, and sleep routines for glycemic health."
                )
            elif risk_name == "cardiovascular_risk":
                priority_actions.append(
                    "Increase daily movement and track cardiovascular indicators consistently."
                )
            elif risk_name == "hypertension_risk":
                priority_actions.append(
                    "Build consistent sleep, activity, and blood pressure check habits."
                )

        if len(priority_actions) >= 3:
            break

    if not priority_actions:
        priority_actions.append(
            "Maintain current healthy routines and continue periodic preventive check-ins."
        )

    notes = list(state.get("notes", []))
    notes.append("recommendation_agent: generated non-diagnostic, risk-informed guidance.")

    return {
        "recommendations": recommendations,
        "priority_actions": priority_actions,
        "risk_level_summary": risk_level_summary,
        "notes": notes,
    }
