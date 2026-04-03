from __future__ import annotations

from shared.state import HealthState


def explanation_agent(state: HealthState) -> dict:
    """
    Summarizes multi-disease risk outputs into a structured explanation
    for downstream recommendation logic.

    Works for multiple conditions (diabetes, cardiovascular, etc.).
    Demo uses synthetic data only.
    """

    risk_scores = state.get("risk_scores", {}) or {}
    risk_reasoning = state.get("risk_reasoning", {}) or {}
    phenotype_label = str(state.get("phenotype_label", "unknown"))

    # ----------------------------
    # 1. Sort risks (highest first)
    # ----------------------------
    sorted_risks = sorted(
        risk_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # ----------------------------
    # 2. Determine risk levels
    # ----------------------------
    def get_risk_level(score: float) -> str:
        if score >= 0.75:
            return "high"
        elif score >= 0.4:
            return "moderate"
        else:
            return "low"

    risk_levels = {
        risk_name: get_risk_level(score)
        for risk_name, score in risk_scores.items()
    }

    # ----------------------------
    # 3. Top risk (main focus)
    # ----------------------------
    top_risk = sorted_risks[0][0] if sorted_risks else "unknown"

    # ----------------------------
    # 4. Top drivers per risk (limit to 2)
    # ----------------------------
    # Prefer interpreted_risks top_contributors when available (richer context).
    interpreted_risks: dict = state.get("interpreted_risks", {}) or {}

    driver_snapshot = {}
    for risk_name, reasons in risk_reasoning.items():
        ir = interpreted_risks.get(risk_name, {})
        contributors = ir.get("top_contributors", [])
        if contributors:
            driver_snapshot[risk_name] = contributors[:2]
        else:
            driver_snapshot[risk_name] = [
                r if isinstance(r, str) else str(r) for r in reasons[:2]
            ]

    # ----------------------------
    # 5. Global top drivers (flattened, string-based)
    # ----------------------------
    all_drivers: list[tuple[str, str]] = []

    for risk_name, reasons in risk_reasoning.items():
        for reason in reasons:
            driver_text = reason if isinstance(reason, str) else str(reason)
            all_drivers.append((driver_text, risk_name))

    top_global_drivers = all_drivers[:3]

    # ----------------------------
    # 6. Final structured output
    # ----------------------------
    explanation_summary = {
        "phenotype_context": phenotype_label,

        "top_risk": top_risk,

        "sorted_risks": [
            {"risk": r, "score": s, "level": risk_levels[r]}
            for r, s in sorted_risks
        ],

        "risk_snapshot": risk_scores,
        "risk_levels": risk_levels,

        "driver_snapshot": driver_snapshot,

        "top_global_drivers": top_global_drivers,
        "interpreted_risks": interpreted_risks,
    }

    # ----------------------------
    # 7. Notes
    # ----------------------------
    notes = list(state.get("notes", []))
    notes.append("explanation_agent: structured multi-risk explanation for recommendation layer.")

    return {
        "explanation_summary": explanation_summary,
        "notes": notes,
    }