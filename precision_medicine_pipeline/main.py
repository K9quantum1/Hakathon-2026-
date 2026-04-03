from __future__ import annotations

import json

from langgraph.graph import END, StateGraph

from agents.cleaner_agent import cleaner_agent
from agents.explanation_agent import explanation_agent
from agents.phenotype_agent import phenotype_agent
from agents.recommendation_agent import recommendation_agent
from agents.risk_interpretation_agent import risk_interpretation_agent
from agents.risk_scoring_agent import risk_scoring_agent
from agents.safety_agent import safety_agent
from shared.state import HealthState


# Demo uses synthetic data only.
# Participant-level All of Us data must remain in the Researcher Workbench.
# Recommendations are for informational purposes only.
# Clinical decisions should be made by a healthcare professional.


def build_app():
    """
    Assembles the full precision medicine pipeline:
        cleaner_agent
            → phenotype_agent
            → risk_scoring_agent
            → risk_interpretation_agent   ← NEW: bands + context
            → explanation_agent
            → recommendation_agent
            → safety_agent                ← final checkpoint
            → END
    """
    workflow = StateGraph(HealthState)

    workflow.add_node("cleaner_agent", cleaner_agent)
    workflow.add_node("phenotype_agent", phenotype_agent)
    workflow.add_node("risk_scoring_agent", risk_scoring_agent)
    workflow.add_node("risk_interpretation_agent", risk_interpretation_agent)
    workflow.add_node("explanation_agent", explanation_agent)
    workflow.add_node("recommendation_agent", recommendation_agent)
    workflow.add_node("safety_agent", safety_agent)

    workflow.set_entry_point("cleaner_agent")
    workflow.add_edge("cleaner_agent", "phenotype_agent")
    workflow.add_edge("phenotype_agent", "risk_scoring_agent")
    workflow.add_edge("risk_scoring_agent", "risk_interpretation_agent")
    workflow.add_edge("risk_interpretation_agent", "explanation_agent")
    workflow.add_edge("explanation_agent", "recommendation_agent")
    workflow.add_edge("recommendation_agent", "safety_agent")
    workflow.add_edge("safety_agent", END)

    return workflow.compile()


def run(raw_profile: dict) -> dict:
    """Run the full pipeline on a raw patient profile dict."""
    app = build_app()
    initial_state: HealthState = {
        "raw_profile": raw_profile,
        "cleaned_profile": {},
        "missing_fields": [],
        "flagged_fields": [],
        "notes": [],
        "status": "pending",
        "phenotype_label": "",
        "phenotype_reasoning": [],
        "phenotype_scores": {},
        "verification_mode": "synthetic_demo",
        "risk_scores": {},
        "risk_reasoning": {},
        "model_metadata": {},
        "explanation_summary": {},
        "recommendations": [],
        "priority_actions": [],
        "risk_level_summary": {},
        "interpreted_risks": {},
        "interpretation_notes": [],
        "llm_enhanced_reasoning": {},
        "threshold_config": {},
        "safety_status": "",
        "safety_flags": [],
        "safety_notes": [],
        "final_user_output": {},
        "human_review_required": False,
    }
    return app.invoke(initial_state)


def _print_result(final_state: dict) -> None:
    sep = "=" * 56
    fou = final_state.get("final_user_output", {}) or {}

    print(f"\n{sep}")
    print("  PRECISION MEDICINE PIPELINE — SYNTHETIC DEMO")
    print(sep)

    # ── Safety checkpoint ──────────────────────────────────────
    print(f"\nSafety status        : {final_state.get('safety_status')}")
    print(f"Human review needed  : {final_state.get('human_review_required')}")

    flags = final_state.get("safety_flags", [])
    if flags:
        print(f"Safety flags         : {', '.join(flags)}")
    else:
        print("Safety flags         : none")

    print("\nSafety notes:")
    for note in final_state.get("safety_notes", []):
        print(f"  ! {note}")

    # ── Final user output ──────────────────────────────────────
    print(f"\nSummary              : {fou.get('summary', 'n/a')}")

    print("\nInterpreted risk bands:")
    for risk_name, ir in final_state.get("interpreted_risks", {}).items():
        print(
            f"  {risk_name:<28} {ir.get('risk_band','?'):<16} "
            f"{ir.get('risk_percent','?')}%  ({ir.get('severity_label','')})"
        )
        print(f"    {ir.get('context_summary', '')}")

    print("\nRisk level summary:")
    for risk, level in fou.get("risk_level_summary", {}).items():
        score = fou.get("risk_scores", {}).get(risk, "n/a")
        print(f"  {risk:<28} {level:<10} (score: {score})")

    print("\nKey drivers:")
    for driver in fou.get("key_drivers", []):
        print(f"  - {driver}")

    print("\nRecommendations:")
    for i, rec in enumerate(fou.get("recommendations", []), 1):
        print(f"  {i}. {rec}")

    print("\nPriority actions:")
    for i, action in enumerate(fou.get("priority_actions", []), 1):
        print(f"  {i}. {action}")

    print(f"\nConfidence level     : {fou.get('confidence_level', 'n/a')}")
    print(f"\nDisclaimer:\n  {fou.get('disclaimer', '')}")

    print("\nPipeline notes:")
    for note in final_state.get("notes", []):
        print(f"  • {note}")

    print(f"\n{sep}\n")


if __name__ == "__main__":
    synthetic_raw_profile = {
        "age": "54",
        "sex": "female",
        "height_cm": "163",
        "weight_kg": "84.5",
        "sleep_hours": "5.6",
        "activity_level": "sedentary",
        "smoking_status": "former",
        "family_history_diabetes": "yes",
        "history_high_blood_sugar": "yes",
        "glucose_mg_dl": "128",
        "resting_heart_rate": "86 bpm",
        "systolic_bp": "132",
        "diastolic_bp": "84",
        "history_hypertension": "yes",
    }

    final_state = run(synthetic_raw_profile)
    _print_result(final_state)
