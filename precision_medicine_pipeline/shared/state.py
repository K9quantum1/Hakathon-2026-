from __future__ import annotations

from typing import TypedDict


# Demo uses synthetic data only.
# Participant-level All of Us data must remain in the Researcher Workbench.


class HealthState(TypedDict):
    raw_profile: dict
    cleaned_profile: dict
    missing_fields: list[str]
    flagged_fields: list[str]
    notes: list[str]
    status: str
    phenotype_label: str
    phenotype_reasoning: list[str]
    phenotype_scores: dict
    verification_mode: str
    risk_scores: dict
    risk_reasoning: dict
    model_metadata: dict
    explanation_summary: dict
    recommendations: list[str]
    priority_actions: list[str]
    risk_level_summary: dict
    # Risk interpretation agent fields
    interpreted_risks: dict
    interpretation_notes: list[str]
    llm_enhanced_reasoning: dict
    threshold_config: dict
    # Safety agent fields
    safety_status: str
    safety_flags: list[str]
    safety_notes: list[str]
    final_user_output: dict
    human_review_required: bool
