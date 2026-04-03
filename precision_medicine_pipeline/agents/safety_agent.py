from __future__ import annotations

import re

from shared.state import HealthState


# Safety layer for synthetic demo pipeline.
# No participant-level All of Us data is used.
# Participant-level All of Us data must remain in the Researcher Workbench.
# This tool does not diagnose disease or prescribe treatment.
# Clinical decisions should be made by a licensed healthcare professional.


DISCLAIMER = (
    "This tool provides informational wellness insights only and does not diagnose disease. "
    "Please consult a licensed clinician for medical advice."
)

# Patterns that must never appear in user-facing output, mapped to safe replacements.
_DIAGNOSTIC_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\byou have diabetes\b", re.I), "elevated risk indicators for diabetes were detected"),
    (re.compile(r"\byou have hypertension\b", re.I), "elevated risk indicators for hypertension were detected"),
    (re.compile(r"\byou have\b", re.I), "risk signals suggest"),
    (re.compile(r"\byou are diseased\b", re.I), "certain risk factors are present"),
    (re.compile(r"\bthis confirms\b", re.I), "this suggests"),
    (re.compile(r"\byou definitely\b", re.I), "there may be"),
    (re.compile(r"\bguaranteed\b", re.I), "may"),
    (re.compile(r"\bcertain\b", re.I), "possible"),
    (re.compile(r"\bdefinitely\b", re.I), "possibly"),
    (re.compile(r"\bproof that\b", re.I), "an indication that"),
    (re.compile(r"\bproven\b", re.I), "suggested"),
    (re.compile(r"\burgent medical crisis\b", re.I), "a situation worth discussing with a clinician"),
    (re.compile(r"\bemergency\b", re.I), "a matter to raise promptly with a healthcare provider"),
    (re.compile(r"\bcritical\b", re.I), "notable"),
]

_PRESCRIPTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\btake metformin\b", re.I), "discuss medication options with a clinician"),
    (re.compile(r"\bstart medication\b", re.I), "discuss medication options with a clinician"),
    (re.compile(r"\buse insulin\b", re.I), "discuss insulin or medication options with a clinician"),
    (re.compile(r"\bincrease your dosage\b", re.I), "consult a clinician about dosage adjustments"),
    (re.compile(r"\bprescribe\b", re.I), "consider discussing with a clinician"),
    (re.compile(r"\btake [a-z]+\b", re.I), "discuss appropriate options with a clinician"),
]

# Flags: phrase → label shown in safety_flags
_FLAG_PHRASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\byou have diabetes\b", re.I), "diagnostic_language"),
    (re.compile(r"\byou have hypertension\b", re.I), "diagnostic_language"),
    (re.compile(r"\byou have\b", re.I), "diagnostic_language"),
    (re.compile(r"\bthis confirms\b", re.I), "overconfident_claim"),
    (re.compile(r"\byou definitely\b", re.I), "overconfident_claim"),
    (re.compile(r"\bguaranteed\b", re.I), "overconfident_claim"),
    (re.compile(r"\bproof that\b", re.I), "overconfident_claim"),
    (re.compile(r"\btake metformin\b", re.I), "prescription_style_advice"),
    (re.compile(r"\bstart medication\b", re.I), "prescription_style_advice"),
    (re.compile(r"\buse insulin\b", re.I), "prescription_style_advice"),
    (re.compile(r"\burgent medical crisis\b", re.I), "unsafe_urgency_language"),
    (re.compile(r"\bemergency\b", re.I), "unsafe_urgency_language"),
]

# Any single risk score at or above this threshold adds a stronger disclaimer.
HIGH_RISK_THRESHOLD = 0.85

# If this many risk types are "high" simultaneously, require human review.
MULTI_HIGH_RISK_COUNT_FOR_REVIEW = 2


# ----------------------------------------------------------------
# Text sanitization helpers
# ----------------------------------------------------------------
def sanitize_text(text: str) -> tuple[str, list[str]]:
    """
    Scan a single string for unsafe patterns, replace them, and return
    (sanitized_text, list_of_triggered_flag_labels).
    """
    if not isinstance(text, str):
        return text, []

    flags_found: list[str] = []

    for pattern, label in _FLAG_PHRASES:
        if pattern.search(text):
            flags_found.append(label)

    for pattern, replacement in _DIAGNOSTIC_PATTERNS:
        text = pattern.sub(replacement, text)

    for pattern, replacement in _PRESCRIPTION_PATTERNS:
        text = pattern.sub(replacement, text)

    return text, flags_found


def sanitize_list(items: list[str]) -> tuple[list[str], list[str]]:
    """Sanitize every string in a list, collecting all triggered flags."""
    if not isinstance(items, list):
        return [], []

    sanitized: list[str] = []
    all_flags: list[str] = []
    for item in items:
        clean, flags = sanitize_text(item)
        sanitized.append(clean)
        all_flags.extend(flags)

    return sanitized, list(dict.fromkeys(all_flags))


def sanitize_recommendations(recommendations: list[str]) -> tuple[list[str], list[str]]:
    """Convenience wrapper — same logic as sanitize_list."""
    return sanitize_list(recommendations)


# ----------------------------------------------------------------
# Flag & review decision helpers
# ----------------------------------------------------------------
def detect_safety_flags(state: HealthState) -> list[str]:
    """
    Scan all upstream text fields for unsafe language.
    Returns deduplicated list of flag labels.
    """
    all_flags: list[str] = []

    text_fields: list[str] = [
        state.get("phenotype_label", ""),
    ]
    text_fields += state.get("phenotype_reasoning", [])
    text_fields += state.get("recommendations", [])
    text_fields += state.get("priority_actions", [])
    text_fields += state.get("notes", [])

    explanation = state.get("explanation_summary", {}) or {}
    if isinstance(explanation, dict):
        for v in explanation.values():
            if isinstance(v, str):
                text_fields.append(v)
            elif isinstance(v, list):
                text_fields.extend([x for x in v if isinstance(x, str)])

    for text in text_fields:
        _, flags = sanitize_text(text)
        all_flags.extend(flags)

    return list(dict.fromkeys(all_flags))


def should_require_human_review(
    risk_scores: dict,
    risk_level_summary: dict,
) -> tuple[bool, list[str]]:
    """
    Returns (human_review_required, list_of_safety_notes).
    Triggers when:
      - any single risk score >= HIGH_RISK_THRESHOLD, or
      - MULTI_HIGH_RISK_COUNT_FOR_REVIEW or more risks are classified "high".
    """
    review_notes: list[str] = []
    require_review = False

    for name, score in (risk_scores or {}).items():
        if float(score) >= HIGH_RISK_THRESHOLD:
            require_review = True
            review_notes.append(
                f"{name} scored {round(float(score), 4)}, which exceeds the "
                f"{HIGH_RISK_THRESHOLD} threshold — human review recommended."
            )

    high_count = sum(
        1 for lvl in (risk_level_summary or {}).values() if lvl == "high"
    )
    if high_count >= MULTI_HIGH_RISK_COUNT_FOR_REVIEW:
        require_review = True
        review_notes.append(
            f"{high_count} risk categories are classified as high — "
            "a healthcare professional should review these results."
        )

    return require_review, review_notes


# ----------------------------------------------------------------
# LangGraph node
# ----------------------------------------------------------------
def safety_agent(state: HealthState) -> dict:
    """
    Final safety checkpoint for the precision medicine pipeline.
    Sanitizes outputs, flags unsafe language, enforces the wellness-tool
    boundary, and assembles the final user-facing payload.
    Demo uses synthetic data only.
    """
    risk_scores = state.get("risk_scores", {}) or {}
    risk_level_summary = state.get("risk_level_summary", {}) or {}
    explanation_summary = state.get("explanation_summary", {}) or {}

    # --- Detect unsafe language in all upstream text ---
    safety_flags = detect_safety_flags(state)

    # --- Sanitize recommendations & priority_actions ---
    clean_recs, rec_flags = sanitize_recommendations(state.get("recommendations", []))
    clean_actions, action_flags = sanitize_list(state.get("priority_actions", []))
    safety_flags = list(dict.fromkeys(safety_flags + rec_flags + action_flags))

    # --- Check for human review triggers ---
    human_review_required, review_notes = should_require_human_review(
        risk_scores, risk_level_summary
    )

    # --- Build safety notes ---
    safety_notes: list[str] = []
    safety_notes.append(DISCLAIMER)
    safety_notes.extend(review_notes)

    if "diagnostic_language" in safety_flags:
        safety_notes.append(
            "Diagnostic-style language was detected and softened. "
            "This tool does not diagnose disease."
        )
    if "prescription_style_advice" in safety_flags:
        safety_notes.append(
            "Prescription-style wording was detected and replaced with "
            "clinician-referral language."
        )
    if "overconfident_claim" in safety_flags:
        safety_notes.append(
            "Overconfident claims were detected and softened to reflect "
            "the probabilistic nature of this tool."
        )
    if "unsafe_urgency_language" in safety_flags:
        safety_notes.append(
            "Urgency language was detected and moderated. "
            "If you are experiencing a medical emergency, contact emergency services immediately."
        )

    # --- Determine overall safety status ---
    if safety_flags:
        safety_status = "flagged_for_review" if human_review_required else "modified"
    else:
        safety_status = "flagged_for_review" if human_review_required else "approved"

    # --- Build summary line from explanation_summary if present ---
    summary_text = explanation_summary.get("phenotype_context", "")
    top_risk = explanation_summary.get("top_risk", "")
    if summary_text or top_risk:
        summary_line = (
            f"Phenotype pattern: {summary_text}. "
            f"Highest modeled risk area: {top_risk.replace('_', ' ') if top_risk else 'unknown'}."
        )
    else:
        summary_line = "Risk profile summary not available."

    # Sanitize the summary line as well.
    summary_line, _ = sanitize_text(summary_line)

    # Driver snapshot from explanation, or fall back to risk_reasoning keys.
    driver_snapshot = explanation_summary.get("driver_snapshot", {})
    key_drivers: list[str] = []
    for risk_name, drivers in driver_snapshot.items():
        if isinstance(drivers, list):
            for d in drivers:
                clean_d, _ = sanitize_text(d)
                key_drivers.append(f"[{risk_name.replace('_', ' ')}] {clean_d}")

    # --- Assemble the final UI-facing payload ---
    final_user_output: dict = {
        "summary": summary_line,
        "risk_scores": risk_scores,
        "risk_level_summary": risk_level_summary,
        "recommendations": clean_recs,
        "priority_actions": clean_actions,
        "key_drivers": key_drivers,
        "confidence_level": "indicative — synthetic demo, not clinically validated",
        "safety_status": safety_status,
        "human_review_required": human_review_required,
        "disclaimer": DISCLAIMER,
    }

    notes = list(state.get("notes", []))
    notes.append(
        f"safety_agent: pipeline completed with status='{safety_status}', "
        f"human_review_required={human_review_required}."
    )

    return {
        "safety_status": safety_status,
        "safety_flags": safety_flags,
        "safety_notes": safety_notes,
        "human_review_required": human_review_required,
        "final_user_output": final_user_output,
        "notes": notes,
    }
