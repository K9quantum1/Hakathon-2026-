from __future__ import annotations

import json
import subprocess
from typing import Any

from shared.state import HealthState


# This agent interprets model probabilities but does not change them.
# Ollama support is optional and used only for wording enhancement.
# This tool does not diagnose disease or prescribe treatment.
# Participant-level All of Us data must remain in the Researcher Workbench.


# ----------------------------------------------------------------
# Ollama toggle — set to True only if a local Ollama server is
# running and you want richer wording.  The model must NOT
# diagnose, prescribe, or override thresholds.
# ----------------------------------------------------------------
USE_OLLAMA: bool = False
OLLAMA_MODEL: str = "llama3"

# ----------------------------------------------------------------
# Default threshold bands
# Upper bound is exclusive except for the final band.
# ----------------------------------------------------------------
DEFAULT_THRESHOLDS: dict[str, tuple[float, float]] = {
    "low":             (0.00, 0.20),
    "mildly_elevated": (0.20, 0.40),
    "moderate":        (0.40, 0.60),
    "high":            (0.60, 0.80),
    "very_high":       (0.80, 1.01),  # 1.01 so that 1.0 is included
}

SEVERITY_LABELS: dict[str, str] = {
    "low":             "low modeled risk",
    "mildly_elevated": "mildly elevated modeled risk",
    "moderate":        "moderate modeled risk",
    "high":            "high modeled risk",
    "very_high":       "very high modeled risk",
}

# Brief plain-English description per band, used in band_reasoning.
BAND_DESCRIPTIONS: dict[str, str] = {
    "low":
        "The modeled probability is low. Routine healthy habits are appropriate.",
    "mildly_elevated":
        "The modeled probability is mildly elevated. Maintaining preventive "
        "lifestyle habits is encouraged.",
    "moderate":
        "The modeled probability is moderate. Preventive action and periodic "
        "check-ins with a healthcare provider may be beneficial.",
    "high":
        "The modeled probability is high. Speaking with a healthcare provider "
        "about preventive options is strongly encouraged.",
    "very_high":
        "The modeled probability is very high. Proactive engagement with a "
        "healthcare professional is recommended.",
}

# Phenotype-specific context additions (non-diagnostic).
PHENOTYPE_CONTEXT: dict[str, str] = {
    "metabolic_risk_cluster":
        "The metabolic phenotype pattern reinforces the importance of glycemic "
        "and weight-management lifestyle factors.",
    "poor_sleep_sedentary_cluster":
        "The sleep and sedentary phenotype pattern suggests that improving "
        "activity and sleep quality may provide broad risk benefits.",
    "cardiovascular_risk_cluster":
        "The cardiovascular phenotype pattern highlights the value of monitoring "
        "heart-rate and blood-pressure trends.",
    "healthy_baseline_cluster":
        "The healthy baseline phenotype offers a positive foundation for "
        "maintaining current habits.",
    "insufficient_data":
        "Incomplete data limits phenotype precision; interpreted bands should "
        "be treated with additional caution.",
}


# ----------------------------------------------------------------
# Core helper: classify a raw score into a threshold band
# ----------------------------------------------------------------
def classify_risk_band(
    score: float,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """
    Map a raw probability score onto a named risk band.
    Returns a dict with band metadata.  Does NOT alter the score.
    """
    bands = thresholds or DEFAULT_THRESHOLDS

    matched_band = "very_high"  # safe default if nothing matches
    matched_range: tuple[float, float] = (0.80, 1.01)

    for band_name, (lo, hi) in bands.items():
        if lo <= score < hi:
            matched_band = band_name
            matched_range = (lo, hi)
            break

    return {
        "risk_band":       matched_band,
        "severity_label":  SEVERITY_LABELS.get(matched_band, matched_band),
        "threshold_range": list(matched_range),
        "band_reasoning":  BAND_DESCRIPTIONS.get(
            matched_band,
            "This score falls within the configured threshold band.",
        ),
    }


# ----------------------------------------------------------------
# Build the full interpreted risk dict for one risk type
# ----------------------------------------------------------------
def build_interpreted_risk(
    risk_name: str,
    score: float,
    reasons: list[str],
    phenotype_label: str,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """
    Combine the raw score, band classification, top contributors, and
    a plain-English context summary into a single structured object.
    """
    band_info = classify_risk_band(score, thresholds)

    # Limit contributors to the most relevant 3.
    top_contributors = [r for r in reasons if isinstance(r, str)][:3]

    context_summary = build_rule_based_context(
        risk_name, band_info, phenotype_label, top_contributors
    )

    return {
        "raw_probability":  round(score, 4),
        "risk_percent":     round(score * 100, 1),
        "risk_band":        band_info["risk_band"],
        "severity_label":   band_info["severity_label"],
        "threshold_range":  band_info["threshold_range"],
        "band_reasoning":   band_info["band_reasoning"],
        "top_contributors": top_contributors,
        "context_summary":  context_summary,
    }


# ----------------------------------------------------------------
# Deterministic rule-based context sentence
# ----------------------------------------------------------------
def build_rule_based_context(
    risk_name: str,
    band_info: dict[str, Any],
    phenotype_label: str,
    top_contributors: list[str],
) -> str:
    """
    Compose a plain-English, non-diagnostic context summary
    using only deterministic rules.
    """
    display_name = risk_name.replace("_", " ")
    band = band_info.get("risk_band", "unknown")
    severity = band_info.get("severity_label", band)

    # Build contributor clause
    if top_contributors:
        contrib_clause = (
            f"Key contributing factors include: "
            + "; ".join(f.rstrip(".") for f in top_contributors[:2])
            + "."
        )
    else:
        contrib_clause = "No dominant contributing factors were identified."

    # Phenotype addendum
    pheno_addendum = PHENOTYPE_CONTEXT.get(
        phenotype_label,
        "The assigned phenotype provides additional pattern context.",
    )

    return (
        f"This profile shows a {severity} pattern for {display_name}. "
        f"{contrib_clause} "
        f"{pheno_addendum}"
    )


# ----------------------------------------------------------------
# Optional Ollama wording enhancer
# Ollama is used only for non-diagnostic wording improvement.
# ----------------------------------------------------------------
def expand_reasoning_with_ollama(
    risk_name: str,
    interpreted_risk: dict[str, Any],
    phenotype_label: str,
    base_context: str,
) -> str:
    """
    Optional: call a local Ollama model to produce richer plain-English
    wording.  Falls back to base_context if Ollama is unavailable or fails.

    IMPORTANT constraints enforced via system prompt:
    - Must NOT diagnose, prescribe, or claim certainty.
    - Must NOT contradict the model score.
    - Must only explain, summarize, and improve wording.
    """
    system_prompt = (
        "You are a health-literacy assistant for a wellness app. "
        "Your job is to explain model outputs in plain English. "
        "You MUST NOT diagnose any disease. "
        "You MUST NOT prescribe or recommend any medication or treatment. "
        "You MUST NOT claim certainty or contradict the provided probability score. "
        "You MUST only clarify terminology, summarize contributors, and "
        "provide brief, non-alarmist educational context. "
        "Keep your response to 2–3 sentences."
    )

    user_prompt = (
        f"Risk type: {risk_name.replace('_', ' ')}\n"
        f"Probability score: {interpreted_risk['raw_probability']} "
        f"({interpreted_risk['risk_percent']}%)\n"
        f"Risk band: {interpreted_risk['risk_band']}\n"
        f"Top contributing factors: {', '.join(interpreted_risk['top_contributors'])}\n"
        f"Phenotype pattern: {phenotype_label}\n\n"
        f"Base context: {base_context}\n\n"
        "Please provide a brief, plain-English, non-diagnostic wellness-tool "
        "explanation for this risk pattern."
    )

    try:
        result = subprocess.run(
            ["ollama", "run", OLLAMA_MODEL],
            input=f"<<SYS>>{system_prompt}<</SYS>>\n{user_prompt}",
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = result.stdout.strip()
        if output:
            return output
    except Exception:
        pass  # Gracefully fall back to rule-based context

    return base_context


# ----------------------------------------------------------------
# LangGraph node
# ----------------------------------------------------------------
def risk_interpretation_agent(state: HealthState) -> dict:
    """
    Transforms raw probability scores from risk_scoring_agent into
    structured risk bands, severity labels, and enriched reasoning.

    This agent does NOT change probability scores — it only interprets them.
    """
    risk_scores: dict[str, float] = state.get("risk_scores", {}) or {}
    risk_reasoning: dict[str, list] = state.get("risk_reasoning", {}) or {}
    phenotype_label: str = str(state.get("phenotype_label", "")).strip()

    thresholds = DEFAULT_THRESHOLDS
    threshold_config: dict = {
        band: {"low": lo, "high": hi}
        for band, (lo, hi) in thresholds.items()
    }

    interpreted_risks: dict[str, Any] = {}
    llm_enhanced_reasoning: dict[str, str] = {}
    interpretation_notes: list[str] = []

    for risk_name, score in risk_scores.items():
        reasons: list[str] = risk_reasoning.get(risk_name, [])

        # Build deterministic interpretation.
        interpreted = build_interpreted_risk(
            risk_name=risk_name,
            score=float(score),
            reasons=reasons,
            phenotype_label=phenotype_label,
            thresholds=thresholds,
        )

        interpreted_risks[risk_name] = interpreted

        # Optionally enhance wording with Ollama.
        # Ollama support is optional and used only for wording enhancement.
        if USE_OLLAMA:
            enhanced = expand_reasoning_with_ollama(
                risk_name=risk_name,
                interpreted_risk=interpreted,
                phenotype_label=phenotype_label,
                base_context=interpreted["context_summary"],
            )
            llm_enhanced_reasoning[risk_name] = enhanced
            interpretation_notes.append(
                f"{risk_name}: Ollama wording enhancement applied."
            )
        else:
            llm_enhanced_reasoning[risk_name] = interpreted["context_summary"]

    interpretation_notes.append(
        f"risk_interpretation_agent: interpreted {len(risk_scores)} risk scores "
        f"using DEFAULT_THRESHOLDS. Ollama={'enabled' if USE_OLLAMA else 'disabled'}."
    )

    notes = list(state.get("notes", []))
    notes.append(
        "risk_interpretation_agent: probability scores preserved; "
        "threshold bands and context summaries added."
    )

    return {
        "interpreted_risks":     interpreted_risks,
        "llm_enhanced_reasoning": llm_enhanced_reasoning,
        "threshold_config":      threshold_config,
        "interpretation_notes":  interpretation_notes,
        "notes":                 notes,
    }
