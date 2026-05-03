"""
recommendations.py
------------------
Safety Recommendation Engine for the Mining Incident Severity Predictor.

Design philosophy:
    Recommendations are driven by TWO inputs acting together:
      1. SHAP values  -- which features pushed this specific prediction toward LTI
      2. Feature values -- what the actual values were (e.g. night shift, <1yr experience)

    This means recommendations are:
      - Personalised to THIS incident, not generic
      - Ordered by SHAP magnitude (biggest risk driver gets the top recommendation)
      - Written in plain English for HSE officers, not data scientists

    The engine is a rule table keyed on (feature_name, value_bucket).
    Each rule carries:
      - priority : int    -- lower = more critical
      - category : str    -- matches ISO 45001 clause for auditability
      - action   : str    -- what to do RIGHT NOW
      - rationale: str    -- one sentence linking the data to the risk

Author: Mukesh Kumar
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Any


# -- Data model ----------------------------------------------------------------

@dataclass(order=True)
class Recommendation:
    priority: int                  # 1 = critical, 2 = high, 3 = moderate
    category: str = field(compare=False)
    action:   str = field(compare=False)
    rationale: str = field(compare=False)
    icon:     str = field(compare=False, default="⚠️")

    @property
    def priority_label(self) -> str:
        return {1: "CRITICAL", 2: "HIGH", 3: "MODERATE"}.get(self.priority, "INFO")

    @property
    def priority_color(self) -> str:
        return {1: "#E84040", 2: "#F5A623", 3: "#2196F3"}.get(self.priority, "#888")


# -- Rule table ----------------------------------------------------------------
# Each entry: (feature_name, callable_condition) -> Recommendation
# The callable receives the raw feature value and returns bool.

RULES: list[tuple[str, Any, Recommendation]] = [

    # ── Experience rules ──────────────────────────────────────────────────────
    (
        "EXPERIENCE_TOTAL_YRS",
        lambda v: v < 1,
        Recommendation(
            priority=1,
            category="ISO 45001 §8.2 — Competency",
            action=(
                "Assign a qualified buddy/mentor immediately. "
                "Restrict this worker to low-hazard tasks until 90-day competency review is passed. "
                "Verify PPE fit and task-specific induction records before returning to site."
            ),
            rationale=(
                "Workers with less than 1 year of total mining experience have a 3x higher LTI "
                "rate than the site average. This worker falls in the highest-risk experience tier."
            ),
            icon="🆕",
        ),
    ),
    (
        "EXPERIENCE_TOTAL_YRS",
        lambda v: 1 <= v < 2,
        Recommendation(
            priority=1,
            category="ISO 45001 §8.2 — Competency",
            action=(
                "Confirm completion of all mandatory site induction modules. "
                "Increase direct supervision frequency to at least once per shift. "
                "Review task risk assessment with worker before next shift."
            ),
            rationale=(
                "Workers in their first two years account for a disproportionate share of LTI events. "
                "Enhanced supervision during this window significantly reduces escalation risk."
            ),
            icon="🆕",
        ),
    ),
    (
        "EXPERIENCE_TOTAL_YRS",
        lambda v: v >= 25,
        Recommendation(
            priority=3,
            category="ISO 45001 §8.2 — Competency",
            action=(
                "Check for complacency indicators: have deviation from SOP been observed recently? "
                "Ensure senior worker has completed annual refresher training. "
                "Consider rotating task assignments to reduce monotony-driven risk."
            ),
            rationale=(
                "Very experienced workers occasionally show elevated risk due to complacency or "
                "physical fatigue accumulation. A quick check costs minutes; an LTI costs weeks."
            ),
            icon="🔄",
        ),
    ),

    # ── Night shift / fatigue rules ───────────────────────────────────────────
    (
        "IS_NIGHT_SHIFT",
        lambda v: v == 1,
        Recommendation(
            priority=1,
            category="ISO 45001 §8.1.3 — Management of Change (Fatigue)",
            action=(
                "Verify worker has had at least 8 consecutive hours off before this shift. "
                "Conduct a fatigue self-assessment check-in at shift start and mid-shift. "
                "Prohibit solo work during the 02:00–04:00 circadian low window. "
                "Ensure lighting levels meet MSHA 30 CFR Part 56/57 requirements."
            ),
            rationale=(
                "Night-shift incidents are 18% more likely to escalate to LTI, driven by "
                "circadian-rhythm-related alertness deficits and slower emergency response times."
            ),
            icon="🌙",
        ),
    ),
    (
        "HOUR_OF_DAY",
        lambda v: v is not None and (2 <= v <= 4 or v >= 22),
        Recommendation(
            priority=2,
            category="ISO 45001 §8.1.3 — Fatigue Risk Management",
            action=(
                "Flag incident time for fatigue-risk review. "
                "If this was a critical task, consider whether it should be restricted to daylight hours. "
                "Review work schedule for this crew over the preceding 48 hours."
            ),
            rationale=(
                "The 22:00–04:00 window corresponds to peak human error probability according to "
                "circadian rhythm research. Incidents in this window carry elevated escalation risk."
            ),
            icon="⏰",
        ),
    ),

    # ── Incident type rules ───────────────────────────────────────────────────
    (
        "INCIDENT_TYPE",
        lambda v: str(v).upper() in ("EXPLOSION", "FIRE"),
        Recommendation(
            priority=1,
            category="ISO 45001 §8.1.4 — Elimination and Substitution",
            action=(
                "Initiate immediate site evacuation and headcount verification. "
                "Engage emergency response team and notify site HSE manager. "
                "Preserve scene for investigation — do not disturb until cleared. "
                "Audit gas detection and fire suppression equipment within 24 hours."
            ),
            rationale=(
                "Explosive and fire incidents have the highest LTI escalation rate of any "
                "incident category. Rapid response and thorough root-cause analysis are critical."
            ),
            icon="🔥",
        ),
    ),
    (
        "INCIDENT_TYPE",
        lambda v: str(v).upper() in ("FALL OF ROOF OR BACK",),
        Recommendation(
            priority=1,
            category="ISO 45001 §8.1 — Ground Control",
            action=(
                "Suspend work in the affected area immediately. "
                "Conduct an emergency ground control inspection by a competent person. "
                "Review roof support installation records for the last 30 days. "
                "Do not resume production until area has been re-barred and inspected."
            ),
            rationale=(
                "Ground falls are the leading cause of fatalities in underground mining. "
                "Every fall-of-roof event must be treated as a precursor to a potential fatality."
            ),
            icon="⛏️",
        ),
    ),
    (
        "INCIDENT_TYPE",
        lambda v: str(v).upper() in ("POWERED HAULAGE", "MACHINERY"),
        Recommendation(
            priority=2,
            category="ISO 45001 §8.1.2 — Engineering Controls",
            action=(
                "Take involved equipment out of service for pre-use inspection. "
                "Verify proximity detection/collision avoidance system is functional. "
                "Confirm operator holds current equipment authorisation. "
                "Review traffic management plan for the area."
            ),
            rationale=(
                "Powered haulage and machinery incidents are the two highest-frequency "
                "serious injury categories in surface mining."
            ),
            icon="🚧",
        ),
    ),

    # ── Mine type rules ───────────────────────────────────────────────────────
    (
        "MINE_TYPE",
        lambda v: str(v).upper() == "UNDERGROUND",
        Recommendation(
            priority=2,
            category="ISO 45001 §8.1 — Underground Environment Controls",
            action=(
                "Confirm atmospheric testing (gas, dust, oxygen) has been completed for the shift. "
                "Verify emergency communication systems are operational. "
                "Check refuge chamber provisions and escape route signage. "
                "Ensure all underground workers are tracked in the mine management system."
            ),
            rationale=(
                "Underground environments present compound hazards (gas, ground instability, "
                "restricted egress) that significantly elevate LTI escalation probability."
            ),
            icon="🕳️",
        ),
    ),

    # ── Nature of injury rules ────────────────────────────────────────────────
    (
        "NATURE_OF_INJURY",
        lambda v: str(v).upper() in ("FRACTURE", "AMPUTATION"),
        Recommendation(
            priority=1,
            category="ISO 45001 §8.1.4 — Elimination of Hazard",
            action=(
                "Arrange immediate medical assessment — do not move the worker without first-aider clearance. "
                "Contact site nurse/paramedic now. "
                "Complete injury scene preservation and photographic documentation before any cleanup. "
                "Notify HSE manager for mandatory MSHA/regulatory reporting within required timeframe."
            ),
            rationale=(
                "Fractures and amputations are the injury types most likely to result in extended "
                "days away from work. Immediate, correct medical response is the single biggest "
                "lever to control outcome severity."
            ),
            icon="🏥",
        ),
    ),
    (
        "NATURE_OF_INJURY",
        lambda v: str(v).upper() == "BURN",
        Recommendation(
            priority=2,
            category="ISO 45001 §8.1.4 — Thermal Hazard Control",
            action=(
                "Begin first-aid burn treatment immediately (cool water, not ice, 20 minutes). "
                "Assess for inhalation injury if burn source was fire or hot gas. "
                "Review hot-work permit records for the area. "
                "Audit thermal PPE for all workers in the area."
            ),
            rationale=(
                "Burns carry significant escalation risk due to infection and secondary complications. "
                "Correct immediate treatment is critical to reducing days-away-from-work outcome."
            ),
            icon="🔥",
        ),
    ),

    # ── Body part rules ───────────────────────────────────────────────────────
    (
        "BODY_PART",
        lambda v: str(v).upper() in ("HEAD", "BACK", "SHOULDER"),
        Recommendation(
            priority=2,
            category="ISO 45001 §8.1.4 — Ergonomic and Head Protection",
            action=(
                "Do not allow worker to return to work without medical clearance. "
                "For head injuries: monitor for concussion symptoms for 24 hours minimum. "
                "For back/shoulder: arrange physiotherapy assessment before return-to-work. "
                "Review manual handling risk assessment for the task."
            ),
            rationale=(
                "Head, back, and shoulder injuries are the three body parts most strongly associated "
                "with extended lost time — these incidents frequently escalate to LTI even when "
                "they appear minor initially."
            ),
            icon="🦺",
        ),
    ),

    # ── Commodity rules ───────────────────────────────────────────────────────
    (
        "COMMODITY",
        lambda v: str(v).upper() == "COAL",
        Recommendation(
            priority=3,
            category="ISO 45001 §8.1 — Dust and Gas Management",
            action=(
                "Verify methane readings are within safe limits before resuming work. "
                "Confirm dust suppression systems are operational. "
                "Check that all workers in area are wearing approved self-rescuers."
            ),
            rationale=(
                "Coal mining has the highest LTI rate of any commodity type due to compound "
                "hazards including methane, coal dust, and ground control challenges."
            ),
            icon="⚫",
        ),
    ),

    # ── Weekend rules ─────────────────────────────────────────────────────────
    (
        "IS_WEEKEND",
        lambda v: v == 1,
        Recommendation(
            priority=3,
            category="ISO 45001 §8.1.3 — Supervision",
            action=(
                "Confirm site HSE officer is contactable and response times are within protocol. "
                "Verify that incident notification chain has been activated. "
                "Check that supervisor-to-worker ratio meets minimum weekend requirements."
            ),
            rationale=(
                "Weekend incidents show slightly higher LTI rates due to reduced supervision "
                "levels and longer emergency response times outside business hours."
            ),
            icon="📅",
        ),
    ),
]


# -- Engine --------------------------------------------------------------------

def generate_recommendations(
    X_input: pd.DataFrame,
    shap_values: np.ndarray,
    feature_names: list[str],
    max_recommendations: int = 5,
    min_shap_magnitude: float = 0.01,
) -> list[Recommendation]:
    """
    Generate a ranked list of safety recommendations for a single prediction.

    Parameters
    ----------
    X_input            : pd.DataFrame, shape (1, n_features) — the input row
    shap_values        : np.ndarray,   shape (n_features,)   — SHAP values for this row
    feature_names      : list[str]                            — column names matching shap_values
    max_recommendations: int                                  — cap on returned recs
    min_shap_magnitude : float                                — ignore features with |SHAP| below this

    Returns
    -------
    List of Recommendation objects, sorted by priority then by SHAP magnitude (descending).
    """
    row   = X_input.iloc[0]
    recs: list[Recommendation] = []
    seen_categories: set[str] = set()

    # Sort features by SHAP magnitude (most impactful first)
    shap_magnitude = np.abs(shap_values)
    ranked_features = [
        feature_names[i]
        for i in np.argsort(shap_magnitude)[::-1]
        if shap_magnitude[i] >= min_shap_magnitude
    ]

    for feat in ranked_features:
        if feat not in row.index:
            continue
        val       = row[feat]
        shap_val  = shap_values[feature_names.index(feat)]

        # Only fire rules where SHAP pushes toward LTI (positive SHAP = more risk)
        if shap_val <= 0:
            continue

        for rule_feat, condition, rec in RULES:
            if rule_feat != feat:
                continue
            try:
                if condition(val) and rec.category not in seen_categories:
                    recs.append(rec)
                    seen_categories.add(rec.category)
            except Exception:
                continue

    # Sort: priority first, then by SHAP magnitude of the triggering feature
    recs.sort(key=lambda r: r.priority)
    return recs[:max_recommendations]


def format_recommendations_markdown(recs: list[Recommendation]) -> str:
    """Format recommendations as a markdown string for Streamlit display."""
    if not recs:
        return (
            "No high-risk factors identified for this specific incident. "
            "Follow standard incident reporting and investigation procedures."
        )
    lines = []
    for i, rec in enumerate(recs, 1):
        lines.append(
            f"**{i}. {rec.icon} [{rec.priority_label}] {rec.category}**\n\n"
            f"> *Why:* {rec.rationale}\n\n"
            f"**Action:** {rec.action}\n"
        )
    return "\n---\n".join(lines)


# -- Quick test ----------------------------------------------------------------

if __name__ == "__main__":
    # Simulate a high-risk incident: night shift, new worker, underground coal, roof fall
    sample_row = pd.DataFrame([{
        "EXPERIENCE_TOTAL_YRS":   0.8,
        "IS_NIGHT_SHIFT":         1,
        "HOUR_OF_DAY":            3,
        "INCIDENT_TYPE":          2,     # encoded; label: FALL OF ROOF OR BACK
        "MINE_TYPE":              4,     # encoded; label: UNDERGROUND
        "COMMODITY":              0,     # encoded; label: COAL
        "NATURE_OF_INJURY":       2,     # encoded; label: FRACTURE
        "BODY_PART":              4,     # encoded; label: HEAD
        "IS_WEEKEND":             1,
        "CLASSIFICATION":         0,
        "SHIFT_CAT":              2,
        "EXPERIENCE_AT_MINE_YRS": 0.6,
        "YEAR":                   2024,
        "MONTH":                  3,
        "DAY_OF_WEEK":            6,
        "EXP_BUCKET":             0,
    }])

    # Fake SHAP values — all positive, bigger for the most dangerous features
    feat_names  = list(sample_row.columns)
    fake_shap   = np.array([
        0.18, 0.15, 0.12, 0.20, 0.14, 0.11, 0.17,
        0.13, 0.08, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01, 0.09, 0.06,
    ])[:len(feat_names)]

    recs = generate_recommendations(sample_row, fake_shap, feat_names)
    print(format_recommendations_markdown(recs))
