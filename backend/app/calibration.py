"""Calibrated verdict and dual-threat ensemble logic for CIVICAL.

Combines face-manipulation deepfake detectors (XceptionNet + EfficientNet-B4)
with full-scene AI-generated image detection (SwinV2 + SigLIP) and verified
metadata provenance cues.
"""

from __future__ import annotations

from typing import Any


DEFAULT_THRESHOLD = 50.0
DEFAULT_UNCERTAINTY_MARGIN = 15.0

# Weights anchored to observed UADFV video-level ROC-AUC (Xception 0.959, EfficientNet-B4 0.920)
XCEPTION_WEIGHT = 0.55
EFFICIENTNET_WEIGHT = 0.45


def calibrate_prediction(
    xception_pct: float | None = None,
    efficientnet_pct: float | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    uncertainty_margin: float = DEFAULT_UNCERTAINTY_MARGIN,
    ai_gen_pct: float | None = None,
    provenance_floor: float | None = None,
) -> dict[str, Any]:
    """Compute calibrated verdict across face-swap deepfake and AI-generation detectors."""
    threshold = max(5.0, min(95.0, float(threshold)))
    uncertainty_margin = max(2.0, min(30.0, float(uncertainty_margin)))

    face_score: float | None = None
    face_diff: float | None = None
    face_agreement = "No Face Signals"
    score_source = "hybrid_ensemble"

    if xception_pct is not None and efficientnet_pct is not None:
        face_score = (
            XCEPTION_WEIGHT * float(xception_pct)
            + EFFICIENTNET_WEIGHT * float(efficientnet_pct)
        )
        face_diff = abs(float(xception_pct) - float(efficientnet_pct))
        if face_diff <= 12.0:
            face_agreement = "Strong Agreement"
        elif face_diff <= 25.0:
            face_agreement = "Moderate Agreement"
        else:
            face_agreement = "Model Disagreement"
        score_source = "dual_model_ensemble"
    elif xception_pct is not None:
        face_score = float(xception_pct)
        face_agreement = "Single Model (XceptionNet)"
        score_source = "xception_only"
    elif efficientnet_pct is not None:
        face_score = float(efficientnet_pct)
        face_agreement = "Single Model (EfficientNet-B4)"
        score_source = "efficientnet_only"

    ai_val = float(ai_gen_pct) if ai_gen_pct is not None else None
    prov_val = float(provenance_floor) if provenance_floor is not None else None

    candidates = [v for v in (face_score, ai_val, prov_val) if v is not None]
    if not candidates:
        raise ValueError("At least one model score is required for calibration")

    ensemble = round(max(0.0, min(100.0, max(candidates))), 2)

    low_cutoff = max(0.0, threshold - uncertainty_margin)
    high_cutoff = min(100.0, threshold + uncertainty_margin)

    if ensemble >= high_cutoff:
        verdict = "Likely Fake"
        verdict_code = "fake"
    elif ensemble < low_cutoff:
        verdict = "Likely Real"
        verdict_code = "real"
    else:
        verdict = "Uncertain"
        verdict_code = "uncertain"

    binary_label = "Fake" if ensemble >= threshold else "Real"

    # Determine dominant threat / consensus label without mislabeling face-vs-diffusion complementarity
    face_flagged = face_score is not None and face_score >= threshold
    ai_flagged = ai_val is not None and ai_val >= threshold
    prov_flagged = prov_val is not None and prov_val >= threshold

    if face_score is not None and ai_val is not None:
        score_source = "hybrid_threat_ensemble"
        if prov_flagged and not face_flagged and not ai_flagged:
            threat_source = "AI Generator Metadata Provenance"
            agreement = "AI Provenance Confirmed"
        elif face_flagged and ai_flagged:
            threat_source = "Dual-Threat Consensus (Face + AI-Gen)"
            agreement = "Strong Threat Consensus"
        elif ai_flagged:
            threat_source = "AI-Generated Synthetic Image"
            agreement = "AI-Gen Detector Triggered"
        elif face_flagged:
            threat_source = "Face-Swap / Deepfake Signal"
            agreement = face_agreement
        else:
            threat_source = "Authentic Camera & Facial Signals"
            agreement = (
                "Authentic Consensus"
                if face_agreement != "Model Disagreement"
                else face_agreement
            )
    elif ai_val is not None:
        score_source = "ai_gen_detector"
        if prov_flagged and not ai_flagged:
            threat_source = "AI Generator Metadata Provenance"
            agreement = "AI Provenance Confirmed"
        elif ai_flagged:
            threat_source = "AI-Generated Synthetic Image"
            agreement = "AI-Gen SwinV2 + SigLIP"
        else:
            threat_source = "Likely Natural Photo"
            agreement = "AI-Gen SwinV2 + SigLIP"
    else:
        threat_source = (
            "Face-Swap / Deepfake Signal"
            if face_flagged
            else "Authentic Facial Signals"
        )
        agreement = face_agreement

    # Confidence computation: a clear high AI-gen or provenance detection has High confidence
    distance = abs(ensemble - threshold)
    triggered_by_ai_or_prov = (ai_val is not None and ai_val >= high_cutoff) or prov_flagged
    if triggered_by_ai_or_prov and verdict_code == "fake":
        confidence = "High"
    elif agreement == "Model Disagreement" and verdict_code == "uncertain":
        confidence = "Low"
    elif distance >= 25.0 and agreement != "Model Disagreement":
        confidence = "High"
    elif distance >= 12.0:
        confidence = "Moderate"
    else:
        confidence = "Low"

    return {
        "ensemble_fake_percentage": ensemble,
        "face_deepfake_percentage": round(face_score, 2) if face_score is not None else None,
        "ai_generated_percentage": round(ai_val, 2) if ai_val is not None else None,
        "binary_prediction": binary_label,
        "verdict": verdict,
        "verdict_code": verdict_code,
        "confidence": confidence,
        "model_agreement": agreement,
        "threat_source": threat_source,
        "model_score_gap": round(face_diff, 2) if face_diff is not None else None,
        "threshold": round(threshold, 1),
        "uncertainty_band": [round(low_cutoff, 1), round(high_cutoff, 1)],
        "score_source": score_source,
        "weights": {
            "XceptionNet": XCEPTION_WEIGHT,
            "EfficientNet-B4": EFFICIENTNET_WEIGHT,
        },
    }
