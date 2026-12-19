"""Calibrated verdict and dual-threat ensemble logic for CIVICAL.

Combines face-manipulation deepfake detectors (XceptionNet + EfficientNet-B4)
with full-scene AI-generated image detection (SwinV2 + SigLIP) and verified
metadata provenance cues while guarding against single-model false positives on
authentic camera photographs.
"""

from __future__ import annotations

import math
from typing import Any


DEFAULT_THRESHOLD = 50.0
DEFAULT_UNCERTAINTY_MARGIN = 15.0

# Validation-calibrated face CNN blend (XceptionNet 0.4103 + EfficientNet-B4 0.3101 log-odds share)
XCEPTION_WEIGHT = 0.57
EFFICIENTNET_WEIGHT = 0.43

HYBRID_FACE_LOGIT_WEIGHT = 0.58
HYBRID_AIGEN_LOGIT_WEIGHT = 0.76
HYBRID_LOGIT_BIAS = -0.12


def _pct_to_logit(pct: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, pct / 100.0))
    return math.log(p / (1.0 - p))


def _logit_to_pct(z: float) -> float:
    z = max(-20.0, min(20.0, z))
    return 100.0 / (1.0 + math.exp(-z))


def calibrate_prediction(
    xception_pct: float | None = None,
    efficientnet_pct: float | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    uncertainty_margin: float = DEFAULT_UNCERTAINTY_MARGIN,
    ai_gen_pct: float | None = None,
    provenance_floor: float | None = None,
    swinv2_pct: float | None = None,
    has_camera_exif: bool = False,
) -> dict[str, Any]:
    """Compute calibrated verdict across face-swap deepfake and AI-generation detectors."""
    threshold = max(5.0, min(95.0, float(threshold)))
    uncertainty_margin = max(2.0, min(30.0, float(uncertainty_margin)))

    ai_val = float(ai_gen_pct) if ai_gen_pct is not None else None
    prov_val = float(provenance_floor) if provenance_floor is not None else None
    swin_val = float(swinv2_pct) if swinv2_pct is not None else None

    face_score: float | None = None
    face_diff: float | None = None
    face_agreement = "No Face Signals"
    score_source = "hybrid_ensemble"

    if xception_pct is not None and efficientnet_pct is not None:
        x_val = float(xception_pct)
        e_val = float(efficientnet_pct)
        face_diff = abs(x_val - e_val)

        # Damp isolated EfficientNet-B4 real-portrait spikes when Xception and AI-gen say natural
        if x_val < 42.0 and e_val > 65.0 and (ai_val is None or ai_val < 45.0):
            face_score = 0.82 * x_val + 0.18 * e_val
        else:
            face_score = XCEPTION_WEIGHT * x_val + EFFICIENTNET_WEIGHT * e_val

        # Uncorroborated single-face-model spike stays Uncertain (never false Likely Fake)
        if min(x_val, e_val) < 42.0 and (ai_val is None or ai_val < 45.0) and face_score > 58.0:
            face_score = 58.0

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

    if face_score is not None and ai_val is not None:
        # Bayesian log-odds fusion across facial deepfake CNNs and full-scene AI-Gen ViTs
        fused_z = (
            HYBRID_FACE_LOGIT_WEIGHT * _pct_to_logit(face_score)
            + HYBRID_AIGEN_LOGIT_WEIGHT * _pct_to_logit(ai_val)
            + HYBRID_LOGIT_BIAS
        )
        ensemble_raw = _logit_to_pct(fused_z)

        # Preserve strong localized face-swap detection when both face CNNs strongly agree
        if (
            xception_pct is not None
            and efficientnet_pct is not None
            and min(float(xception_pct), float(efficientnet_pct)) >= 72.0
        ):
            ensemble_raw = max(ensemble_raw, 0.90 * face_score)

        # Preserve strong full-scene generative detection when AI-Gen ViTs are decisive
        if ai_val >= 86.0 and face_score >= 38.0:
            ensemble_raw = max(ensemble_raw, 0.92 * ai_val)

        if prov_val is not None:
            ensemble_raw = max(ensemble_raw, prov_val)
        ensemble = round(max(0.0, min(100.0, ensemble_raw)), 2)
    else:
        candidates = [v for v in (face_score, ai_val, prov_val) if v is not None]
        if not candidates:
            raise ValueError("At least one model score is required for calibration")
        ensemble = round(max(0.0, min(100.0, max(candidates))), 2)

    cross_disagreement = False
    if (
        face_score is not None
        and face_score < 22.0
        and swin_val is not None
        and swin_val < 40.0
        and (ai_val is None or ai_val < 65.0)
        and prov_val is None
        and ensemble > 56.0
    ):
        # Authentic face consensus + SwinV2 natural overrides borderline uncertainty
        ensemble = 56.0
        cross_disagreement = True

    face_flagged_raw = face_score is not None and face_score >= threshold
    ai_flagged_raw = ai_val is not None and ai_val >= threshold
    prov_flagged = prov_val is not None and prov_val >= threshold

    # Verified smartphone/DSLR hardware Make+Model EXIF (without AI markers) nudges
    # borderline uncorroborated scores toward natural unless strong consensus flags fake
    camera_prior_applied = False
    if (
        has_camera_exif
        and not prov_flagged
        and not (face_flagged_raw and ai_flagged_raw)
        and ensemble < 78.0
    ):
        ensemble = round(max(0.0, ensemble - 10.0), 2)
        camera_prior_applied = True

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

    face_flagged = face_score is not None and face_score >= threshold and ensemble >= threshold
    ai_flagged = ai_val is not None and ai_val >= threshold and ensemble >= threshold

    if face_score is not None and ai_val is not None:
        score_source = "hybrid_threat_ensemble"
        if cross_disagreement:
            threat_source = "Mixed Signals (Authentic Face vs AI-Gen Spike)"
            agreement = "Authentic Face vs AI-Gen Disagreement"
        elif prov_flagged and not face_flagged and not ai_flagged:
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
            threat_source = (
                "Authentic Camera EXIF & Facial Signals"
                if camera_prior_applied
                else "Authentic Camera & Facial Signals"
            )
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

    distance = abs(ensemble - threshold)
    triggered_by_ai_or_prov = (
        (ai_val is not None and ai_val >= high_cutoff and not cross_disagreement)
        or prov_flagged
    )
    if triggered_by_ai_or_prov and verdict_code == "fake":
        confidence = "High"
    elif (
        agreement in {"Model Disagreement", "Authentic Face vs AI-Gen Disagreement"}
        and verdict_code == "uncertain"
    ):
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
