"""Robustness stress-testing utilities for CIVICAL deepfake detectors."""

from __future__ import annotations

import base64
from typing import Any, Callable

import cv2
import numpy as np

from .calibration import calibrate_prediction


def _encode_thumb(crop_bgr: np.ndarray) -> str:
    small = cv2.resize(crop_bgr, (144, 144), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _jpeg_roundtrip(crop_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return crop_bgr.copy()
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else crop_bgr.copy()


def _downscale_roundtrip(crop_bgr: np.ndarray, scale: float = 0.5) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    small = cv2.resize(
        crop_bgr,
        (max(16, int(w * scale)), max(16, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _gaussian_blur(crop_bgr: np.ndarray, sigma: float = 1.1) -> np.ndarray:
    return cv2.GaussianBlur(crop_bgr, (5, 5), sigma)


def _add_sensor_noise(crop_bgr: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, sigma, crop_bgr.shape).astype(np.float32)
    noisy = np.clip(crop_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def run_robustness_suite(
    crop_bgr: np.ndarray,
    *,
    score_fn: Callable[[np.ndarray], tuple[float, float]],
    threshold: float = 50.0,
) -> dict[str, Any]:
    """Evaluate detector stability across common social-media & sensor perturbations."""
    variants = [
        ("baseline", "Original (Baseline)", "Untouched aligned face crop", crop_bgr),
        ("jpeg_75", "Web JPEG (Q=75)", "Standard social media recompression", _jpeg_roundtrip(crop_bgr, 75)),
        ("jpeg_45", "Heavy JPEG (Q=45)", "Aggressive messaging compression", _jpeg_roundtrip(crop_bgr, 45)),
        ("resize_50", "Downscale 50%", "Resolution loss & bilinear upscale", _downscale_roundtrip(crop_bgr, 0.5)),
        ("blur", "Soft Blur (σ=1.1)", "Smoothing filter or mild defocus", _gaussian_blur(crop_bgr, 1.1)),
        ("noise", "Sensor Noise (σ=6)", "Low-light grain / screen recapture", _add_sensor_noise(crop_bgr, 6.0)),
    ]

    results: list[dict[str, Any]] = []
    baseline_ens = None
    baseline_verdict = None

    for key, label, desc, variant_crop in variants:
        x_pct, e_pct = score_fn(variant_crop)
        cal = calibrate_prediction(x_pct, e_pct, threshold=threshold)
        ens_pct = float(cal["ensemble_fake_percentage"])

        if baseline_ens is None:
            baseline_ens = ens_pct
            baseline_verdict = cal["verdict"]

        delta = round(ens_pct - baseline_ens, 2)
        results.append(
            {
                "key": key,
                "label": label,
                "description": desc,
                "xception_score": round(float(x_pct), 2),
                "efficientnet_score": round(float(e_pct), 2),
                "ensemble_score": ens_pct,
                "delta_from_baseline": delta,
                "verdict": cal["verdict"],
                "flipped_verdict": cal["verdict"] != baseline_verdict,
                "preview": _encode_thumb(variant_crop),
            }
        )

    deltas = [abs(r["delta_from_baseline"]) for r in results[1:]]
    max_shift = max(deltas) if deltas else 0.0
    mean_shift = float(np.mean(deltas)) if deltas else 0.0
    any_flip = any(r["flipped_verdict"] for r in results[1:])

    # Stability index: 100 means zero shift under perturbations
    stability_score = round(max(0.0, min(100.0, 100.0 - mean_shift * 2.0 - (15.0 if any_flip else 0.0))), 1)
    if stability_score >= 80.0 and not any_flip:
        stability_rating = "High Stability"
    elif stability_score >= 55.0:
        stability_rating = "Moderate Sensitivity"
    else:
        stability_rating = "Compression-Sensitive"

    return {
        "threshold": float(threshold),
        "baseline_verdict": baseline_verdict,
        "baseline_score": baseline_ens,
        "stability_score": stability_score,
        "stability_rating": stability_rating,
        "max_score_shift": round(max_shift, 2),
        "mean_score_shift": round(mean_shift, 2),
        "verdict_flipped": any_flip,
        "variants": results,
        "note": (
            "Measures how much the neural scores shift when the image undergoes JPEG compression, "
            "downscaling, smoothing, or noise. High shifts mean predictions rely heavily on fine pixel artifacts."
        ),
    }
