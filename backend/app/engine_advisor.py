"""Behavior-based AI engine advisor for CIVICAL.

Analyzes fast visual, structural, facial, and metadata signals of an uploaded
photo (~50-150ms) and recommends the optimal CIVICAL detection engine
('ensemble', 'ai_gen', 'xception', or 'efficientnet') with human-readable reasons.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .forensics import inspect_metadata

ENGINE_META: dict[str, dict[str, str]] = {
    "ensemble": {
        "label": "Hybrid Ensemble (Deepfake + AI-Gen)",
        "short": "Hybrid Ensemble",
        "specialty": "Best all-round protection combining facial deepfake CNNs, full-scene Vision Transformers, and metadata provenance.",
    },
    "ai_gen": {
        "label": "AI-Gen Detector (SwinV2 + SigLIP)",
        "short": "AI-Gen (SwinV2 + SigLIP)",
        "specialty": "Purpose-built for full-scene diffusion portraits, Flux/SDXL/Midjourney art, and images without clear human faces.",
    },
    "xception": {
        "label": "XceptionNet (Facial Manipulation Specialist)",
        "short": "XceptionNet",
        "specialty": "Specialized CNN focused on subtle face-swap blending boundaries, eye/mouth warps, and aligned portrait texture shifts.",
    },
    "efficientnet": {
        "label": "EfficientNet-B4 (Multi-Scale Face Inspector)",
        "short": "EfficientNet-B4",
        "specialty": "Fast compound-scaled CNN tuned for recompressed portraits, video frames, and multi-scale deepfake cues.",
    },
}


def _estimate_face_behavior(
    image: np.ndarray,
    mtcnn_detector: Any | None = None,
    haar_detector: Any | None = None,
) -> dict[str, Any]:
    h, w = image.shape[:2]
    scale = min(1.0, 720.0 / max(h, w))
    small = (
        cv2.resize(
            image,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else image
    )
    sh, sw = small.shape[:2]
    total_area = float(max(1, sh * sw))

    boxes_xywh: list[tuple[float, float, float, float, float]] = []
    detector_used = "haar"

    if mtcnn_detector is not None:
        try:
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            boxes, confs = mtcnn_detector.detect(rgb)
            if boxes is not None and confs is not None:
                for box, conf in zip(boxes, confs):
                    if conf is None or not np.isfinite(conf) or conf < 0.85:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box]
                    bw = max(0.0, x2 - x1)
                    bh = max(0.0, y2 - y1)
                    if bw > 8 and bh > 8:
                        boxes_xywh.append((x1, y1, bw, bh, float(conf)))
            detector_used = "mtcnn"
        except Exception:
            boxes_xywh = []

    if not boxes_xywh and haar_detector is not None:
        try:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            detected = haar_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36)
            )
            for x, y, bw, bh in detected:
                boxes_xywh.append((float(x), float(y), float(bw), float(bh), 0.80))
            detector_used = "haar"
        except Exception:
            pass

    boxes_xywh.sort(key=lambda b: b[2] * b[3], reverse=True)
    face_count = len(boxes_xywh)

    primary_area_ratio = 0.0
    border_texture_delta = 0.0
    face_smoothness = 0.0

    gray_full = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    global_lap = float(cv2.Laplacian(gray_full, cv2.CV_64F).var())
    blurred = cv2.GaussianBlur(gray_full.astype(np.float32), (5, 5), 1.0)
    noise_std = float(np.std(gray_full.astype(np.float32) - blurred))

    if face_count > 0:
        x, y, bw, bh, _ = boxes_xywh[0]
        primary_area_ratio = (bw * bh) / total_area
        ix1 = max(0, int(round(x)))
        iy1 = max(0, int(round(y)))
        ix2 = min(sw, int(round(x + bw)))
        iy2 = min(sh, int(round(y + bh)))
        face_roi = gray_full[iy1:iy2, ix1:ix2]
        if face_roi.size >= 100:
            face_lap = float(cv2.Laplacian(face_roi, cv2.CV_64F).var())
            # Normalized smoothness heuristic: lower Laplacian relative to noise -> smoother synthetic skin
            face_smoothness = float(np.clip(1.0 - (face_lap / 450.0), 0.0, 1.0))
            # Compare inner face region vs expanded head/background ring
            pad_x = int(bw * 0.35)
            pad_y = int(bh * 0.35)
            ox1 = max(0, ix1 - pad_x)
            oy1 = max(0, iy1 - pad_y)
            ox2 = min(sw, ix2 + pad_x)
            oy2 = min(sh, iy2 + pad_y)
            outer_roi = gray_full[oy1:oy2, ox1:ox2]
            if outer_roi.size > face_roi.size:
                outer_lap = float(cv2.Laplacian(outer_roi, cv2.CV_64F).var())
                border_texture_delta = abs(face_lap - outer_lap) / max(15.0, max(face_lap, outer_lap))

    return {
        "face_count": face_count,
        "primary_area_ratio": round(primary_area_ratio, 4),
        "global_sharpness": round(global_lap, 2),
        "noise_std": round(noise_std, 2),
        "face_smoothness": round(face_smoothness, 3),
        "border_texture_delta": round(border_texture_delta, 3),
        "detector_used": detector_used,
    }


def advise_ai_engine(
    image: np.ndarray,
    data: bytes,
    mtcnn_detector: Any | None = None,
    haar_detector: Any | None = None,
    metadata: dict[str, Any] | None = None,
    ai_gen_available: bool = True,
) -> dict[str, Any]:
    """Recommend the best CIVICAL engine based on photo visual + metadata behavior."""
    h, w = image.shape[:2]
    meta = metadata or inspect_metadata(data)
    has_ai_marker = bool(meta.get("has_ai_provenance_marker"))
    has_camera_exif = bool(meta.get("has_camera_exif"))
    exif = meta.get("exif") or {}
    camera_parts = [str(exif.get(k)).strip() for k in ("Make", "Model") if exif.get(k)]
    camera_summary = " ".join(camera_parts) if camera_parts else None

    face_stats = _estimate_face_behavior(
        image, mtcnn_detector=mtcnn_detector, haar_detector=haar_detector
    )
    face_count = face_stats["face_count"]
    area_ratio = face_stats["primary_area_ratio"]
    sharpness = face_stats["global_sharpness"]
    noise_std = face_stats["noise_std"]
    smoothness = face_stats["face_smoothness"]
    border_delta = face_stats["border_texture_delta"]

    file_kb = round(len(data) / 1024.0, 1)
    aspect_square_like = 0.85 <= (w / max(1, h)) <= 1.18
    low_res_or_compressed = min(h, w) <= 384 or (noise_std < 3.0 and sharpness < 90.0)

    if face_count == 0:
        scene_type = "Non-Face / General Scene"
    elif face_count >= 2:
        scene_type = f"Group / Multi-Person Photo ({face_count} faces)"
    elif area_ratio >= 0.20:
        scene_type = "Close-Up Portrait"
    else:
        scene_type = "Environmental / Framed Portrait"

    reasons: list[str] = []
    confidence = "High"
    recommended = "ensemble"
    recommended_detector = "mtcnn"

    if has_ai_marker and ai_gen_available:
        recommended = "ai_gen"
        reasons.append("AI generator metadata or chunk signature detected (e.g., Diffusion / XMP / C2PA).")
        reasons.append("AI-Gen Detector (SwinV2 + SigLIP) inspects the entire synthesized canvas plus provenance cues.")
        if face_count > 0:
            reasons.append("Face region present — Hybrid Ensemble is also suitable if you want face Grad-CAM overlays.")
    elif face_count == 0 or area_ratio < 0.02:
        if ai_gen_available:
            recommended = "ai_gen"
            reasons.append(
                "No prominent human face detected — face-swap CNNs are skipped on non-face scenes."
            )
            reasons.append(
                "AI-Gen Detector (SwinV2 + SigLIP) analyzes global lighting, frequency textures, and diffusion synthesis patterns."
            )
        else:
            recommended = "ensemble"
            reasons.append("No human face detected; Hybrid mode falls back to forensic ELA/FFT analysis.")
    elif has_camera_exif and face_count >= 1:
        recommended = "ensemble"
        reasons.append(
            f"Verified camera hardware EXIF found ({camera_summary or 'Camera metadata present'})."
        )
        reasons.append(
            "Hybrid Ensemble pairs dual face-swap CNNs with SwinV2+SigLIP and camera provenance guards to prevent false alarms."
        )
        if face_count >= 2:
            recommended_detector = "mtcnn"
            reasons.append("Multiple faces detected — MTCNN 5-landmark alignment ensures each face is scanned cleanly.")
    elif face_count == 1 and aspect_square_like and area_ratio >= 0.22 and border_delta >= 0.34 and not has_camera_exif:
        recommended = "ensemble"
        confidence = "Medium"
        reasons.append(
            f"Tight portrait framing ({round(area_ratio * 100)}% face area) with noticeable face-vs-background texture shift ({border_delta:.2f})."
        )
        reasons.append(
            "Hybrid Ensemble fuses XceptionNet boundary Grad-CAM with EfficientNet-B4, SwinV2, and SigLIP instead of relying on a single CNN."
        )
    elif face_count == 1 and smoothness >= 0.72 and noise_std <= 3.6 and ai_gen_available and not has_camera_exif:
        recommended = "ai_gen" if area_ratio < 0.16 else "ensemble"
        confidence = "Medium"
        reasons.append(
            f"Ultra-smooth skin/surface gradient (smoothness {smoothness:.2f}, low sensor grain) without camera EXIF."
        )
        reasons.append(
            "Hybrid Ensemble combines Diffusion ViTs (SwinV2 + SigLIP) with facial CNNs to catch diffusion portraits reliably."
            if recommended == "ensemble"
            else "AI-Gen Detector catches generative skin diffusion patterns across the whole composition."
        )
    elif face_count == 1 and low_res_or_compressed and min(h, w) <= 360:
        recommended = "ensemble"
        confidence = "Medium"
        reasons.append(
            f"Compact/recompressed portrait ({w}x{h}) benefits from cross-architecture consensus."
        )
        reasons.append(
            "Hybrid Ensemble pairs EfficientNet-B4 with XceptionNet and SwinV2+SigLIP to curb single-backbone false positives on compressed photos."
        )
    else:
        recommended = "ensemble"
        if face_count >= 2:
            reasons.append(f"Multi-face photo ({face_count} detected faces) benefits from cross-model ensemble fusion.")
        else:
            reasons.append(
                f"Standard portrait ({w}x{h}, sharpness {sharpness:.0f}) — Hybrid Ensemble delivers the highest balanced accuracy."
            )
        reasons.append(
            "Fuses XceptionNet, EfficientNet-B4, SwinV2, SigLIP, and EXIF provenance instead of relying on a single backbone."
        )

    if face_count == 1 and area_ratio >= 0.25 and not aspect_square_like:
        recommended_detector = "mtcnn"

    alternatives = [
        {"id": key, **ENGINE_META[key]}
        for key in ("ensemble", "ai_gen", "xception", "efficientnet")
        if key != recommended
    ]

    return {
        "recommended_engine": recommended,
        "engine_label": ENGINE_META[recommended]["label"],
        "engine_short": ENGINE_META[recommended]["short"],
        "engine_specialty": ENGINE_META[recommended]["specialty"],
        "recommended_detector": recommended_detector,
        "confidence": confidence,
        "reasons": reasons,
        "photo_behavior": {
            "scene_type": scene_type,
            "dimensions": f"{w} x {h}",
            "width": w,
            "height": h,
            "file_size_kb": file_kb,
            "faces_detected": face_stats["face_count"],
            "face_area_ratio": face_stats["primary_area_ratio"],
            "sharpness_score": face_stats["global_sharpness"],
            "noise_std": face_stats["noise_std"],
            "skin_smoothness": face_stats["face_smoothness"],
            "border_texture_delta": face_stats["border_texture_delta"],
            "has_camera_exif": has_camera_exif,
            "camera_summary": camera_summary,
            "has_ai_provenance_marker": has_ai_marker,
            "compression_profile": "Compact / Recompressed" if low_res_or_compressed else "Standard / High Detail",
        },
        "alternative_engines": alternatives,
    }
