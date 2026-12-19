"""CIVICAL AI Deepfake & Image Forensics Backend API."""

from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
try:
    from facenet_pytorch import MTCNN
except ImportError:
    from .mtcnn_vendor import MTCNN
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
import numpy as np
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
import torch

from .ai_gen_detector import (
    is_ai_gen_detector_available,
    is_low_memory_mode,
    predict_ai_generated,
    release_process_memory,
)
from .calibration import (
    DEFAULT_THRESHOLD,
    EFFICIENTNET_WEIGHT,
    XCEPTION_WEIGHT,
    calibrate_prediction,
)
from .dataset_service import (
    delete_custom_dataset,
    evaluate_dataset,
    evaluate_dataset_sample,
    finalize_dataset_evaluation,
    get_dataset_samples,
    get_last_evaluation_report,
    import_uploaded_files,
    import_zip_dataset,
    list_datasets,
    plan_dataset_evaluation,
    register_local_folder,
    resolve_sample_file,
)
from .engine_advisor import advise_ai_engine
from .forensics import analyze_image_forensics, inspect_metadata, strip_image_metadata
from .history import (
    clear_history,
    delete_history_entry,
    list_history,
    make_thumbnail_data_url,
    record_scan,
)
from .llm_copilot import (
    DEFAULT_GEMINI_MODEL,
    chat_copilot,
    generate_copilot_review,
    get_llm_status,
    save_gemini_key_to_env,
)
from .robustness import run_robustness_suite
from .url_fetcher import fetch_public_image_bytes


# -----------------------------
# Application configuration
# -----------------------------

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT = BACKEND_DIR.parent
_ROOT_TRAINING = ROOT / "DeepfakeBench" / "training"
_VENDOR_TRAINING = BACKEND_DIR / "dfb_vendor" / "training"
TRAINING = (
    _ROOT_TRAINING
    if (_ROOT_TRAINING / "networks" / "xception.py").is_file()
    else _VENDOR_TRAINING
)
XCEPTION_CHECKPOINT = BACKEND_DIR / "checkpoints" / "xception_best.pth"
EFFICIENTNET_CHECKPOINT = BACKEND_DIR / "checkpoints" / "effnb4_best.pth"

MAX_UPLOAD = 10 * 1024 * 1024
MAX_BATCH_FILES = 30
MAX_FACES = 5
IMAGE_SIZE = 256
MAX_VIDEO_BYTES = 30 * 1024 * 1024
MAX_VIDEO_SECONDS = 20

app = FastAPI(title="CIVICAL AI Detection & Forensics API", version="2.0.0")

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
EXTRA_CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
CORS_ORIGIN_REGEX = os.getenv(
    "CORS_ORIGIN_REGEX",
    r"^https://([a-zA-Z0-9-]+\.)?(vercel\.app|hf\.space|trycloudflare\.com|ngrok-free\.app)$",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=DEFAULT_CORS_ORIGINS + EXTRA_CORS_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX or None,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "Content-Disposition",
        "X-Clean-SHA256",
        "X-Original-SHA256",
        "X-Original-Bytes",
        "X-Clean-Bytes",
        "X-Removed-Exif-Count",
        "X-Removed-GPS",
        "X-Removed-Chunks-Count",
        "X-Verified-Clean",
        "X-Original-Format",
        "X-Clean-Format",
    ],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)

if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))


# -----------------------------
# Load pretrained XceptionNet
# -----------------------------

def _load_xception_model():
    source = TRAINING / "networks/xception.py"
    spec = importlib.util.spec_from_file_location("dfb_xception", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load Xception source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = {
        "mode": "original",
        "num_classes": 2,
        "inc": 3,
        "dropout": False,
    }
    net = module.Xception(config)
    checkpoint = torch.load(XCEPTION_CHECKPOINT, map_location="cpu", weights_only=True)
    weights = {
        key.removeprefix("backbone."): value
        for key, value in checkpoint.items()
        if key.startswith("backbone.")
    }
    if not weights:
        raise RuntimeError("No Xception backbone weights found")
    net.load_state_dict(weights, strict=True)
    return net


if is_low_memory_mode():
    try:
        torch.set_num_threads(int(os.getenv("CIVICAL_TORCH_THREADS", "2")))
    except Exception:
        pass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = _load_xception_model().to(device)
model.eval()

inference_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_comparison_efficientnet():
    """Load verified EfficientNet-B4 weights on CPU."""
    source = TRAINING / "networks" / "efficientnetb4.py"
    spec = importlib.util.spec_from_file_location("civical_comparison_b4", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("EfficientNet source not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = {
        "num_classes": 2,
        "inc": 3,
        "dropout": False,
        "mode": "Original",
        "pretrained": False,
    }
    efficientnet = module.EfficientNetB4(config)
    checkpoint = torch.load(EFFICIENTNET_CHECKPOINT, map_location="cpu", weights_only=True)
    weights = {
        key.removeprefix("backbone."): value
        for key, value in checkpoint.items()
        if key.startswith("backbone.")
    }
    if not weights:
        raise RuntimeError("EfficientNet weights missing")
    efficientnet.load_state_dict(weights, strict=True)
    efficientnet.eval()
    return efficientnet


def cleanup_low_memory() -> None:
    """Release cached auxiliary backbones and trim heap arenas on low-memory hosts."""
    if is_low_memory_mode():
        get_comparison_efficientnet.cache_clear()
        release_process_memory()


# -----------------------------
# Face detectors (Haar & MTCNN)
# -----------------------------

face_detector = None
if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
    _candidate = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if not _candidate.empty():
        face_detector = _candidate

mtcnn_detector = MTCNN(keep_all=True, min_face_size=40, device="cpu")

MTCNN_REFERENCE = np.array(
    [
        [30.2946, 51.6963],
        [65.5318, 51.5014],
        [48.0252, 71.7366],
        [33.5493, 92.3655],
        [62.7299, 92.2041],
    ],
    dtype=np.float32,
)
MTCNN_REFERENCE[:, 0] += 8
MTCNN_REFERENCE *= 256.0 / 112.0
MTCNN_REFERENCE = (MTCNN_REFERENCE + 256 * 0.15) / 1.30


# -----------------------------
# Image & model helpers
# -----------------------------

def encode_png(image: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("PNG encoding failed")
    value = base64.b64encode(encoded.tobytes()).decode("ascii")
    return "data:image/png;base64," + value


def encode_jpeg(image: np.ndarray, quality: int = 86) -> str:
    success, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not success:
        raise RuntimeError("JPEG encoding failed")
    value = base64.b64encode(encoded.tobytes()).decode("ascii")
    return "data:image/jpeg;base64," + value


def _validate_image_bytes(data: bytes) -> np.ndarray:
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="Maximum image size is 10 MB")
    valid_jpeg = data.startswith(b"\xff\xd8\xff")
    valid_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    valid_webp = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if not (valid_jpeg or valid_png or valid_webp):
        raise HTTPException(
            status_code=400,
            detail="Only valid JPG, PNG, and WEBP images are supported",
        )
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Cannot decode uploaded image")
    height, width = image.shape[:2]
    if height * width > 16_000_000:
        raise HTTPException(status_code=413, detail="Image resolution too large")
    return image


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _read_upload_bytes(file: UploadFile, max_bytes: int) -> bytes:
    try:
        return file.file.read(max_bytes + 1)
    finally:
        file.file.close()


def make_face_crop(image: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, list[int]]:
    height, width = image.shape[:2]
    side = int(max(w, h) * 1.5)
    cx = x + w // 2
    cy = y + h // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(width, cx + side // 2)
    y2 = min(height, cy + side // 2)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Invalid face crop")
    crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return crop, [x1, y1, x2, y2]


def preprocess(crop: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    array = rgb.astype(np.float32) / 255.0
    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)
    return tensor.to(device)


def make_gradcam(features: torch.Tensor, gradients: torch.Tensor, crop: np.ndarray) -> tuple[str | None, str | None]:
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * features).sum(dim=1))[0]
    cam = cam.detach().float().cpu().numpy()
    max_value = float(cam.max())
    if not np.isfinite(cam).all() or max_value <= 1e-8:
        return None, None
    cam = cam / max_value
    cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(crop, 0.60, heatmap, 0.40, 0)
    return encode_jpeg(heatmap), encode_jpeg(overlay)


def analyze_face(crop: np.ndarray, with_gradcam: bool = True) -> dict[str, Any]:
    tensor = preprocess(crop)
    if with_gradcam:
        with torch.enable_grad():
            logits, features = model(tensor)
            probabilities = torch.softmax(logits, dim=1)
            fake_score = float(probabilities[0, 1].detach().cpu())
            predicted_class = int(logits.argmax(dim=1).item())
            target_logit = logits[0, predicted_class]
            gradients = torch.autograd.grad(
                outputs=target_logit,
                inputs=features,
                retain_graph=False,
                create_graph=False,
            )[0]
            heatmap, overlay = make_gradcam(features.detach(), gradients.detach(), crop)
    else:
        with torch.inference_mode():
            logits, _ = model(tensor)
            probabilities = torch.softmax(logits, dim=1)
            fake_score = float(probabilities[0, 1].detach().cpu())
            predicted_class = int(logits.argmax(dim=1).item())
            heatmap, overlay = None, None

    return {
        "fake_class_score": round(fake_score, 4),
        "fake_class_percentage": round(fake_score * 100, 2),
        "model_predicted_class": predicted_class,
        "gradcam_target": "fake_class" if predicted_class == 1 else "real_class",
        "original_face": encode_jpeg(crop),
        "heatmap": heatmap,
        "gradcam_overlay": overlay,
    }


def analyze_efficientnet_face(crop: np.ndarray, with_gradcam: bool = False) -> dict[str, Any]:
    efficientnet = get_comparison_efficientnet()
    try:
        efficientnet.to(device)
        tensor = preprocess(crop)
        if with_gradcam:
            with torch.enable_grad():
                features = efficientnet.features(tensor)
                features.retain_grad()
                logits = efficientnet.classifier(features)
                probabilities = torch.softmax(logits, dim=1)
                fake_score = float(probabilities[0, 1].detach().cpu())
                predicted_class = int(logits.argmax(dim=1).item())
                target_logit = logits[0, predicted_class]
                gradients = torch.autograd.grad(
                    outputs=target_logit,
                    inputs=features,
                    retain_graph=False,
                    create_graph=False,
                )[0]
                heatmap, overlay = make_gradcam(features.detach(), gradients.detach(), crop)
        else:
            with torch.inference_mode():
                logits = efficientnet(tensor)
                probabilities = torch.softmax(logits, dim=1)
                fake_score = float(probabilities[0, 1].detach().cpu())
                predicted_class = int(logits.argmax(dim=1).item())
                heatmap, overlay = None, None

        return {
            "fake_class_score": round(fake_score, 4),
            "fake_class_percentage": round(fake_score * 100, 2),
            "model_predicted_class": predicted_class,
            "heatmap": heatmap,
            "gradcam_overlay": overlay,
        }
    finally:
        efficientnet.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()


def predict_efficientnet(aligned_face: np.ndarray) -> float:
    return float(analyze_efficientnet_face(aligned_face, with_gradcam=False)["fake_class_percentage"])


def _extract_faces_mtcnn(
    image: np.ndarray,
    max_faces: int = MAX_FACES,
) -> tuple[list[dict[str, Any]], int]:
    h, w = image.shape[:2]
    detect_scale = min(1.0, 1440.0 / max(h, w))
    detect_img = (
        cv2.resize(
            image,
            (max(1, int(round(w * detect_scale))), max(1, int(round(h * detect_scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if detect_scale < 1.0
        else image
    )
    rgb = cv2.cvtColor(detect_img, cv2.COLOR_BGR2RGB)
    boxes, confidences, landmarks = mtcnn_detector.detect(rgb, landmarks=True)
    if boxes is None or landmarks is None:
        return [], 0

    inv_scale = (1.0 / detect_scale) if detect_scale < 1.0 else 1.0
    candidates = []
    for box, confidence, points in zip(boxes, confidences, landmarks):
        if confidence is None or not np.isfinite(confidence) or confidence < 0.85:
            continue
        scaled_box = np.asarray(box, dtype=np.float32) * inv_scale
        scaled_pts = np.asarray(points, dtype=np.float32) * inv_scale
        x1, y1, x2, y2 = scaled_box
        area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
        if area <= 0:
            continue
        candidates.append((area, scaled_box, float(confidence), scaled_pts))

    candidates.sort(key=lambda item: item[0], reverse=True)
    extracted: list[dict[str, Any]] = []

    for _, box, confidence, points in candidates[:max_faces]:
        matrix, _ = cv2.estimateAffinePartial2D(
            np.asarray(points, dtype=np.float32),
            MTCNN_REFERENCE,
            method=cv2.LMEDS,
        )
        if matrix is None:
            continue
        aligned = cv2.warpAffine(
            image,
            matrix,
            (IMAGE_SIZE, IMAGE_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        x1, y1, x2, y2 = map(float, box)
        extracted.append(
            {
                "crop": aligned,
                "bounding_box": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "mtcnn_confidence": round(confidence, 4),
                "landmarks": [[round(float(px), 1), round(float(py), 1)] for px, py in points],
            }
        )

    return extracted, len(boxes)


def _extract_faces_haar(
    image: np.ndarray,
    max_faces: int = MAX_FACES,
) -> tuple[list[dict[str, Any]], int]:
    if face_detector is None:
        return _extract_faces_mtcnn(image, max_faces=max_faces)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detected = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(detected) == 0:
        return [], 0

    boxes = sorted(detected, key=lambda b: int(b[2]) * int(b[3]), reverse=True)
    extracted: list[dict[str, Any]] = []
    for box in boxes[:max_faces]:
        x, y, w, h = map(int, box)
        crop, crop_bounds = make_face_crop(image, x, y, w, h)
        extracted.append(
            {
                "crop": crop,
                "bounding_box": [x, y, w, h],
                "crop_bounds": crop_bounds,
            }
        )
    return extracted, len(boxes)


def _fallback_center_crop(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    square = image[y1 : y1 + side, x1 : x1 + side]
    return cv2.resize(square, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def _render_annotated_overview(
    image: np.ndarray,
    extracted: list[dict[str, Any]],
    face_results: list[dict[str, Any]],
) -> str | None:
    """Draw face bounding boxes, MTCNN landmarks, and verdict labels on the full image."""
    if not extracted or not face_results:
        return None
    canvas = image.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(max(h, w) / 400)))
    font_scale = max(0.48, min(0.95, max(h, w) / 1400))

    for item, res in zip(extracted, face_results):
        bx, by, bw, bh = [int(round(v)) for v in item["bounding_box"]]
        verdict = str((res.get("calibration") or {}).get("verdict", "")).lower()
        if "fake" in verdict:
            color = (59, 93, 184)  # BGR terracotta-coral
        elif "real" in verdict:
            color = (93, 110, 31)  # BGR botanical sage
        else:
            color = (31, 121, 183)  # BGR warm amber

        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w - 1, bx + bw), min(h - 1, by + bh)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        for lx, ly in item.get("landmarks") or []:
            cv2.circle(canvas, (int(round(lx)), int(round(ly))), max(2, thickness + 1), (255, 255, 255), -1)
            cv2.circle(canvas, (int(round(lx)), int(round(ly))), max(1, thickness), color, -1)

        score_val = res.get("ensemble_fake_percentage")
        if score_val is None:
            score_val = res.get("fake_class_percentage")
        label = f"Face {res.get('face_id', '?')} ({score_val:.1f}%)" if isinstance(score_val, (int, float)) else f"Face {res.get('face_id', '?')}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(canvas, (x1, ty - th - 8), (min(w - 1, x1 + tw + 12), ty + 4), color, -1)
        cv2.putText(canvas, label, (x1 + 6, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    max_dim = 800
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        canvas = cv2.resize(canvas, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return encode_jpeg(canvas, quality=85)


def _run_face_models(
    crop: np.ndarray,
    model_mode: str,
    threshold: float,
    with_gradcam: bool = True,
    ai_gen_pct: float | None = None,
    provenance_floor: float | None = None,
    swinv2_pct: float | None = None,
    has_camera_exif: bool = False,
) -> dict[str, Any]:
    x_res = None
    e_res = None

    if model_mode in {"xception", "ensemble", "both"}:
        x_res = analyze_face(crop, with_gradcam=with_gradcam)
    if model_mode in {"efficientnet", "ensemble", "both"}:
        e_res = analyze_efficientnet_face(crop, with_gradcam=with_gradcam)

    x_pct = x_res["fake_class_percentage"] if x_res else None
    e_pct = e_res["fake_class_percentage"] if e_res else None
    cal = calibrate_prediction(
        x_pct,
        e_pct,
        threshold=threshold,
        ai_gen_pct=ai_gen_pct,
        provenance_floor=provenance_floor,
        swinv2_pct=swinv2_pct,
        has_camera_exif=has_camera_exif,
    )

    primary_cam_heatmap = (
        (x_res or {}).get("heatmap") if x_res else (e_res or {}).get("heatmap")
    )
    primary_cam_overlay = (
        (x_res or {}).get("gradcam_overlay")
        if x_res
        else (e_res or {}).get("gradcam_overlay")
    )

    return {
        "fake_class_score": round(cal["ensemble_fake_percentage"] / 100.0, 4),
        "fake_class_percentage": cal["ensemble_fake_percentage"],
        "xception_fake_percentage": x_pct,
        "efficientnet_fake_percentage": e_pct,
        "original_face": encode_jpeg(crop),
        "heatmap": primary_cam_heatmap,
        "gradcam_overlay": primary_cam_overlay,
        "efficientnet_gradcam_overlay": (e_res or {}).get("gradcam_overlay"),
        "gradcam_target": (x_res or {}).get("gradcam_target") or (
            "fake_class" if cal["ensemble_fake_percentage"] >= threshold else "real_class"
        ),
        "calibration": cal,
    }


def _evaluate_single_dataset_image(image_path: Path, detector: str) -> dict[str, Any]:
    """Dataset evaluation callback running both XceptionNet and EfficientNet-B4."""
    raw_bytes = image_path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode dataset image")

    has_camera_exif = bool(inspect_metadata(raw_bytes).get("has_camera_exif"))
    with inference_lock:
        if detector == "haar":
            faces, _ = _extract_faces_haar(image, max_faces=1)
            face_method = "haar"
        else:
            faces, _ = _extract_faces_mtcnn(image, max_faces=1)
            face_method = "mtcnn"
            if not faces:
                faces, _ = _extract_faces_haar(image, max_faces=1)
                if faces:
                    face_method = "haar_fallback"

        if faces:
            crop = faces[0]["crop"]
        else:
            crop = _fallback_center_crop(image)
            face_method = "full_frame_fallback"

        x_res = analyze_face(crop, with_gradcam=False)
        e_score = predict_efficientnet(crop)
        if is_low_memory_mode():
            cleanup_low_memory()
        ai_res = (
            predict_ai_generated(image)
            if is_ai_gen_detector_available()
            else None
        )
        ai_gen_score = ai_res["ai_generated_percentage"] if ai_res else None
        swinv2_score = ai_res.get("swinv2_ai_percentage") if ai_res else None

    return {
        "xception_score": x_res["fake_class_percentage"],
        "efficientnet_score": e_score,
        "ai_gen_score": ai_gen_score,
        "swinv2_score": swinv2_score,
        "has_camera_exif": has_camera_exif,
        "face_method": face_method,
    }


# -----------------------------
# Health check
# -----------------------------

@app.get("/")
def root():
    return {
        "service": "CIVICAL AI Detection & Forensics API",
        "status": "running",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    datasets = list_datasets()
    history_info = list_history(limit=1)
    return {
        "status": "running",
        "model": "CIVICAL Hybrid (XceptionNet + EfficientNet-B4 + SwinV2/SigLIP AI-Gen)",
        "device": str(device),
        "ready": True,
        "gradcam_supported": True,
        "multi_face_supported": True,
        "efficientnet_available": EFFICIENTNET_CHECKPOINT.is_file(),
        "ai_gen_supported": is_ai_gen_detector_available(),
        "forensics_supported": True,
        "batch_supported": True,
        "ensemble_supported": True,
        "url_check_supported": True,
        "robustness_supported": True,
        "metadata_stripper_supported": True,
        "llm_copilot_supported": True,
        "llm_configured": get_llm_status()["configured"],
        "datasets_count": len(datasets),
        "history_count": history_info["summary"]["total"],
    }


# -----------------------------
# Legacy & upgraded image endpoints
# -----------------------------

@app.post("/api/detect/image")
def detect_image(file: UploadFile = File(...)):
    data = _read_upload_bytes(file, MAX_UPLOAD)
    image = _validate_image_bytes(data)

    try:
        with inference_lock:
            extracted, total_detected = _extract_faces_haar(image, max_faces=MAX_FACES)
            if not extracted:
                raise HTTPException(status_code=422, detail="No face detected")

            results = []
            for i, item in enumerate(extracted):
                prediction = analyze_face(item["crop"], with_gradcam=True)
                cal = calibrate_prediction(xception_pct=prediction["fake_class_percentage"])
                results.append(
                    {
                        "face_id": i + 1,
                        "bounding_box": item["bounding_box"],
                        "crop_bounds": item["crop_bounds"],
                        "calibration": cal,
                        **prediction,
                    }
                )

        first = results[0]
        try:
            record_scan(
                scan_type="image",
                filename=file.filename or "image",
                detector="Haar Cascade",
                model_mode="XceptionNet",
                fake_score=first["fake_class_percentage"],
                xception_score=first["fake_class_percentage"],
                verdict=first["calibration"]["verdict"],
                confidence=first["calibration"]["confidence"],
                faces_detected=total_detected,
                faces_analyzed=len(results),
                thumbnail=make_thumbnail_data_url(image),
            )
        except Exception:
            pass

        return {
            "status": "analysis_completed",
            "model": "DeepfakeBench Xception",
            "face_detector": "Haar Cascade",
            "device": str(device),
            "faces_detected": total_detected,
            "faces_analyzed": len(results),
            "analyzed_face": "largest",
            "fake_class_score": first["fake_class_score"],
            "fake_class_percentage": first["fake_class_percentage"],
            "classification": first["calibration"]["verdict"],
            "calibration": first["calibration"],
            "faces": results,
            "note": (
                "Top-level score represents the largest face. "
                "Grad-CAM highlights model-relevant regions, not verified manipulation locations."
            ),
            "warnings": (
                [f"Only the largest {MAX_FACES} faces were analyzed."]
                if total_detected > MAX_FACES
                else []
            ),
        }
    finally:
        cleanup_low_memory()


@app.post("/api/detect/image-mtcnn")
def detect_image_mtcnn(file: UploadFile = File(...)):
    data = _read_upload_bytes(file, MAX_UPLOAD)
    image = _validate_image_bytes(data)

    try:
        with inference_lock:
            extracted, total_detected = _extract_faces_mtcnn(image, max_faces=2)
            if total_detected == 0:
                raise HTTPException(status_code=422, detail="MTCNN found no faces")
            if not extracted:
                raise HTTPException(status_code=422, detail="No faces could be aligned")

            results = []
            for i, item in enumerate(extracted):
                prediction = analyze_face(item["crop"], with_gradcam=True)
                cal = calibrate_prediction(xception_pct=prediction["fake_class_percentage"])
                results.append(
                    {
                        "face_id": i + 1,
                        "bounding_box": item["bounding_box"],
                        "mtcnn_confidence": item["mtcnn_confidence"],
                        "calibration": cal,
                        **prediction,
                    }
                )

        first = results[0]
        try:
            record_scan(
                scan_type="image",
                filename=file.filename or "image",
                detector="MTCNN",
                model_mode="XceptionNet",
                fake_score=first["fake_class_percentage"],
                xception_score=first["fake_class_percentage"],
                verdict=first["calibration"]["verdict"],
                confidence=first["calibration"]["confidence"],
                faces_detected=total_detected,
                faces_analyzed=len(results),
                thumbnail=make_thumbnail_data_url(image),
            )
        except Exception:
            pass

        return {
            "status": "analysis_completed",
            "model": "DeepfakeBench Xception",
            "face_detector": "MTCNN",
            "alignment": "five_landmarks",
            "device": str(device),
            "faces_detected": total_detected,
            "faces_analyzed": len(results),
            "analyzed_face": "largest",
            "fake_class_score": first["fake_class_score"],
            "fake_class_percentage": first["fake_class_percentage"],
            "classification": first["calibration"]["verdict"],
            "calibration": first["calibration"],
            "faces": results,
            "note": (
                "Top-level score describes the largest analyzed face using 5-landmark MTCNN alignment. "
                "Grad-CAM explains model attention, not proven manipulation locations."
            ),
        }
    finally:
        cleanup_low_memory()


@app.post("/api/compare/image")
def compare_image_models(file: UploadFile = File(...)):
    data = _read_upload_bytes(file, MAX_UPLOAD)
    image = _validate_image_bytes(data)
    evidence_sha256 = hashlib.sha256(data).hexdigest()
    analyzed_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    try:
        with inference_lock:
            extracted, total_detected = _extract_faces_mtcnn(image, max_faces=2)
            if total_detected == 0:
                raise HTTPException(status_code=422, detail="No faces detected")
            if not extracted:
                raise HTTPException(status_code=422, detail="No face could be aligned and analyzed")

            results = []
            for i, item in enumerate(extracted):
                aligned_face = item["crop"]
                xception = analyze_face(aligned_face, with_gradcam=True)
                eff = analyze_efficientnet_face(aligned_face, with_gradcam=True)
                cal = calibrate_prediction(
                    xception_pct=xception["fake_class_percentage"],
                    efficientnet_pct=eff["fake_class_percentage"],
                )
                results.append(
                    {
                        "face_id": i + 1,
                        "xception_fake_percentage": xception["fake_class_percentage"],
                        "efficientnet_fake_percentage": eff["fake_class_percentage"],
                        "ensemble_fake_percentage": cal["ensemble_fake_percentage"],
                        "calibration": cal,
                        "aligned_face": encode_png(aligned_face),
                        "xception_gradcam_overlay": xception["gradcam_overlay"],
                        "efficientnet_gradcam_overlay": eff["gradcam_overlay"],
                    }
                )

        annotated_image = _render_annotated_overview(image, extracted, results)
        first = results[0]
        try:
            record_scan(
                scan_type="compare",
                filename=file.filename or "image",
                detector="MTCNN",
                model_mode="Dual Ensemble",
                fake_score=first["ensemble_fake_percentage"],
                xception_score=first["xception_fake_percentage"],
                efficientnet_score=first["efficientnet_fake_percentage"],
                verdict=first["calibration"]["verdict"],
                confidence=first["calibration"]["confidence"],
                faces_detected=total_detected,
                faces_analyzed=len(results),
                thumbnail=make_thumbnail_data_url(image),
            )
        except Exception:
            pass

        xw_pct = round(XCEPTION_WEIGHT * 100)
        ew_pct = round(EFFICIENTNET_WEIGHT * 100)
        return {
            "status": "analysis_completed",
            "models": ["DeepfakeBench Xception", "DeepfakeBench EfficientNet-B4"],
            "face_detector": "MTCNN",
            "device": str(device),
            "faces_detected": total_detected,
            "faces_analyzed": len(results),
            "classification": first["calibration"]["verdict"],
            "calibration": first["calibration"],
            "annotated_image": annotated_image,
            "evidence_sha256": evidence_sha256,
            "analyzed_at_utc": analyzed_at_utc,
            "faces": results,
            "note": (
                "Both models analyzed identical aligned face crops. "
                f"Ensemble calibration combines XceptionNet ({xw_pct}%) and EfficientNet-B4 ({ew_pct}%) "
                "with an uncertainty band around the decision threshold."
            ),
        }
    finally:
        cleanup_low_memory()


# -----------------------------
# Unified Image + Ensemble + Forensics API
# -----------------------------

def _run_unified_image_pipeline(
    *,
    image: np.ndarray,
    data: bytes,
    filename: str,
    detector: str,
    model_mode: str,
    threshold: float,
    use_forensics: bool,
    allow_fallback: bool,
    do_save: bool,
) -> dict[str, Any]:
    detector_norm = "haar" if detector.lower() == "haar" else "mtcnn"
    raw_mode = model_mode.lower()
    threshold = max(5.0, min(95.0, float(threshold)))
    evidence_sha256 = hashlib.sha256(data).hexdigest()
    analyzed_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    forensics_payload = analyze_image_forensics(image, data) if use_forensics else None
    meta_probe = (
        forensics_payload.get("metadata")
        if forensics_payload
        else inspect_metadata(data)
    ) or {}

    engine_recommendation: dict[str, Any] | None = None
    if raw_mode == "auto":
        engine_recommendation = advise_ai_engine(
            image,
            data,
            mtcnn_detector=mtcnn_detector,
            haar_detector=face_detector,
            metadata=meta_probe,
            ai_gen_available=is_ai_gen_detector_available(),
        )
        mode_norm = engine_recommendation["recommended_engine"]
        if engine_recommendation.get("recommended_detector") in {"mtcnn", "haar"}:
            detector_norm = engine_recommendation["recommended_detector"]
    else:
        mode_norm = (
            raw_mode
            if raw_mode in {"xception", "efficientnet", "ensemble", "ai_gen"}
            else "ensemble"
        )
    has_provenance = bool(
        forensics_payload.get("has_ai_provenance_marker")
        if forensics_payload
        else meta_probe.get("has_ai_provenance_marker")
    )
    has_camera_exif = bool(
        forensics_payload.get("has_camera_exif")
        if forensics_payload
        else meta_probe.get("has_camera_exif")
    )
    provenance_floor = 92.0 if has_provenance else None

    ai_gen_res: dict[str, Any] | None = None
    ai_gen_pct: float | None = None
    if mode_norm in {"ensemble", "ai_gen"} and is_ai_gen_detector_available():
        cleanup_low_memory()
        with inference_lock:
            ai_gen_res = predict_ai_generated(image)
        ai_gen_pct = float(ai_gen_res["ai_generated_percentage"])

    if mode_norm == "ai_gen":
        if ai_gen_pct is None and provenance_floor is None:
            raise HTTPException(
                status_code=503,
                detail="AI-Generated Photo Detector weights are not installed.",
            )
        cal = calibrate_prediction(
            ai_gen_pct=ai_gen_pct,
            provenance_floor=provenance_floor,
            threshold=threshold,
            swinv2_pct=(ai_gen_res or {}).get("swinv2_ai_percentage"),
            has_camera_exif=has_camera_exif,
        )
        score = cal["ensemble_fake_percentage"]
        if do_save:
            try:
                record_scan(
                    scan_type="image",
                    filename=filename,
                    detector="Full Scene",
                    model_mode="AI-Gen Detector (SwinV2 + SigLIP)",
                    fake_score=score,
                    verdict=cal["verdict"],
                    confidence=cal["confidence"],
                    faces_detected=0,
                    faces_analyzed=0,
                    thumbnail=make_thumbnail_data_url(image),
                    details={
                        "ai_generated_percentage": ai_gen_pct,
                        "threat_source": cal.get("threat_source"),
                        "sha256": evidence_sha256,
                    },
                )
            except Exception:
                pass
        return {
            "status": "analysis_completed",
            "filename": filename,
            "model": "AI-Generated Photo Detector (SwinV2 + SigLIP)",
            "model_mode": mode_norm,
            "face_detector": "Full Scene",
            "device": str(device),
            "faces_detected": 0,
            "faces_analyzed": 0,
            "fake_class_score": round(score / 100.0, 4),
            "fake_class_percentage": score,
            "xception_fake_percentage": None,
            "efficientnet_fake_percentage": None,
            "ai_generated_percentage": ai_gen_pct,
            "swinv2_ai_percentage": (ai_gen_res or {}).get("swinv2_ai_percentage"),
            "siglip_ai_percentage": (ai_gen_res or {}).get("siglip_ai_percentage"),
            "threat_source": cal.get("threat_source"),
            "classification": cal["verdict"],
            "calibration": cal,
            "annotated_image": None,
            "evidence_sha256": evidence_sha256,
            "analyzed_at_utc": analyzed_at_utc,
            "faces": [],
            "forensics": forensics_payload,
            "engine_recommendation": engine_recommendation,
            "requested_model_mode": raw_mode,
            "note": (
                "Full-scene AI-generated image analysis evaluated diffusion/generative patterns "
                "and metadata provenance across the entire photo."
            ),
            "warnings": [],
        }

    # Only fuse full-scene AI detector & provenance into the unified ensemble mode
    active_ai_pct = ai_gen_pct if mode_norm == "ensemble" else None
    active_prov_floor = provenance_floor if mode_norm == "ensemble" else None

    with inference_lock:
        if detector_norm == "haar":
            extracted, total_detected = _extract_faces_haar(image, max_faces=MAX_FACES)
        else:
            extracted, total_detected = _extract_faces_mtcnn(image, max_faces=MAX_FACES)

        results = []
        active_swin_pct = (ai_gen_res or {}).get("swinv2_ai_percentage") if mode_norm == "ensemble" else None
        for i, item in enumerate(extracted):
            pred = _run_face_models(
                item["crop"],
                model_mode=mode_norm,
                threshold=threshold,
                with_gradcam=True,
                ai_gen_pct=active_ai_pct,
                provenance_floor=active_prov_floor,
                swinv2_pct=active_swin_pct,
                has_camera_exif=has_camera_exif,
            )
            results.append(
                {
                    "face_id": i + 1,
                    "bounding_box": item["bounding_box"],
                    "mtcnn_confidence": item.get("mtcnn_confidence"),
                    "landmarks": item.get("landmarks"),
                    **pred,
                }
            )

    if not results:
        if mode_norm == "ensemble" and (active_ai_pct is not None or active_prov_floor is not None):
            cal = calibrate_prediction(
                ai_gen_pct=active_ai_pct,
                provenance_floor=active_prov_floor,
                threshold=threshold,
                swinv2_pct=(ai_gen_res or {}).get("swinv2_ai_percentage"),
                has_camera_exif=has_camera_exif,
            )
            score = cal["ensemble_fake_percentage"]
            if do_save:
                try:
                    record_scan(
                        scan_type="image",
                        filename=filename,
                        detector="Full Scene (No Face)",
                        model_mode="AI-Gen Detector (SwinV2 + SigLIP)",
                        fake_score=score,
                        verdict=cal["verdict"],
                        confidence=cal["confidence"],
                        faces_detected=0,
                        faces_analyzed=0,
                        thumbnail=make_thumbnail_data_url(image),
                        details={
                            "ai_generated_percentage": active_ai_pct,
                            "threat_source": cal.get("threat_source"),
                            "sha256": evidence_sha256,
                        },
                    )
                except Exception:
                    pass
            return {
                "status": "ai_gen_full_scene",
                "filename": filename,
                "model": "Full-Scene AI-Gen Detector (SwinV2 + SigLIP)",
                "model_mode": mode_norm,
                "face_detector": "MTCNN (No Face — Full Scene Fallback)"
                if detector_norm == "mtcnn"
                else "Haar Cascade (No Face — Full Scene Fallback)",
                "device": str(device),
                "faces_detected": 0,
                "faces_analyzed": 0,
                "fake_class_score": round(score / 100.0, 4),
                "fake_class_percentage": score,
                "xception_fake_percentage": None,
                "efficientnet_fake_percentage": None,
                "ai_generated_percentage": active_ai_pct,
                "swinv2_ai_percentage": (ai_gen_res or {}).get("swinv2_ai_percentage"),
                "siglip_ai_percentage": (ai_gen_res or {}).get("siglip_ai_percentage"),
                "threat_source": cal.get("threat_source"),
                "classification": cal["verdict"],
                "calibration": cal,
                "annotated_image": None,
                "evidence_sha256": evidence_sha256,
                "analyzed_at_utc": analyzed_at_utc,
                "faces": [],
                "forensics": forensics_payload,
                "engine_recommendation": engine_recommendation,
                "requested_model_mode": raw_mode,
                "note": (
                    "No human face was detected, so face-swap detectors were skipped and "
                    "the neural AI-Generated Photo Detector (SwinV2 + SigLIP) analyzed the full image."
                ),
                "warnings": [],
            }

        if not (use_forensics and allow_fallback and forensics_payload):
            raise HTTPException(
                status_code=422,
                detail="No analyzable faces detected. Enable Forensic Toolkit or AI-Gen mode to inspect non-face images.",
            )

        forensic_score = forensics_payload["forensic_anomaly_score"]
        cal = calibrate_prediction(xception_pct=forensic_score, threshold=threshold)
        cal["score_source"] = "forensic_heuristics"
        cal["model_agreement"] = "Forensic Signals Only (No Face Detected)"

        if do_save:
            try:
                record_scan(
                    scan_type="forensics",
                    filename=filename,
                    detector="None (Full Image)",
                    model_mode="Forensic Toolkit",
                    fake_score=forensic_score,
                    verdict=cal["verdict"],
                    confidence=cal["confidence"],
                    faces_detected=0,
                    faces_analyzed=0,
                    thumbnail=make_thumbnail_data_url(image),
                    details={"indicators": forensics_payload["indicators"], "sha256": evidence_sha256},
                )
            except Exception:
                pass

        return {
            "status": "forensics_only",
            "filename": filename,
            "model": "Forensic Toolkit (ELA + FFT + Metadata)",
            "model_mode": mode_norm,
            "face_detector": "MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
            "device": str(device),
            "faces_detected": 0,
            "faces_analyzed": 0,
            "fake_class_score": round(forensic_score / 100.0, 4),
            "fake_class_percentage": forensic_score,
            "classification": cal["verdict"],
            "calibration": cal,
            "annotated_image": None,
            "evidence_sha256": evidence_sha256,
            "analyzed_at_utc": analyzed_at_utc,
            "faces": [],
            "forensics": forensics_payload,
            "engine_recommendation": engine_recommendation,
            "requested_model_mode": raw_mode,
            "note": (
                "No human face was detected in this image. Deepfake face detectors were skipped "
                "and model-agnostic forensic signals (ELA, 2D FFT, noise consistency, EXIF/XMP metadata) "
                "were analyzed instead."
            ),
        }

    annotated_image = _render_annotated_overview(image, extracted, results)
    first = results[0]
    cal = first["calibration"]
    model_label = {
        "xception": "DeepfakeBench Xception",
        "efficientnet": "DeepfakeBench EfficientNet-B4",
        "ensemble": (
            "Hybrid Ensemble (Xception + EffNet-B4 + SwinV2/SigLIP AI-Gen)"
            if active_ai_pct is not None
            else "Dual-Model Ensemble (XceptionNet + EfficientNet-B4)"
        ),
    }[mode_norm]

    if do_save:
        try:
            record_scan(
                scan_type="image",
                filename=filename,
                detector="MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
                model_mode=model_label,
                fake_score=first["fake_class_percentage"],
                xception_score=first["xception_fake_percentage"],
                efficientnet_score=first["efficientnet_fake_percentage"],
                verdict=cal["verdict"],
                confidence=cal["confidence"],
                faces_detected=total_detected,
                faces_analyzed=len(results),
                thumbnail=make_thumbnail_data_url(image),
                details={
                    "agreement": cal["model_agreement"],
                    "threat_source": cal.get("threat_source"),
                    "ai_generated_percentage": active_ai_pct,
                    "sha256": evidence_sha256,
                    "forensic_anomaly_score": (
                        forensics_payload["forensic_anomaly_score"]
                        if forensics_payload
                        else None
                    ),
                },
            )
        except Exception:
            pass

    return {
        "status": "analysis_completed",
        "filename": filename,
        "model": model_label,
        "model_mode": mode_norm,
        "face_detector": "MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
        "device": str(device),
        "faces_detected": total_detected,
        "faces_analyzed": len(results),
        "analyzed_face": "largest",
        "fake_class_score": first["fake_class_score"],
        "fake_class_percentage": first["fake_class_percentage"],
        "xception_fake_percentage": first["xception_fake_percentage"],
        "efficientnet_fake_percentage": first["efficientnet_fake_percentage"],
        "ai_generated_percentage": active_ai_pct,
        "swinv2_ai_percentage": (ai_gen_res or {}).get("swinv2_ai_percentage") if mode_norm == "ensemble" else None,
        "siglip_ai_percentage": (ai_gen_res or {}).get("siglip_ai_percentage") if mode_norm == "ensemble" else None,
        "threat_source": cal.get("threat_source"),
        "classification": cal["verdict"],
        "calibration": cal,
        "annotated_image": annotated_image,
        "evidence_sha256": evidence_sha256,
        "analyzed_at_utc": analyzed_at_utc,
        "faces": results,
        "forensics": forensics_payload,
        "engine_recommendation": engine_recommendation,
        "requested_model_mode": raw_mode,
        "note": (
            "Hybrid verdict evaluates both facial deepfake models (XceptionNet + EfficientNet-B4) "
            "and full-scene AI-generated photo detection (SwinV2 + SigLIP) with metadata provenance. "
            "Grad-CAM visualizes face-model attention regions, not verified manipulation masks."
        ),
        "warnings": (
            [f"Only the largest {MAX_FACES} faces were analyzed."]
            if total_detected > MAX_FACES
            else []
        ),
    }


@app.post("/api/analyze/image")
def analyze_image_unified(
    file: UploadFile = File(...),
    detector: str = Form("mtcnn"),
    model_mode: str = Form("ensemble"),
    threshold: float = Form(DEFAULT_THRESHOLD),
    include_forensics: str | None = Form(None),
    allow_no_face_forensics: str | None = Form(None),
    save_history: str | None = Form(None),
):
    data = _read_upload_bytes(file, MAX_UPLOAD)
    image = _validate_image_bytes(data)
    try:
        return _run_unified_image_pipeline(
            image=image,
            data=data,
            filename=file.filename or "image",
            detector=detector,
            model_mode=model_mode,
            threshold=threshold,
            use_forensics=_parse_bool(include_forensics, True),
            allow_fallback=_parse_bool(allow_no_face_forensics, True),
            do_save=_parse_bool(save_history, True),
        )
    finally:
        cleanup_low_memory()


@app.post("/api/analyze/url")
def analyze_image_url(
    url: str = Form(...),
    detector: str = Form("mtcnn"),
    model_mode: str = Form("ensemble"),
    threshold: float = Form(DEFAULT_THRESHOLD),
    include_forensics: str | None = Form(None),
    allow_no_face_forensics: str | None = Form(None),
    save_history: str | None = Form(None),
):
    try:
        data, remote_name = fetch_public_image_bytes(url, MAX_UPLOAD)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not fetch image URL: {exc}") from exc

    image = _validate_image_bytes(data)
    try:
        return _run_unified_image_pipeline(
            image=image,
            data=data,
            filename=remote_name,
            detector=detector,
            model_mode=model_mode,
            threshold=threshold,
            use_forensics=_parse_bool(include_forensics, True),
            allow_fallback=_parse_bool(allow_no_face_forensics, True),
            do_save=_parse_bool(save_history, True),
        )
    finally:
        cleanup_low_memory()


@app.post("/api/analyze/suggest-engine")
def suggest_ai_engine_endpoint(
    file: UploadFile | None = File(default=None),
    url: str | None = Form(default=None),
):
    if file is not None:
        data = _read_upload_bytes(file, MAX_UPLOAD)
        filename = file.filename or "image"
    elif url and url.strip():
        try:
            data, filename = fetch_public_image_bytes(url.strip(), MAX_UPLOAD)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not fetch image URL: {exc}") from exc
    else:
        raise HTTPException(status_code=400, detail="Upload an image file or provide an image URL.")

    image = _validate_image_bytes(data)
    with inference_lock:
        suggestion = advise_ai_engine(
            image,
            data,
            mtcnn_detector=mtcnn_detector,
            haar_detector=face_detector,
            ai_gen_available=is_ai_gen_detector_available(),
        )
    return {
        "status": "suggestion_ready",
        "filename": filename,
        **suggestion,
    }


@app.post("/api/forensics/analyze")
def forensics_endpoint(
    file: UploadFile = File(...),
    save_history: str | None = Form(None),
):
    data = _read_upload_bytes(file, MAX_UPLOAD)
    image = _validate_image_bytes(data)
    evidence_sha256 = hashlib.sha256(data).hexdigest()
    analyzed_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    forensics_payload = analyze_image_forensics(image, data)

    if _parse_bool(save_history, True):
        try:
            score = forensics_payload["forensic_anomaly_score"]
            cal = calibrate_prediction(xception_pct=score)
            record_scan(
                scan_type="forensics",
                filename=file.filename or "image",
                detector="Full Image",
                model_mode="Forensic Toolkit",
                fake_score=score,
                verdict=cal["verdict"],
                confidence=cal["confidence"],
                thumbnail=make_thumbnail_data_url(image),
                details={"indicators": forensics_payload["indicators"], "sha256": evidence_sha256},
            )
        except Exception:
            pass

    return {
        "status": "forensics_completed",
        "filename": file.filename or "image",
        "evidence_sha256": evidence_sha256,
        "analyzed_at_utc": analyzed_at_utc,
        **forensics_payload,
    }


@app.post("/api/forensics/analyze-url")
def forensics_url_endpoint(
    url: str = Form(...),
    save_history: str | None = Form(None),
):
    try:
        data, remote_name = fetch_public_image_bytes(url.strip(), MAX_UPLOAD)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not fetch image URL: {exc}") from exc

    image = _validate_image_bytes(data)
    evidence_sha256 = hashlib.sha256(data).hexdigest()
    analyzed_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    forensics_payload = analyze_image_forensics(image, data)

    if _parse_bool(save_history, True):
        try:
            score = forensics_payload["forensic_anomaly_score"]
            cal = calibrate_prediction(xception_pct=score)
            record_scan(
                scan_type="forensics",
                filename=remote_name,
                detector="Full Image",
                model_mode="Forensic Toolkit",
                fake_score=score,
                verdict=cal["verdict"],
                confidence=cal["confidence"],
                thumbnail=make_thumbnail_data_url(image),
                details={"indicators": forensics_payload["indicators"], "sha256": evidence_sha256},
            )
        except Exception:
            pass

    return {
        "status": "forensics_completed",
        "filename": remote_name,
        "evidence_sha256": evidence_sha256,
        "analyzed_at_utc": analyzed_at_utc,
        **forensics_payload,
    }


def _build_stripped_response(data: bytes, filename: str) -> Response:
    before_meta = inspect_metadata(data)
    try:
        clean_bytes, media_type, clean_name, clean_sha, orig_sha = strip_image_metadata(
            data, filename
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Metadata strip failed: {exc}") from exc

    after_meta = inspect_metadata(clean_bytes)
    verified_clean = (
        not after_meta.get("has_exif")
        and not after_meta.get("has_gps")
        and len(after_meta.get("text_chunks") or {}) == 0
    )
    removed_exif_count = len(before_meta.get("exif") or {})
    removed_chunks_count = len(before_meta.get("text_chunks") or {})
    removed_gps = "true" if before_meta.get("has_gps") else "false"

    return Response(
        content=clean_bytes,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{clean_name}"',
            "X-Clean-SHA256": clean_sha,
            "X-Original-SHA256": orig_sha,
            "X-Original-Bytes": str(len(data)),
            "X-Clean-Bytes": str(len(clean_bytes)),
            "X-Removed-Exif-Count": str(removed_exif_count),
            "X-Removed-GPS": removed_gps,
            "X-Removed-Chunks-Count": str(removed_chunks_count),
            "X-Verified-Clean": "true" if verified_clean else "false",
            "X-Original-Format": str(before_meta.get("format") or "IMAGE"),
            "X-Clean-Format": str(after_meta.get("format") or "IMAGE"),
        },
    )


@app.post("/api/forensics/strip-metadata")
def strip_metadata_endpoint(file: UploadFile = File(...)):
    data = _read_upload_bytes(file, MAX_UPLOAD)
    _validate_image_bytes(data)
    return _build_stripped_response(data, file.filename or "image.jpg")


@app.post("/api/forensics/strip-url")
def strip_metadata_url_endpoint(url: str = Form(...)):
    try:
        data, remote_name = fetch_public_image_bytes(url.strip(), MAX_UPLOAD)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not fetch image URL: {exc}") from exc
    _validate_image_bytes(data)
    return _build_stripped_response(data, remote_name)


@app.post("/api/robustness/test")
def robustness_test_endpoint(
    file: UploadFile = File(...),
    detector: str = Form("mtcnn"),
    threshold: float = Form(DEFAULT_THRESHOLD),
):
    data = _read_upload_bytes(file, MAX_UPLOAD)
    image = _validate_image_bytes(data)
    detector_norm = "haar" if detector.lower() == "haar" else "mtcnn"
    threshold = max(5.0, min(95.0, float(threshold)))

    try:
        with inference_lock:
            if detector_norm == "haar":
                extracted, _ = _extract_faces_haar(image, max_faces=1)
            else:
                extracted, _ = _extract_faces_mtcnn(image, max_faces=1)

            if not extracted:
                raise HTTPException(
                    status_code=422,
                    detail="No face detected for robustness stress test.",
                )

            primary_crop = extracted[0]["crop"]

            def score_fn(variant_crop: np.ndarray) -> tuple[float, float]:
                x_res = analyze_face(variant_crop, with_gradcam=False)
                e_pct = predict_efficientnet(variant_crop)
                return float(x_res["fake_class_percentage"]), float(e_pct)

            suite = run_robustness_suite(
                primary_crop, score_fn=score_fn, threshold=threshold
            )

        return {
            "status": "robustness_completed",
            "filename": file.filename or "image",
            "detector": "MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
            "evidence_sha256": hashlib.sha256(data).hexdigest(),
            **suite,
        }
    finally:
        cleanup_low_memory()


# -----------------------------
# Batch Image Analysis API
# -----------------------------

@app.post("/api/detect/batch")
def detect_batch(
    files: list[UploadFile] = File(...),
    detector: str = Form("mtcnn"),
    model_mode: str = Form("ensemble"),
    threshold: float = Form(DEFAULT_THRESHOLD),
    include_forensics: str | None = Form(None),
    save_history: str | None = Form(None),
):
    use_forensics = _parse_bool(include_forensics, False)
    do_save = _parse_bool(save_history, True)
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Batch supports at most {MAX_BATCH_FILES} images per request",
        )

    detector_norm = "haar" if detector.lower() == "haar" else "mtcnn"
    raw_mode = model_mode.lower()
    mode_norm = (
        raw_mode
        if raw_mode in {"xception", "efficientnet", "ensemble", "ai_gen"}
        else "ensemble"
    )
    threshold = max(5.0, min(95.0, float(threshold)))
    ai_available = is_ai_gen_detector_available()

    items: list[dict[str, Any]] = []
    valid_scores: list[float] = []
    verdict_counts = {"Likely Real": 0, "Uncertain": 0, "Likely Fake": 0, "No Face": 0, "Error": 0}

    for idx, upload in enumerate(files):
        fname = upload.filename or f"image_{idx + 1}"
        try:
            data = _read_upload_bytes(upload, MAX_UPLOAD)
            image = _validate_image_bytes(data)
            thumb = make_thumbnail_data_url(image)

            forensics_res = analyze_image_forensics(image, data) if use_forensics else None
            forensic_score = forensics_res["forensic_anomaly_score"] if forensics_res else None
            meta_probe = (
                forensics_res.get("metadata")
                if forensics_res
                else inspect_metadata(data)
            ) or {}
            has_provenance = bool(
                forensics_res.get("has_ai_provenance_marker")
                if forensics_res
                else meta_probe.get("has_ai_provenance_marker")
            )
            has_camera_exif = bool(
                forensics_res.get("has_camera_exif")
                if forensics_res
                else meta_probe.get("has_camera_exif")
            )
            prov_floor = 92.0 if (mode_norm in {"ensemble", "ai_gen"} and has_provenance) else None

            with inference_lock:
                ai_res = (
                    predict_ai_generated(image)
                    if (mode_norm in {"ensemble", "ai_gen"} and ai_available)
                    else None
                )
                ai_pct = ai_res["ai_generated_percentage"] if ai_res else None
                swin_pct = ai_res.get("swinv2_ai_percentage") if ai_res else None

                if mode_norm == "ai_gen":
                    extracted, total_detected = [], 0
                elif detector_norm == "haar":
                    extracted, total_detected = _extract_faces_haar(image, max_faces=1)
                else:
                    extracted, total_detected = _extract_faces_mtcnn(image, max_faces=1)

                if not extracted:
                    if ai_pct is not None or prov_floor is not None:
                        cal = calibrate_prediction(
                            ai_gen_pct=ai_pct,
                            provenance_floor=prov_floor,
                            threshold=threshold,
                            swinv2_pct=swin_pct,
                            has_camera_exif=has_camera_exif,
                        )
                        score = cal["ensemble_fake_percentage"]
                        valid_scores.append(score)
                        verdict_counts[cal["verdict"]] = verdict_counts.get(cal["verdict"], 0) + 1
                        items.append(
                            {
                                "index": idx + 1,
                                "filename": fname,
                                "status": "analyzed",
                                "faces_detected": 0,
                                "xception_fake_percentage": None,
                                "efficientnet_fake_percentage": None,
                                "ai_generated_percentage": ai_pct,
                                "ensemble_fake_percentage": score,
                                "forensic_anomaly_score": forensic_score,
                                "verdict": cal["verdict"],
                                "confidence": cal["confidence"],
                                "threat_source": cal.get("threat_source"),
                                "model_agreement": cal["model_agreement"],
                                "thumbnail": thumb,
                            }
                        )
                        continue

                    forensics = forensics_res or analyze_image_forensics(image, data)
                    verdict_counts["No Face"] += 1
                    items.append(
                        {
                            "index": idx + 1,
                            "filename": fname,
                            "status": "no_face",
                            "faces_detected": 0,
                            "xception_fake_percentage": None,
                            "efficientnet_fake_percentage": None,
                            "ai_generated_percentage": None,
                            "ensemble_fake_percentage": None,
                            "forensic_anomaly_score": forensics["forensic_anomaly_score"],
                            "verdict": "No Face (Forensic Check)",
                            "confidence": "N/A",
                            "thumbnail": thumb,
                            "note": "No face detected; forensic anomaly score provided.",
                        }
                    )
                    continue

                pred = _run_face_models(
                    extracted[0]["crop"],
                    model_mode=mode_norm,
                    threshold=threshold,
                    with_gradcam=False,
                    ai_gen_pct=ai_pct if mode_norm == "ensemble" else None,
                    provenance_floor=prov_floor,
                    swinv2_pct=swin_pct if mode_norm == "ensemble" else None,
                    has_camera_exif=has_camera_exif,
                )

            cal = pred["calibration"]
            score = pred["fake_class_percentage"]
            valid_scores.append(score)
            verdict_counts[cal["verdict"]] = verdict_counts.get(cal["verdict"], 0) + 1

            items.append(
                {
                    "index": idx + 1,
                    "filename": fname,
                    "status": "analyzed",
                    "faces_detected": total_detected,
                    "xception_fake_percentage": pred["xception_fake_percentage"],
                    "efficientnet_fake_percentage": pred["efficientnet_fake_percentage"],
                    "ai_generated_percentage": ai_pct,
                    "ensemble_fake_percentage": score,
                    "forensic_anomaly_score": forensic_score,
                    "verdict": cal["verdict"],
                    "confidence": cal["confidence"],
                    "threat_source": cal.get("threat_source"),
                    "model_agreement": cal["model_agreement"],
                    "thumbnail": thumb,
                }
            )
        except Exception as exc:
            verdict_counts["Error"] += 1
            items.append(
                {
                    "index": idx + 1,
                    "filename": fname,
                    "status": "error",
                    "error": str(getattr(exc, "detail", exc))[:160],
                    "verdict": "Error",
                }
            )
        finally:
            if is_low_memory_mode():
                cleanup_low_memory()

    mean_score = round(float(np.mean(valid_scores)), 2) if valid_scores else None
    if do_save and items:
        try:
            overall_verdict = (
                calibrate_prediction(xception_pct=mean_score, threshold=threshold)["verdict"]
                if mean_score is not None
                else "No Face"
            )
            record_scan(
                scan_type="batch",
                filename=f"Batch ({len(files)} images)",
                detector="MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
                model_mode=mode_norm,
                fake_score=mean_score,
                verdict=overall_verdict,
                confidence="Batch",
                faces_analyzed=len(valid_scores),
                thumbnail=next((it.get("thumbnail") for it in items if it.get("thumbnail")), None),
                details={"verdict_counts": verdict_counts},
            )
        except Exception:
            pass

    cleanup_low_memory()
    return {
        "status": "batch_completed",
        "detector": "MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
        "model_mode": mode_norm,
        "threshold": threshold,
        "total_files": len(files),
        "analyzed_count": len(valid_scores),
        "mean_fake_percentage": mean_score,
        "verdict_counts": verdict_counts,
        "items": items,
    }


# -----------------------------
# Upgraded Video Deepfake Detection
# -----------------------------

def _analyze_sampled_video_frames(
    *,
    sampled_frames: list[tuple[int, float, np.ndarray]],
    duration: float,
    filename: str,
    evidence_sha256: str,
    detector: str,
    model_mode: str,
    threshold: float,
    do_save: bool,
    start_time: float,
    total_sampled_count: int | None = None,
) -> dict[str, Any]:
    detector_norm = "mtcnn" if detector.lower() == "mtcnn" else "haar"
    mode_norm = (
        model_mode.lower()
        if model_mode.lower() in {"xception", "efficientnet", "ensemble"}
        else "xception"
    )
    threshold = max(5.0, min(95.0, float(threshold)))

    frame_results: list[dict[str, Any]] = []
    valid_scores: list[float] = []
    xception_scores: list[float] = []
    efficientnet_scores: list[float] = []
    peak_candidate: tuple[float, np.ndarray, int, float] | None = None
    first_thumb: str | None = None

    for frame_index, timestamp, frame in sampled_frames:
        fh, fw = frame.shape[:2]
        if fh * fw > 16_000_000:
            raise HTTPException(status_code=413, detail="Video frame resolution too large.")
        if max(fh, fw) > 1280:
            vscale = 1280.0 / max(fh, fw)
            frame = cv2.resize(
                frame,
                (max(1, int(round(fw * vscale))), max(1, int(round(fh * vscale)))),
                interpolation=cv2.INTER_AREA,
            )
        if first_thumb is None:
            first_thumb = make_thumbnail_data_url(frame)

        with inference_lock:
            if detector_norm == "mtcnn":
                extracted, total_detected = _extract_faces_mtcnn(frame, max_faces=1)
            else:
                extracted, total_detected = _extract_faces_haar(frame, max_faces=1)

            if not extracted:
                frame_results.append(
                    {
                        "frame_index": int(frame_index),
                        "time_seconds": round(float(timestamp), 2),
                        "faces_detected": 0,
                        "fake_class_percentage": None,
                        "xception_fake_percentage": None,
                        "efficientnet_fake_percentage": None,
                        "status": "no_face",
                    }
                )
                continue

            face_item = extracted[0]
            crop = face_item["crop"]
            pred = _run_face_models(
                crop,
                model_mode=mode_norm,
                threshold=threshold,
                with_gradcam=False,
            )

        x_pct = pred["xception_fake_percentage"]
        e_pct = pred["efficientnet_fake_percentage"]
        pct = pred["fake_class_percentage"]

        valid_scores.append(pct)
        if x_pct is not None:
            xception_scores.append(x_pct)
        if e_pct is not None:
            efficientnet_scores.append(e_pct)

        if peak_candidate is None or pct > peak_candidate[0]:
            peak_candidate = (pct, crop.copy(), int(frame_index), round(float(timestamp), 2))

        bx, by, bw, bh = [int(round(v)) for v in face_item["bounding_box"]]
        annotated = frame.copy()
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)

        preview_width = min(440, annotated.shape[1])
        scale = preview_width / annotated.shape[1]
        preview_height = max(1, int(annotated.shape[0] * scale))
        thumbnail = cv2.resize(annotated, (preview_width, preview_height))

        frame_results.append(
            {
                "frame_index": int(frame_index),
                "time_seconds": round(float(timestamp), 2),
                "faces_detected": total_detected,
                "fake_class_percentage": pct,
                "xception_fake_percentage": x_pct,
                "efficientnet_fake_percentage": e_pct,
                "status": "analyzed",
                "preview": encode_jpeg(thumbnail, quality=84),
            }
        )

    if not valid_scores:
        raise HTTPException(
            status_code=422,
            detail="No analyzable faces found in sampled frames. Try a clearer video or MTCNN mode.",
        )

    clip_x = round(float(np.mean(xception_scores)), 2) if xception_scores else None
    clip_e = round(float(np.mean(efficientnet_scores)), 2) if efficientnet_scores else None
    cal = calibrate_prediction(
        xception_pct=clip_x,
        efficientnet_pct=clip_e,
        threshold=threshold,
    )
    clip_pct = cal["ensemble_fake_percentage"]

    peak_gradcam = None
    if peak_candidate is not None:
        _, peak_crop, peak_idx, peak_ts = peak_candidate
        with inference_lock:
            peak_res = _run_face_models(
                peak_crop, model_mode=mode_norm, threshold=threshold, with_gradcam=True
            )
        peak_gradcam = {
            "frame_index": peak_idx,
            "time_seconds": peak_ts,
            "fake_class_percentage": peak_res["fake_class_percentage"],
            "original_face": peak_res["original_face"],
            "gradcam_overlay": peak_res["gradcam_overlay"],
            "heatmap": peak_res["heatmap"],
        }

    model_label = {
        "xception": "DeepfakeBench Xception",
        "efficientnet": "DeepfakeBench EfficientNet-B4",
        "ensemble": "Dual-Model Ensemble (XceptionNet + EfficientNet-B4)",
    }[mode_norm]

    sampled_count = total_sampled_count if total_sampled_count is not None else len(sampled_frames)

    if do_save:
        try:
            record_scan(
                scan_type="video",
                filename=filename or "video.mp4",
                detector="MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
                model_mode=model_label,
                fake_score=clip_pct,
                xception_score=clip_x,
                efficientnet_score=clip_e,
                verdict=cal["verdict"],
                confidence=cal["confidence"],
                faces_analyzed=len(valid_scores),
                thumbnail=first_thumb,
                details={
                    "duration_seconds": round(float(duration), 2),
                    "frames_sampled": sampled_count,
                    "frames_analyzed": len(valid_scores),
                },
            )
        except Exception:
            pass

    return {
        "status": "analysis_completed",
        "media_type": "video",
        "model": model_label,
        "model_mode": mode_norm,
        "face_detector": "MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
        "device": str(device),
        "evidence_sha256": evidence_sha256,
        "analyzed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_seconds": round(float(duration), 2),
        "frames_sampled": sampled_count,
        "frames_analyzed": len(valid_scores),
        "clip_fake_class_score": round(clip_pct / 100.0, 4),
        "clip_fake_class_percentage": clip_pct,
        "xception_clip_percentage": clip_x,
        "efficientnet_clip_percentage": clip_e,
        "classification": cal["verdict"],
        "calibration": cal,
        "peak_frame_gradcam": peak_gradcam,
        "processing_time_seconds": round(time.perf_counter() - start_time, 2),
        "frame_results": frame_results,
        "note": (
            "Clip-level verdict aggregates sampled frames containing detected faces. "
            "Grad-CAM is generated on the peak suspicious frame. No temporal recurrent model is used."
        ),
    }


@app.post("/api/detect/video")
def detect_video(
    file: UploadFile = File(...),
    detector: str = Form("haar"),
    model_mode: str = Form("xception"),
    sample_count: int = Form(8),
    threshold: float = Form(DEFAULT_THRESHOLD),
    save_history: str | None = Form(None),
):
    do_save = _parse_bool(save_history, True)
    start_time = time.perf_counter()
    data = _read_upload_bytes(file, MAX_VIDEO_BYTES)

    if len(data) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video must be 30 MB or smaller.")
    if len(data) < 12 or data[4:8] != b"ftyp":
        raise HTTPException(status_code=400, detail="Only valid MP4 videos are supported.")

    requested_samples = max(4, min(16, int(sample_count)))
    sampled_frames: list[tuple[int, float, np.ndarray]] = []
    duration = 0.0
    total_indices = 0

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "input.mp4"
            video_path.write_bytes(data)

            cap = cv2.VideoCapture(str(video_path))
            try:
                if not cap.isOpened():
                    raise HTTPException(status_code=422, detail="Cannot open video. Check its codec.")

                fps = float(cap.get(cv2.CAP_PROP_FPS))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
                    raise HTTPException(status_code=422, detail="Invalid video frame rate or duration.")

                duration = frame_count / fps
                if duration > MAX_VIDEO_SECONDS:
                    raise HTTPException(status_code=413, detail="Video must be 20 seconds or shorter.")

                actual_samples = min(requested_samples, frame_count)
                indices = np.linspace(0, frame_count - 1, num=actual_samples, dtype=int).tolist()
                total_indices = len(indices)

                for frame_index in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                    success, frame = cap.read()
                    if not success or frame is None:
                        continue
                    timestamp = round(frame_index / fps, 2)
                    sampled_frames.append((int(frame_index), timestamp, frame))
            finally:
                cap.release()

        return _analyze_sampled_video_frames(
            sampled_frames=sampled_frames,
            duration=duration,
            filename=file.filename or "video.mp4",
            evidence_sha256=hashlib.sha256(data).hexdigest(),
            detector=detector,
            model_mode=model_mode,
            threshold=threshold,
            do_save=do_save,
            start_time=start_time,
            total_sampled_count=total_indices,
        )
    finally:
        cleanup_low_memory()


@app.post("/api/detect/video-frames")
def detect_video_frames(
    frames: list[UploadFile] = File(...),
    timestamps_json: str = Form("[]"),
    duration_seconds: float = Form(0.0),
    filename: str = Form("video.mp4"),
    evidence_sha256: str = Form(""),
    detector: str = Form("haar"),
    model_mode: str = Form("xception"),
    threshold: float = Form(DEFAULT_THRESHOLD),
    save_history: str | None = Form(None),
):
    """Analyze browser-sampled video frame images so >4.2 MB MP4s run seamlessly on cloud hosts."""
    do_save = _parse_bool(save_history, True)
    start_time = time.perf_counter()

    if not frames:
        raise HTTPException(status_code=400, detail="Provide at least 1 video frame image.")
    if len(frames) > 16:
        raise HTTPException(status_code=400, detail="Maximum 16 sampled video frames supported.")

    dur = float(duration_seconds or 0.0)
    if dur > MAX_VIDEO_SECONDS + 0.5:
        raise HTTPException(status_code=413, detail="Video must be 20 seconds or shorter.")

    try:
        parsed_ts = json.loads(timestamps_json or "[]")
        if not isinstance(parsed_ts, list):
            parsed_ts = []
    except json.JSONDecodeError:
        parsed_ts = []

    sampled_frames: list[tuple[int, float, np.ndarray]] = []
    hasher = hashlib.sha256()

    try:
        for idx, upload in enumerate(frames):
            raw = _read_upload_bytes(upload, MAX_UPLOAD)
            img = _validate_image_bytes(raw)
            hasher.update(raw)
            ts = float(parsed_ts[idx]) if idx < len(parsed_ts) and isinstance(parsed_ts[idx], (int, float)) else round(float(idx), 2)
            sampled_frames.append((idx, ts, img))

        resolved_dur = dur if dur > 0 else round(float(max([t for _, t, _ in sampled_frames] + [len(sampled_frames)])), 2)
        resolved_sha = evidence_sha256.strip() or hasher.hexdigest()

        return _analyze_sampled_video_frames(
            sampled_frames=sampled_frames,
            duration=resolved_dur,
            filename=filename,
            evidence_sha256=resolved_sha,
            detector=detector,
            model_mode=model_mode,
            threshold=threshold,
            do_save=do_save,
            start_time=start_time,
            total_sampled_count=len(sampled_frames),
        )
    finally:
        cleanup_low_memory()


# -----------------------------
# Datasets & Live Benchmark Evaluation API
# -----------------------------

@app.get("/api/datasets")
def api_list_datasets():
    return {"datasets": list_datasets()}


@app.get("/api/datasets/{dataset_id}/samples")
def api_dataset_samples(
    dataset_id: str,
    category: str = Query("all"),
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=100),
    search: str = Query(""),
):
    try:
        return get_dataset_samples(
            dataset_id, category=category, offset=offset, limit=limit, search=search
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/image/{sample_id}")
def api_dataset_image(dataset_id: str, sample_id: str):
    try:
        file_path, _ = resolve_sample_file(dataset_id, sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    return FileResponse(
        path=str(file_path),
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/api/datasets/upload-zip")
def api_upload_zip_dataset(
    name: str = Form(...),
    description: str = Form(""),
    file: UploadFile = File(...),
):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip archive")
    raw = _read_upload_bytes(file, 80 * 1024 * 1024)
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="ZIP archive must be 80 MB or smaller")
    try:
        meta = import_zip_dataset(name.strip() or "Custom Dataset", description.strip(), raw)
        return {"status": "dataset_imported", "dataset": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/upload-files")
def api_upload_dataset_files(
    name: str = Form(...),
    description: str = Form(""),
    real_files: list[UploadFile] = File(default=[]),
    fake_files: list[UploadFile] = File(default=[]),
):
    if not real_files and not fake_files:
        raise HTTPException(status_code=400, detail="Upload at least one real or fake image")
    real_payloads = [
        (f.filename or f"real_{i}.jpg", _read_upload_bytes(f, MAX_UPLOAD))
        for i, f in enumerate(real_files[:200])
    ]
    fake_payloads = [
        (f.filename or f"fake_{i}.jpg", _read_upload_bytes(f, MAX_UPLOAD))
        for i, f in enumerate(fake_files[:200])
    ]
    try:
        meta = import_uploaded_files(
            name.strip() or "Custom Image Set",
            description.strip(),
            real_payloads,
            fake_payloads,
        )
        return {"status": "dataset_imported", "dataset": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/register-folder")
def api_register_local_folder(
    name: str = Form(...),
    description: str = Form(""),
    folder_path: str = Form(...),
):
    try:
        meta = register_local_folder(name.strip() or "Linked Dataset", description.strip(), folder_path)
        return {"status": "dataset_registered", "dataset": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/datasets/{dataset_id}")
def api_delete_dataset(dataset_id: str):
    try:
        deleted = delete_custom_dataset(dataset_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"status": "deleted", "dataset_id": dataset_id}


def _save_dataset_eval_history(
    dataset_id: str,
    detector_norm: str,
    threshold: float,
    report: dict[str, Any],
) -> None:
    try:
        ens_metrics = report["models"]["Dual Ensemble"]
        record_scan(
            scan_type="dataset_eval",
            filename=f"Dataset: {report['dataset_name']}",
            detector="MTCNN" if detector_norm == "mtcnn" else "Haar Cascade",
            model_mode="Dual Ensemble Evaluation",
            fake_score=round(ens_metrics["accuracy"] * 100.0, 2),
            xception_score=round(report["models"]["XceptionNet"]["accuracy"] * 100.0, 2),
            efficientnet_score=round(report["models"]["EfficientNet-B4"]["accuracy"] * 100.0, 2),
            verdict=f"Acc {(ens_metrics['accuracy'] * 100.0):.1f}%",
            confidence=f"AUC {ens_metrics['roc_auc']}" if ens_metrics["roc_auc"] is not None else "N/A",
            faces_analyzed=report["samples_evaluated"],
            details={
                "dataset_id": dataset_id,
                "threshold": threshold,
                "f1": ens_metrics["f1_score"],
            },
        )
    except Exception:
        pass


class FinalizeDatasetEvalRequest(BaseModel):
    detector: str = "mtcnn"
    threshold: float = DEFAULT_THRESHOLD
    samples_requested: int | None = None
    save_history: bool = True
    predictions: list[dict[str, Any]]


@app.post("/api/datasets/{dataset_id}/evaluate-plan")
def api_evaluate_dataset_plan(
    dataset_id: str,
    sample_limit: int = Form(20),
):
    sample_limit = max(0, min(500, int(sample_limit)))
    try:
        return plan_dataset_evaluation(dataset_id, sample_limit=sample_limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/datasets/{dataset_id}/evaluate-sample")
def api_evaluate_dataset_sample(
    dataset_id: str,
    sample_id: str = Form(...),
    detector: str = Form("mtcnn"),
    threshold: float = Form(DEFAULT_THRESHOLD),
):
    detector_norm = "haar" if detector.lower() == "haar" else "mtcnn"
    threshold = max(5.0, min(95.0, float(threshold)))
    try:
        return evaluate_dataset_sample(
            dataset_id,
            sample_id,
            predict_fn=_evaluate_single_dataset_image,
            detector=detector_norm,
            threshold=threshold,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        cleanup_low_memory()


@app.post("/api/datasets/{dataset_id}/finalize-evaluation")
def api_finalize_dataset_evaluation(
    dataset_id: str,
    body: FinalizeDatasetEvalRequest,
):
    detector_norm = "haar" if body.detector.lower() == "haar" else "mtcnn"
    threshold = max(5.0, min(95.0, float(body.threshold)))
    try:
        report = finalize_dataset_evaluation(
            dataset_id,
            body.predictions,
            detector=detector_norm,
            threshold=threshold,
            samples_requested=body.samples_requested,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if body.save_history:
        _save_dataset_eval_history(dataset_id, detector_norm, threshold, report)
    return report


@app.post("/api/datasets/{dataset_id}/evaluate")
def api_evaluate_dataset(
    dataset_id: str,
    sample_limit: int = Form(40),
    detector: str = Form("mtcnn"),
    threshold: float = Form(DEFAULT_THRESHOLD),
    save_history: str | None = Form(None),
):
    do_save = _parse_bool(save_history, True)
    detector_norm = "haar" if detector.lower() == "haar" else "mtcnn"
    threshold = max(5.0, min(95.0, float(threshold)))
    sample_limit = max(0, min(500, int(sample_limit)))

    try:
        report = evaluate_dataset(
            dataset_id,
            predict_fn=_evaluate_single_dataset_image,
            sample_limit=sample_limit,
            detector=detector_norm,
            threshold=threshold,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        cleanup_low_memory()

    if do_save:
        _save_dataset_eval_history(dataset_id, detector_norm, threshold, report)

    return report


@app.get("/api/datasets/{dataset_id}/last-evaluation")
def api_last_dataset_eval(dataset_id: str):
    report = get_last_evaluation_report(dataset_id)
    if report is None:
        raise HTTPException(status_code=404, detail="No cached evaluation for this dataset yet")
    return report


# -----------------------------
# Scan History API
# -----------------------------

@app.get("/api/history")
def api_list_history(
    limit: int = Query(100, ge=1, le=500),
    scan_type: str = Query("all"),
    verdict: str = Query("all"),
):
    return list_history(limit=limit, scan_type=scan_type, verdict=verdict)


@app.delete("/api/history/{entry_id}")
def api_delete_history_item(entry_id: int):
    if not delete_history_entry(entry_id):
        raise HTTPException(status_code=404, detail="History entry not found")
    return {"status": "deleted", "id": entry_id}


@app.delete("/api/history")
def api_clear_history():
    removed = clear_history()
    return {"status": "cleared", "removed": removed}


# -----------------------------
# Google Gemini Forensic Copilot API
# -----------------------------

class LlmChatRequest(BaseModel):
    messages: list[dict[str, str]]
    context: dict[str, Any] = {}
    image_data_url: str | None = None
    model_name: str = DEFAULT_GEMINI_MODEL


@app.get("/api/llm/status")
def api_llm_status(x_gemini_key: str | None = Header(default=None, alias="X-Gemini-Key")):
    return get_llm_status(override_key=x_gemini_key)


@app.post("/api/llm/configure")
def api_llm_configure(
    api_key: str = Form(...),
    persist_env: str | None = Form(None),
):
    if not api_key.strip():
        raise HTTPException(status_code=400, detail="API key cannot be empty")
    if _parse_bool(persist_env, True):
        try:
            save_gemini_key_to_env(api_key)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return get_llm_status(override_key=api_key)


@app.post("/api/llm/analyze-case")
async def api_llm_analyze_case(
    request: Request,
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-Key"),
):
    form = await request.form(max_part_size=10 * 1024 * 1024)
    raw_ctx = str(form.get("context_json") or "{}")
    model_name = str(form.get("model_name") or DEFAULT_GEMINI_MODEL)
    upload = form.get("file")

    try:
        context = json.loads(raw_ctx) if raw_ctx else {}
        if not isinstance(context, dict):
            context = {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid context_json payload") from exc

    image_bgr = None
    if upload is not None and hasattr(upload, "read"):
        try:
            data = await upload.read(MAX_UPLOAD + 1)
        finally:
            await upload.close()
        if data:
            image_bgr = _validate_image_bytes(data)

    try:
        return await run_in_threadpool(
            generate_copilot_review,
            context=context,
            image_bgr=image_bgr,
            model_name=model_name,
            api_key_override=x_gemini_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/llm/chat")
def api_llm_chat(
    body: LlmChatRequest,
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-Key"),
):
    try:
        return chat_copilot(
            messages=body.messages,
            context=body.context,
            image_data_url=body.image_data_url,
            model_name=body.model_name,
            api_key_override=x_gemini_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
