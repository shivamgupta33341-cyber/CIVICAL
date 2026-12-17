"""Dedicated AI-generated image detector combining SwinV2 and SigLIP backbones.

Detects synthetic diffusion and generative AI imagery (Stable Diffusion, SDXL,
Midjourney, DALL-E, ChatGPT/GPT-Image, FLUX, Imagen/Gemini) on full scenes,
both with and without human faces.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


BACKEND_DIR = Path(__file__).resolve().parents[1]
AI_GEN_CHECKPOINT_DIR = BACKEND_DIR / "checkpoints" / "ai_gen_detector"
SWINV2_DIR = AI_GEN_CHECKPOINT_DIR / "swinv2"
SIGLIP_DIR = AI_GEN_CHECKPOINT_DIR / "siglip"

# Empirically calibrated gated log-odds fusion weights:
# SwinV2 (haywoodsloan/ai-image-detector-deploy) yields strong camera vs AI
# separation with very low false positives on compressed camera frames.
# When SwinV2 strongly indicates natural imagery (log-odds < -3.5), SigLIP
# influence is damped so low-res video frames are not over-flagged.
SWINV2_GATE_LOGIT = -3.5
LOW_GATE_SIGLIP_WEIGHT = 0.12
STANDARD_SIGLIP_WEIGHT = 0.35
LOGIT_CALIBRATION_BIAS = 1.1

_load_lock = threading.Lock()
_loaded_pair: tuple[Any, Any, int, Any, Any, int, torch.device] | None = None


def is_ai_gen_detector_available() -> bool:
    """Return True when both local AI-generation checkpoints exist on disk."""
    required = (
        SWINV2_DIR / "config.json",
        SWINV2_DIR / "model.safetensors",
        SIGLIP_DIR / "config.json",
        SIGLIP_DIR / "model.safetensors",
    )
    return all(path.is_file() for path in required)


def _find_ai_label_index(id2label: dict[Any, Any]) -> int:
    for idx, label in id2label.items():
        low = str(label).lower()
        if any(tok in low for tok in ("ai", "artificial", "fake", "generated", "synth")):
            return int(idx)
    return 0


def is_low_memory_mode() -> bool:
    flag = os.getenv("CIVICAL_LOW_MEMORY", "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    if flag in {"0", "false", "no"}:
        return False
    return bool(os.getenv("VERCEL") or os.getenv("RENDER"))


def release_process_memory() -> None:
    """Collect Python garbage and trim Linux glibc heap arenas back to the OS."""
    gc.collect()
    if os.name == "posix":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _get_cpu_inference_dtype() -> torch.dtype:
    raw = os.getenv("CIVICAL_AI_GEN_DTYPE", "").strip().lower()
    if raw in {"bf16", "bfloat16"}:
        return torch.bfloat16
    return torch.float32


def _load_single_backbone(
    model_dir: Path,
    device: torch.device,
) -> tuple[Any, Any, int]:
    dtype = torch.float16 if device.type == "cuda" else _get_cpu_inference_dtype()
    processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    ai_idx = _find_ai_label_index(getattr(model.config, "id2label", {}) or {})
    return processor, model, ai_idx


def _infer_and_release(
    model_dir: Path,
    rgb_image: Image.Image,
    device: torch.device,
) -> tuple[float, float]:
    """Load a single backbone, score one image, and release weights to cap RAM."""
    with _load_lock:
        processor = None
        model = None
        try:
            processor, model, ai_idx = _load_single_backbone(model_dir, device)
            return _infer_backbone_logits(rgb_image, processor, model, ai_idx, device)
        finally:
            del processor, model
            release_process_memory()


def _get_models() -> tuple[Any, Any, int, Any, Any, int, torch.device]:
    global _loaded_pair
    if _loaded_pair is not None:
        return _loaded_pair

    with _load_lock:
        if _loaded_pair is not None:
            return _loaded_pair
        if not is_ai_gen_detector_available():
            raise RuntimeError(
                "AI-generated image detector checkpoints are missing under backend/checkpoints/ai_gen_detector"
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        swin_proc, swin_mdl, swin_ai_idx = _load_single_backbone(SWINV2_DIR, device)
        sig_proc, sig_mdl, sig_ai_idx = _load_single_backbone(SIGLIP_DIR, device)
        _loaded_pair = (
            swin_proc,
            swin_mdl,
            swin_ai_idx,
            sig_proc,
            sig_mdl,
            sig_ai_idx,
            device,
        )
        return _loaded_pair


def _infer_backbone_logits(
    rgb_image: Image.Image,
    processor: Any,
    model: Any,
    ai_idx: int,
    device: torch.device,
) -> tuple[float, float]:
    """Return (raw_ai_prob_0_to_1, ai_vs_real_log_odds) for a single image."""
    inputs = processor(images=rgb_image, return_tensors="pt")
    model_dtype = next(model.parameters()).dtype
    moved = {}
    for key, val in inputs.items():
        if torch.is_tensor(val):
            moved[key] = (
                val.to(device=device, dtype=model_dtype)
                if val.is_floating_point()
                else val.to(device=device)
            )
        else:
            moved[key] = val

    with torch.inference_mode():
        logits = model(**moved).logits[0].float()
        probs = torch.softmax(logits, dim=-1)
        ai_prob = float(probs[ai_idx].item())
        other_indices = [i for i in range(logits.shape[0]) if i != ai_idx]
        if len(other_indices) == 1:
            log_odds = float((logits[ai_idx] - logits[other_indices[0]]).item())
        else:
            other_lse = torch.logsumexp(logits[other_indices], dim=0)
            log_odds = float((logits[ai_idx] - other_lse).item())
    del inputs, moved, logits, probs
    return ai_prob, log_odds


def _sigmoid(x: float) -> float:
    clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def predict_ai_generated(image_bgr: np.ndarray) -> dict[str, Any]:
    """Predict likelihood that a full image was generated by an AI model."""
    rgb_array = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb_image = Image.fromarray(rgb_array)

    if is_low_memory_mode():
        if not is_ai_gen_detector_available():
            raise RuntimeError(
                "AI-generated image detector checkpoints are missing under backend/checkpoints/ai_gen_detector"
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        p_swin, lo_swin = _infer_and_release(SWINV2_DIR, rgb_image, device)
        p_sig, lo_sig = _infer_and_release(SIGLIP_DIR, rgb_image, device)
    else:
        (
            swin_proc,
            swin_mdl,
            swin_ai_idx,
            sig_proc,
            sig_mdl,
            sig_ai_idx,
            device,
        ) = _get_models()

        p_swin, lo_swin = _infer_backbone_logits(
            rgb_image, swin_proc, swin_mdl, swin_ai_idx, device
        )
        p_sig, lo_sig = _infer_backbone_logits(
            rgb_image, sig_proc, sig_mdl, sig_ai_idx, device
        )

    sig_weight = (
        LOW_GATE_SIGLIP_WEIGHT
        if lo_swin < SWINV2_GATE_LOGIT
        else STANDARD_SIGLIP_WEIGHT
    )
    swin_weight = 1.0 - sig_weight
    fused_log_odds = (
        swin_weight * lo_swin + sig_weight * lo_sig + LOGIT_CALIBRATION_BIAS
    )
    ai_prob = _sigmoid(fused_log_odds)

    return {
        "ai_generated_score": round(ai_prob, 4),
        "ai_generated_percentage": round(ai_prob * 100.0, 2),
        "swinv2_ai_percentage": round(p_swin * 100.0, 2),
        "siglip_ai_percentage": round(p_sig * 100.0, 2),
        "ai_generator_verdict": (
            "Likely AI-Generated" if ai_prob >= 0.5 else "Likely Natural"
        ),
    }
