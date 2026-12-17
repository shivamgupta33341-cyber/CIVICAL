"""Google Gemini Vision + Text Forensic Copilot for CIVICAL.

Provides:
  - Multimodal visual artifact review + forensic synthesis via Google Gemini REST API
  - Multi-turn grounded forensic Q&A chat
  - Safe local structured fallback when no Gemini API key is configured
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import cv2
from dotenv import load_dotenv
import numpy as np
import requests


BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT = BACKEND_DIR.parent
BACKEND_ENV_PATH = BACKEND_DIR / ".env"
RUNTIME_ENV_PATH = Path(tempfile.gettempdir()) / "civical_data" / ".env"

SUPPORTED_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-3-flash-preview",
]
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _load_env_key() -> str:
    for env_path in (RUNTIME_ENV_PATH, BACKEND_ENV_PATH, ROOT / ".env"):
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
    return (os.getenv("GEMINI_API_KEY") or "").strip()


def resolve_gemini_key(override_key: str | None = None) -> str:
    if override_key and override_key.strip():
        return override_key.strip()
    return _load_env_key()


def save_gemini_key_to_env(api_key: str) -> None:
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError("API key cannot be empty")
    os.environ["GEMINI_API_KEY"] = cleaned

    use_runtime = bool(os.getenv("VERCEL") or os.getenv("RENDER")) or not os.access(
        BACKEND_DIR, os.W_OK
    )
    target_path = RUNTIME_ENV_PATH if use_runtime else BACKEND_ENV_PATH
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        if target_path.is_file():
            lines = target_path.read_text(encoding="utf-8").splitlines()
        updated = False
        new_lines: list[str] = []
        for line in lines:
            if line.startswith("GEMINI_API_KEY="):
                new_lines.append(f"GEMINI_API_KEY={cleaned}")
                updated = True
            else:
                new_lines.append(line)
        if not updated:
            new_lines.append(f"GEMINI_API_KEY={cleaned}")
        target_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    except OSError:
        # Read-only or ephemeral filesystem: process env still remains active.
        pass


def get_llm_status(override_key: str | None = None) -> dict[str, Any]:
    env_key = _load_env_key()
    active_key = resolve_gemini_key(override_key)
    return {
        "provider": "Google Gemini",
        "configured": bool(active_key),
        "env_configured": bool(env_key),
        "default_model": DEFAULT_GEMINI_MODEL,
        "supported_models": SUPPORTED_GEMINI_MODELS,
        "multimodal_vision": True,
        "offline_fallback_ready": True,
    }


def _encode_image_for_gemini(image_bgr: np.ndarray, max_dim: int = 1024) -> tuple[str, str]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    resized = (
        cv2.resize(
            image_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else image_bgr
    )
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode image for Gemini")
    return "image/jpeg", base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_data_url_bytes(data_url: str) -> tuple[str, str] | None:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        return None
    if ";base64," not in data_url:
        return None
    header, b64 = data_url.split(";base64,", 1)
    mime = header.replace("data:", "", 1).strip()
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        return None
    return mime, b64


def _compact_context(context: dict[str, Any]) -> dict[str, Any]:
    """Strip large base64 data URIs from analysis context before sending to LLM."""
    cleaned: dict[str, Any] = {}
    for k, v in (context or {}).items():
        if isinstance(v, str) and v.startswith("data:image/"):
            continue
        if k == "faces" and isinstance(v, list):
            cleaned["faces"] = [
                {
                    fk: fv
                    for fk, fv in face.items()
                    if not (isinstance(fv, str) and fv.startswith("data:image/"))
                }
                for face in v
                if isinstance(face, dict)
            ]
        elif k == "forensics" and isinstance(v, dict):
            fcopy: dict[str, Any] = {}
            for fk, fv in v.items():
                if isinstance(fv, dict):
                    fcopy[fk] = {
                        sk: sv
                        for sk, sv in fv.items()
                        if not (isinstance(sv, str) and sv.startswith("data:image/"))
                    }
                else:
                    fcopy[fk] = fv
            cleaned["forensics"] = fcopy
        else:
            cleaned[k] = v
    return cleaned


def _call_gemini(
    *,
    api_key: str,
    model_name: str,
    contents: list[dict[str, Any]],
    system_instruction: str,
    json_schema: dict[str, Any] | None = None,
) -> str:
    chosen_model = (
        model_name if model_name in SUPPORTED_GEMINI_MODELS else DEFAULT_GEMINI_MODEL
    )
    url = f"{GEMINI_API_BASE}/{chosen_model}:generateContent"

    gen_cfg: dict[str, Any] = {"temperature": 0.3, "maxOutputTokens": 1200}
    if json_schema is not None:
        gen_cfg["responseMimeType"] = "application/json"
        gen_cfg["responseSchema"] = json_schema

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }

    resp = requests.post(
        url,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        json=payload,
        timeout=45,
    )
    if resp.status_code != 200:
        detail = resp.text[:300]
        try:
            err_json = resp.json()
            detail = err_json.get("error", {}).get("message", detail)
        except Exception:
            pass
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {detail}")

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidate responses")
    parts = candidates[0].get("content", {}).get("parts") or []
    text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
    if not text_chunks:
        raise RuntimeError("Gemini response contained no text output")
    return "\n".join(text_chunks).strip()


def _first_numeric(mapping: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _offline_structured_review(context: dict[str, Any], has_image: bool) -> dict[str, Any]:
    """Deterministic fallback review when no Gemini API key is configured."""
    compact = _compact_context(context)
    score = _first_numeric(compact, "fake_class_percentage", "clip_fake_class_percentage")
    cal = compact.get("calibration") or {}
    verdict = cal.get("verdict") or compact.get("classification") or "Pending"
    agreement = cal.get("model_agreement") or "Single signal"
    x_pct = _first_numeric(compact, "xception_fake_percentage", "xception_clip_percentage")
    e_pct = _first_numeric(compact, "efficientnet_fake_percentage", "efficientnet_clip_percentage")
    ai_pct = _first_numeric(compact, "ai_generated_percentage")
    if ai_pct is None:
        ai_pct = _first_numeric(cal, "ai_generated_percentage")
    threat_source = compact.get("threat_source") or cal.get("threat_source")
    forensics = compact.get("forensics") or {}
    indicators = forensics.get("indicators") or []

    score_phrase = f"{score:.2f}%" if score is not None else "N/A"
    threat_clause = f"; signal: {threat_source}" if threat_source else ""
    summary = (
        f"CIVICAL's calibrated verdict is {verdict} (overall score {score_phrase}; {agreement}{threat_clause}). "
        "This offline summary synthesizes your detector telemetry without calling an external LLM."
    )

    visual_notes = []
    if has_image:
        visual_notes.append(
            "Connect a Gemini API key in the Copilot panel to inspect facial texture, lighting consistency, "
            "ear/hairline blending, and background anomalies directly via Gemini Vision."
        )
    if isinstance(ai_pct, (int, float)):
        visual_notes.append(
            f"Full-scene AI-Generated Photo Detector (SwinV2 + SigLIP) scored {ai_pct:.2f}% synthetic likelihood."
        )
    if compact.get("faces_detected", 0) == 0 and forensics:
        visual_notes.append(
            "No human face was detected, so neural face-swap detectors were skipped and full-scene AI-generation "
            "plus ELA, 2D FFT spectral energy, and file metadata were evaluated."
        )
    elif isinstance(x_pct, (int, float)) and isinstance(e_pct, (int, float)):
        diff = abs(x_pct - e_pct)
        if diff > 25:
            visual_notes.append(
                f"XceptionNet ({x_pct}%) and EfficientNet-B4 ({e_pct}%) diverged by {diff:.1f} points, "
                "which often occurs with heavy compression or non-standard lighting."
            )
        else:
            visual_notes.append(
                f"XceptionNet ({x_pct}%) and EfficientNet-B4 ({e_pct}%) align closely on this input."
            )

    tech_notes = [
        f"{ind.get('signal')}: {ind.get('detail')}"
        for ind in indicators[:3]
        if isinstance(ind, dict)
    ]
    if not tech_notes:
        tech_notes.append(
            "Grad-CAM highlights regions that influenced the convolutional classifier, not guaranteed manipulation pixels."
        )

    steps = [
        "Run the image in the Robustness Stress-Test Lab to see if JPEG recompression shifts the score.",
        "Check original source provenance or EXIF metadata if authenticity matters for publishing.",
        "Configure a Gemini API key above to unlock full multimodal visual review and open-ended Q&A.",
    ]

    return {
        "mode": "offline_fallback",
        "model_used": "CIVICAL Offline Explainer",
        "executive_summary": summary,
        "visual_observations": visual_notes,
        "technical_interpretation": " ".join(tech_notes),
        "recommended_next_steps": steps,
        "confidence_caveat": (
            "Offline fallback summary only. Neural fake-class scores and forensic metrics are decision-support signals, not proof."
        ),
    }


def generate_copilot_review(
    *,
    context: dict[str, Any],
    image_bgr: np.ndarray | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    api_key_override: str | None = None,
) -> dict[str, Any]:
    api_key = resolve_gemini_key(api_key_override)
    compact = _compact_context(context)

    if not api_key:
        return _offline_structured_review(compact, has_image=image_bgr is not None)

    schema = {
        "type": "OBJECT",
        "properties": {
            "executive_summary": {"type": "STRING"},
            "visual_observations": {"type": "ARRAY", "items": {"type": "STRING"}},
            "technical_interpretation": {"type": "STRING"},
            "recommended_next_steps": {"type": "ARRAY", "items": {"type": "STRING"}},
            "confidence_caveat": {"type": "STRING"},
        },
        "required": [
            "executive_summary",
            "visual_observations",
            "technical_interpretation",
            "recommended_next_steps",
            "confidence_caveat",
        ],
    }

    system_instruction = (
        "You are CIVICAL's AI Forensic Copilot. Explain media authenticity results clearly, calmly, "
        "and accurately for everyday users. NEVER invent scores, metadata tags, or metrics that are "
        "not present in the provided JSON telemetry. When an image is attached, examine visual details "
        "such as facial symmetry, skin texture smoothing, hairline/ear boundaries, lighting consistency, "
        "teeth/eyes coherence, and background distortions, while clearly distinguishing visual observations "
        "from definitive proof."
    )

    prompt = (
        "Analyze the attached media (if provided) together with these CIVICAL detection and forensic results:\n"
        f"```json\n{json.dumps(compact, indent=2)}\n```\n"
        "Provide a clear, structured forensic copilot briefing."
    )

    parts: list[dict[str, Any]] = [{"text": prompt}]
    if image_bgr is not None:
        mime, b64 = _encode_image_for_gemini(image_bgr)
        parts.append({"inline_data": {"mime_type": mime, "data": b64}})

    raw_text = _call_gemini(
        api_key=api_key,
        model_name=model_name,
        contents=[{"role": "user", "parts": parts}],
        system_instruction=system_instruction,
        json_schema=schema,
    )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = {
            "executive_summary": raw_text,
            "visual_observations": [],
            "technical_interpretation": "",
            "recommended_next_steps": [],
            "confidence_caveat": "Model returned unstructured text.",
        }

    chosen_model = (
        model_name if model_name in SUPPORTED_GEMINI_MODELS else DEFAULT_GEMINI_MODEL
    )
    return {
        "mode": "gemini_live",
        "model_used": chosen_model,
        **parsed,
    }


def chat_copilot(
    *,
    messages: list[dict[str, str]],
    context: dict[str, Any],
    image_data_url: str | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    api_key_override: str | None = None,
) -> dict[str, Any]:
    api_key = resolve_gemini_key(api_key_override)
    compact = _compact_context(context)

    valid_messages = [
        m for m in (messages or []) if str(m.get("content", "")).strip()
    ]
    if not valid_messages:
        raise ValueError("At least one non-empty message is required")

    if not api_key:
        last_q = ""
        for msg in reversed(valid_messages):
            if msg.get("role") == "user":
                last_q = str(msg.get("content", "")).strip()
                break
        review = _offline_structured_review(compact, has_image=bool(image_data_url))
        reply = (
            f"[Offline Copilot Fallback] Regarding your question (\"{last_q[:80]}\"): "
            f"{review['executive_summary']} {review['technical_interpretation']} "
            "Add your Google Gemini API key above for interactive multimodal Q&A."
        )
        return {
            "mode": "offline_fallback",
            "model_used": "CIVICAL Offline Explainer",
            "reply": reply,
        }

    system_instruction = (
        "You are CIVICAL's interactive AI Forensic Copilot. Answer user questions concisely and "
        "helpfully using ONLY the attached image (if provided) and the observed CIVICAL analysis "
        "telemetry below. Never fabricate metrics or claim 100% certainty.\n\n"
        f"Active Scan Telemetry:\n{json.dumps(compact, indent=2)}"
    )

    contents: list[dict[str, Any]] = []
    inline_img = _extract_data_url_bytes(image_data_url) if image_data_url else None
    attached = False

    for msg in messages[-12:]:
        role = "model" if msg.get("role") in {"assistant", "model"} else "user"
        text = str(msg.get("content", "")).strip()
        if not text:
            continue
        parts: list[dict[str, Any]] = [{"text": text}]
        if role == "user" and inline_img and not attached:
            mime, b64 = inline_img
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})
            attached = True
        contents.append({"role": role, "parts": parts})

    if not contents:
        raise ValueError("At least one user message is required")

    reply = _call_gemini(
        api_key=api_key,
        model_name=model_name,
        contents=contents,
        system_instruction=system_instruction,
        json_schema=None,
    )
    chosen_model = (
        model_name if model_name in SUPPORTED_GEMINI_MODELS else DEFAULT_GEMINI_MODEL
    )
    return {
        "mode": "gemini_live",
        "model_used": chosen_model,
        "reply": reply,
    }
