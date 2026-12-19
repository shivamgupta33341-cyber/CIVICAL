"""Image forensics toolkit for CIVICAL.

Provides model-agnostic forensic signals that work on any uploaded image
(even when no human face is detected):
  - Error Level Analysis (ELA)
  - 2D FFT Frequency Spectrum Analysis
  - Local Noise / Sharpness Consistency Analysis
  - EXIF / PNG / XMP / AI-Generator Metadata Inspection
"""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps


AI_SOFTWARE_PATTERNS = [
    (
        "IPTC Trained Algorithmic Media",
        re.compile(r"trainedAlgorithmicMedia|compositeWithTrainedAlgorithmicMedia", re.I),
    ),
    (
        "OpenAI / ChatGPT / DALL-E",
        re.compile(r"dall[\s_-]?e|openai|chatgpt|gpt[\s_-]?4o|gpt[\s_-]?image", re.I),
    ),
    (
        "Google AI / Gemini / Imagen / SynthID",
        re.compile(r"made with google ai|google[\s_-]?ai|imagen|synthid|\bgemini\b", re.I),
    ),
    (
        "FLUX / Black Forest Labs",
        re.compile(r"black[\s_-]?forest[\s_-]?labs|\bflux(?:\s*[12]|\s*dev|\s*pro|\s*schnell)\b", re.I),
    ),
    (
        "Stable Diffusion / SDXL",
        re.compile(
            r"stable[\s_-]?diffusion|automatic1111|sdxl|\bsd3\b|invokeai|fooocus|swarmui|civitai|dreamstudio|novelai|steps:\s*\d+,\s*sampler:|cfg\s+scale:\s*[\d.]+",
            re.I,
        ),
    ),
    ("ComfyUI", re.compile(r"comfyui", re.I)),
    ("Midjourney", re.compile(r"midjourney|\bmj[\s_-]?v[4567]\b", re.I)),
    ("Adobe Firefly", re.compile(r"firefly", re.I)),
    (
        "AI Generator (Ideogram / Leonardo / Recraft / Grok)",
        re.compile(
            r"ideogram|leonardo[\s_-]?ai|recraft|bing[\s_-]?image[\s_-]?creator|playground[\s_-]?ai|kandinsky|\bgrok\b",
            re.I,
        ),
    ),
    ("C2PA Content Credentials", re.compile(r"c2pa|jumb|contentcredentials", re.I)),
    (
        "Editing / Enhancement Software",
        re.compile(r"photoshop|lightroom|\bgimp\b|snapseed|facetune|remini", re.I),
    ),
]

NON_AI_GENERATOR_MARKERS = {
    "Editing / Enhancement Software",
    "C2PA Content Credentials",
}


def _encode_png(image_bgr: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _encode_jpeg(image_bgr: np.ndarray, quality: int = 86) -> str:
    success, encoded = cv2.imencode(
        ".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not success:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _resize_for_preview(image_bgr: np.ndarray, max_dim: int = 512) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 1.0:
        return image_bgr
    return cv2.resize(
        image_bgr,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def compute_ela(image_bgr: np.ndarray, quality: int = 90) -> dict[str, Any]:
    """Perform Error Level Analysis by re-compressing at fixed JPEG quality."""
    ok, buf = cv2.imencode(
        ".jpg",
        image_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("ELA recompression failed")

    recompressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    diff = cv2.absdiff(image_bgr, recompressed).astype(np.float32)

    gray_diff = diff.mean(axis=2)
    ela_mean = float(np.mean(gray_diff))
    ela_std = float(np.std(gray_diff))
    ela_max = float(np.max(gray_diff))
    ela_p95 = float(np.percentile(gray_diff, 95))

    # Block-level spatial discrepancy in ELA (helps detect local splicing)
    bh, bw = max(1, gray_diff.shape[0] // 8), max(1, gray_diff.shape[1] // 8)
    block_means = []
    for r in range(0, gray_diff.shape[0] - bh + 1, bh):
        for c in range(0, gray_diff.shape[1] - bw + 1, bw):
            block_means.append(float(np.mean(gray_diff[r : r + bh, c : c + bw])))
    block_cv = (
        float(np.std(block_means) / (np.mean(block_means) + 1e-6))
        if block_means
        else 0.0
    )

    # Normalize amplified visualization for clear visual inspection
    scale = 255.0 / max(ela_p95 * 1.8, 12.0)
    amplified = np.clip(diff * scale, 0, 255).astype(np.uint8)
    heat_gray = np.clip(gray_diff * scale, 0, 255).astype(np.uint8)
    ela_heatmap = cv2.applyColorMap(heat_gray, cv2.COLORMAP_INFERNO)

    preview_amp = _resize_for_preview(amplified, 420)
    preview_heat = _resize_for_preview(ela_heatmap, 420)

    return {
        "ela_mean": round(ela_mean, 3),
        "ela_std": round(ela_std, 3),
        "ela_max": round(ela_max, 2),
        "ela_p95": round(ela_p95, 3),
        "ela_spatial_cv": round(block_cv, 3),
        "ela_image": _encode_jpeg(preview_amp),
        "ela_heatmap": _encode_jpeg(preview_heat),
    }


def compute_fft_spectrum(image_bgr: np.ndarray) -> dict[str, Any]:
    """Compute centered 2D FFT magnitude spectrum and spectral energy ratios."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Resize large images consistently for standardized frequency metrics
    h, w = gray.shape
    if max(h, w) > 512:
        scale = 512.0 / max(h, w)
        gray = cv2.resize(
            gray,
            (max(32, int(w * scale)), max(32, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = gray.shape

    # Hann window reduces boundary spectral leakage
    win_y = np.hanning(h)[:, None]
    win_x = np.hanning(w)[None, :]
    windowed = (gray - np.mean(gray)) * (win_y * win_x)

    fshift = np.fft.fftshift(np.fft.fft2(windowed))
    magnitude = np.abs(fshift)
    log_mag = np.log1p(magnitude)

    # Radial frequency bands
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = max(1.0, float(min(cy, cx)))

    power = magnitude ** 2
    total_power = float(np.sum(power)) + 1e-12
    low_mask = dist <= (0.15 * max_r)
    mid_mask = (dist > (0.15 * max_r)) & (dist <= (0.45 * max_r))
    high_mask = dist > (0.45 * max_r)

    low_ratio = float(np.sum(power[low_mask]) / total_power)
    mid_ratio = float(np.sum(power[mid_mask]) / total_power)
    high_ratio = float(np.sum(power[high_mask]) / total_power)

    # Check high-frequency peak spikes (GAN / checkerboard upsampling indicator)
    high_vals = log_mag[high_mask]
    hf_peak_ratio = (
        float(np.max(high_vals) / (np.mean(high_vals) + 1e-6))
        if high_vals.size > 0
        else 1.0
    )

    norm_mag = log_mag / max(float(np.max(log_mag)), 1e-6)
    mag_u8 = np.uint8(np.clip(norm_mag * 255.0, 0, 255))
    fft_color = cv2.applyColorMap(mag_u8, cv2.COLORMAP_MAGMA)
    fft_color = cv2.resize(fft_color, (320, 320), interpolation=cv2.INTER_CUBIC)

    return {
        "low_freq_ratio": round(low_ratio, 4),
        "mid_freq_ratio": round(mid_ratio, 4),
        "high_freq_ratio": round(high_ratio, 4),
        "high_freq_peak_ratio": round(hf_peak_ratio, 3),
        "fft_spectrum": _encode_jpeg(fft_color),
    }


def compute_noise_and_sharpness(image_bgr: np.ndarray) -> dict[str, Any]:
    """Estimate image sharpness and block-wise sensor noise consistency."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(np.var(laplacian))

    # High-pass noise residual via Gaussian subtraction
    denoised = cv2.GaussianBlur(gray, (5, 5), 1.2)
    residual = gray - denoised
    global_noise_std = float(np.std(residual))

    bh, bw = max(16, gray.shape[0] // 6), max(16, gray.shape[1] // 6)
    block_stds = []
    for r in range(0, gray.shape[0] - bh + 1, bh):
        for c in range(0, gray.shape[1] - bw + 1, bw):
            block_stds.append(float(np.std(residual[r : r + bh, c : c + bw])))

    noise_block_cv = (
        float(np.std(block_stds) / (np.mean(block_stds) + 1e-6))
        if block_stds
        else 0.0
    )

    return {
        "laplacian_variance": round(sharpness, 2),
        "noise_residual_std": round(global_noise_std, 3),
        "noise_block_cv": round(noise_block_cv, 3),
    }


def inspect_metadata(raw_bytes: bytes) -> dict[str, Any]:
    """Extract safe EXIF, PNG text chunks, XMP strings, and AI-software clues."""
    exif_summary: dict[str, str] = {}
    png_chunks: dict[str, str] = {}
    detected_tools: list[str] = []
    has_exif = False
    has_gps = False
    has_icc_profile = False
    total_exif_tags = 0
    img_format = "UNKNOWN"
    color_mode = "UNKNOWN"
    dimensions = [0, 0]

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img_format = str(img.format or "UNKNOWN")
        color_mode = str(img.mode or "UNKNOWN")
        dimensions = [int(img.width), int(img.height)]

        exif = img.getexif()
        total_exif_tags = len(exif) if exif else 0
        allowed_exif_tags = {
            "Make",
            "Model",
            "Software",
            "DateTime",
            "DateTimeOriginal",
            "DateTimeDigitized",
            "Artist",
            "Copyright",
            "ImageDescription",
            "LensMake",
            "LensModel",
            "ExposureTime",
            "FNumber",
            "ISOSpeedRatings",
            "FocalLength",
            "UserComment",
            "CameraOwnerName",
            "BodySerialNumber",
        }
        if exif and len(exif) > 0:
            has_exif = True
            for tag_id, value in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name == "GPSInfo":
                    has_gps = True
                    continue
                if tag_name in allowed_exif_tags:
                    text = str(value).strip()
                    if text:
                        exif_summary[tag_name] = text[:160]

            # Walk Exif SubIFD (0x8769) for camera/lens/timestamp/serial tags
            try:
                sub_ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
                if isinstance(sub_ifd, dict):
                    total_exif_tags += len(sub_ifd)
                    for tag_id, value in sub_ifd.items():
                        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                        if tag_name in allowed_exif_tags:
                            text = str(value).strip()
                            if text:
                                exif_summary.setdefault(tag_name, text[:160])
            except Exception:
                pass

            # Walk GPS IFD (0x8825) cleanly for privacy audit
            try:
                gps_ifd = exif.get_ifd(0x8825) if hasattr(exif, "get_ifd") else {}
                if isinstance(gps_ifd, dict) and gps_ifd:
                    has_gps = True
                    total_exif_tags += len(gps_ifd)
                    for tag_id, value in gps_ifd.items():
                        gps_name = ExifTags.GPSTAGS.get(tag_id, f"GPS_{tag_id}")
                        if gps_name in {"GPSLatitude", "GPSLongitude", "GPSAltitude", "GPSDateStamp"}:
                            exif_summary[gps_name] = str(value)[:120]
            except Exception:
                pass

        skip_binary_keys = {"exif", "icc_profile", "photoshop", "mpo"}
        has_icc_profile = "icc_profile" in {str(k).lower() for k in (img.info or {}).keys()}
        for key, val in (img.info or {}).items():
            key_str = str(key)
            if key_str.lower() in skip_binary_keys:
                continue
            if isinstance(val, (str, bytes)):
                text = (
                    val.decode("utf-8", errors="ignore")
                    if isinstance(val, bytes)
                    else val
                ).replace("\x00", " ").strip()
                if text and len(png_chunks) < 30 and (
                    key_str.lower()
                    in {
                        "software",
                        "parameters",
                        "prompt",
                        "workflow",
                        "comment",
                        "description",
                        "source",
                        "dream",
                        "author",
                        "creator",
                        "xml:com.adobe.xmp",
                        "xmp",
                    }
                    or any(
                        tok in text.lower()
                        for tok in ("ai", "diffusion", "midjourney", "c2pa", "trainedalgorithmic", "google", "openai", "flux", "comfy")
                    )
                ):
                    png_chunks[key_str] = text[:260]

    # Scan header/XMP/JUMBF byte windows (stop before JPEG Start-of-Scan entropy 0xFFDA)
    scan_limit = raw_bytes[:262_144]
    if raw_bytes.startswith(b"\xff\xd8"):
        sos_pos = raw_bytes.find(b"\xff\xda")
        if sos_pos != -1:
            scan_limit = raw_bytes[: min(sos_pos, 262_144)]
    head_text = scan_limit.decode("latin-1", errors="ignore")
    tail_text = (
        raw_bytes[-65_536:].decode("latin-1", errors="ignore")
        if len(raw_bytes) > 262_144 and not raw_bytes.startswith(b"\xff\xd8")
        else ""
    )
    combined_text = " ".join(
        [head_text, tail_text, *exif_summary.values(), *png_chunks.values()]
    )
    for label, pattern in AI_SOFTWARE_PATTERNS:
        if pattern.search(combined_text):
            detected_tools.append(label)

    has_ai_provenance = any(m not in NON_AI_GENERATOR_MARKERS for m in detected_tools)
    has_camera_exif = bool(
        has_exif
        and (exif_summary.get("Make") or exif_summary.get("Model"))
        and not has_ai_provenance
    )

    return {
        "format": img_format,
        "mode": color_mode,
        "width": dimensions[0],
        "height": dimensions[1],
        "file_size_kb": round(len(raw_bytes) / 1024.0, 1),
        "has_exif": has_exif,
        "has_gps": has_gps,
        "has_camera_exif": has_camera_exif,
        "has_icc_profile": has_icc_profile,
        "total_exif_tags": total_exif_tags,
        "exif": exif_summary,
        "text_chunks": png_chunks,
        "detected_software_markers": detected_tools,
        "has_ai_provenance_marker": has_ai_provenance,
    }


def analyze_image_forensics(image_bgr: np.ndarray, raw_bytes: bytes) -> dict[str, Any]:
    """Run full model-agnostic forensic analysis on any decoded image."""
    ela = compute_ela(image_bgr)
    fft = compute_fft_spectrum(image_bgr)
    noise = compute_noise_and_sharpness(image_bgr)
    metadata = inspect_metadata(raw_bytes)

    indicators: list[dict[str, str]] = []
    heuristic_score = 20.0

    # Metadata checks
    markers = metadata["detected_software_markers"]
    has_ai_provenance = bool(metadata.get("has_ai_provenance_marker"))
    if markers:
        if has_ai_provenance:
            heuristic_score += 68.0
            indicators.append(
                {
                    "severity": "high",
                    "signal": "AI Generator Signature",
                    "detail": f"Found AI provenance marker(s): {', '.join(markers)}.",
                }
            )
        else:
            heuristic_score += 18.0
            indicators.append(
                {
                    "severity": "medium",
                    "signal": "Editing / Credentials Tag",
                    "detail": f"Found metadata marker(s): {', '.join(markers)}.",
                }
            )
    elif not metadata["has_exif"] and metadata["format"] == "JPEG":
        heuristic_score += 8.0
        indicators.append(
            {
                "severity": "low",
                "signal": "Stripped EXIF Metadata",
                "detail": "JPEG contains no camera EXIF headers (common in web-saved or synthetic images).",
            }
        )
    elif metadata["exif"].get("Make") or metadata["exif"].get("Model"):
        heuristic_score -= 8.0
        indicators.append(
            {
                "severity": "info",
                "signal": "Camera Hardware EXIF Present",
                "detail": (
                    f"Device tags recorded: {metadata['exif'].get('Make', '')} "
                    f"{metadata['exif'].get('Model', '')}."
                ).strip(),
            }
        )

    # ELA spatial variance check
    if ela["ela_spatial_cv"] >= 0.85:
        heuristic_score += 20.0
        indicators.append(
            {
                "severity": "medium",
                "signal": "Non-Uniform Error Levels",
                "detail": (
                    f"ELA spatial variance CV={ela['ela_spatial_cv']:.2f} suggests "
                    "different compression histories across image regions."
                ),
            }
        )

    # High-frequency FFT peak spikes check
    if fft["high_freq_peak_ratio"] >= 2.2:
        heuristic_score += 15.0
        indicators.append(
            {
                "severity": "medium",
                "signal": "High-Frequency Spectral Peaks",
                "detail": (
                    f"FFT high-frequency peak ratio={fft['high_freq_peak_ratio']:.2f} "
                    "may reflect periodic upsampling or resampling artifacts."
                ),
            }
        )

    # Local noise residual inconsistency
    if noise["noise_block_cv"] >= 0.65:
        heuristic_score += 12.0
        indicators.append(
            {
                "severity": "medium",
                "signal": "Inconsistent Noise Floor",
                "detail": (
                    f"Block noise CV={noise['noise_block_cv']:.2f} indicates uneven "
                    "texture/sensor noise across image patches."
                ),
            }
        )

    if not indicators:
        indicators.append(
            {
                "severity": "info",
                "signal": "No Strong Forensic Anomaly Flagged",
                "detail": "ELA, spectral peak ratio, and noise floor appear relatively uniform.",
            }
        )

    heuristic_score = float(np.clip(heuristic_score, 5.0, 95.0))

    return {
        "forensic_anomaly_score": round(heuristic_score, 2),
        "has_ai_provenance_marker": has_ai_provenance,
        "has_camera_exif": bool(metadata.get("has_camera_exif")),
        "ela": ela,
        "fft": fft,
        "noise": noise,
        "metadata": metadata,
        "indicators": indicators,
        "note": (
            "Forensic signals inspect compression residuals (ELA), 2D frequency energy (FFT), "
            "local noise consistency, and file metadata. Social media recompression or "
            "legitimate editing tools can affect these metrics; they are supporting evidence, "
            "not definitive proof of authenticity."
        ),
    }


def strip_image_metadata(
    raw_bytes: bytes,
    original_filename: str = "image.jpg",
) -> tuple[bytes, str, str, str, str]:
    """Return a re-encoded copy of the image with EXIF, GPS, XMP, and text chunks stripped."""
    orig_sha = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        orig_fmt = (img.format or "JPEG").upper()
        transposed = ImageOps.exif_transpose(img)
        target_mode = "RGBA" if (orig_fmt in {"PNG", "WEBP"} and transposed.mode in {"RGBA", "LA", "PA"}) else "RGB"
        converted = transposed.convert(target_mode)
        clean_img = Image.frombytes(converted.mode, converted.size, converted.tobytes())
        clean_img.info.clear()

    out_buf = io.BytesIO()
    stem = Path(original_filename).stem or "image"
    if orig_fmt == "PNG":
        clean_img.save(out_buf, format="PNG", optimize=True)
        media_type = "image/png"
        clean_name = f"clean_{stem}.png"
    elif orig_fmt == "WEBP":
        clean_img.save(out_buf, format="WEBP", quality=92)
        media_type = "image/webp"
        clean_name = f"clean_{stem}.webp"
    else:
        clean_img.save(out_buf, format="JPEG", quality=94)
        media_type = "image/jpeg"
        clean_name = f"clean_{stem}.jpg"

    clean_bytes = out_buf.getvalue()
    clean_sha = hashlib.sha256(clean_bytes).hexdigest()
    return clean_bytes, media_type, clean_name, clean_sha, orig_sha
