"""Dataset registry, explorer, custom importer, and benchmark evaluation for CIVICAL."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Callable
import zipfile

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .calibration import calibrate_prediction


BACKEND_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = BACKEND_DIR / "datasets"
UADFV_BASE = BACKEND_DIR / "evaluation"
UADFV_MANIFEST = UADFV_BASE / "dataset" / "manifest.csv"


def _resolve_runtime_datasets_dir() -> Path:
    if not (os.getenv("VERCEL") or os.getenv("RENDER")) and os.access(
        DATASETS_DIR if DATASETS_DIR.exists() else BACKEND_DIR,
        os.W_OK,
    ):
        return DATASETS_DIR
    runtime = Path(tempfile.gettempdir()) / "civical_data" / "datasets"
    runtime.mkdir(parents=True, exist_ok=True)
    return runtime


RUNTIME_DATASETS_DIR = _resolve_runtime_datasets_dir()
REGISTRY_FILE = RUNTIME_DATASETS_DIR / "custom_registry.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or f"dataset_{int(time.time())}"


def _read_manifest_csv(manifest_path: Path, base_dir: Path, dataset_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            rel = str(row.get("image_path", "")).replace("\\", "/").lstrip("/")
            if not rel:
                continue
            full = (base_dir / rel).resolve()
            if not full.is_file():
                continue
            cat = str(row.get("category", "")).strip().lower()
            if cat not in {"real", "fake"}:
                lbl = str(row.get("label", "")).strip()
                cat = "real" if lbl == "0" else "fake"
            sample_id = row.get("sample_id") or f"{dataset_id}_{idx:04d}_{full.stem}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "category": cat,
                    "label": 0 if cat == "real" else 1,
                    "subtype": row.get("subtype") or (row.get("video_id") or cat),
                    "width": int(row["width"]) if str(row.get("width", "")).isdigit() else None,
                    "height": int(row["height"]) if str(row.get("height", "")).isdigit() else None,
                    "rel_path": rel,
                    "abs_path": full,
                }
            )
    return rows


def _scan_real_fake_folders(base_dir: Path, dataset_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for category, label in (("real", 0), ("fake", 1)):
        folder = base_dir / category
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rows.append(
                    {
                        "sample_id": f"{dataset_id}_{category}_{p.stem}",
                        "category": category,
                        "label": label,
                        "subtype": category,
                        "width": None,
                        "height": None,
                        "rel_path": str(p.relative_to(base_dir)).replace("\\", "/"),
                        "abs_path": p.resolve(),
                    }
                )
    return rows


def _load_custom_registry() -> dict[str, dict[str, Any]]:
    if not REGISTRY_FILE.is_file():
        return {}
    try:
        data = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_custom_registry(reg: dict[str, dict[str, Any]]) -> None:
    RUNTIME_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def _build_dataset_descriptor(
    ds_id: str,
    meta: dict[str, Any],
    base_dir: Path,
    manifest_path: Path | None = None,
    builtin: bool = True,
) -> dict[str, Any] | None:
    if not base_dir.is_dir():
        return None
    if manifest_path and manifest_path.is_file():
        rows = _read_manifest_csv(manifest_path, base_dir, ds_id)
    else:
        rows = _scan_real_fake_folders(base_dir, ds_id)

    if not rows:
        return None

    real_count = sum(1 for r in rows if r["category"] == "real")
    fake_count = sum(1 for r in rows if r["category"] == "fake")

    eval_cache_path = RUNTIME_DATASETS_DIR / f"{ds_id}_last_eval.json"
    if not eval_cache_path.is_file():
        eval_cache_path = DATASETS_DIR / f"{ds_id}_last_eval.json"
    last_eval = None
    if eval_cache_path.is_file():
        try:
            cached = json.loads(eval_cache_path.read_text(encoding="utf-8"))
            last_eval = {
                "evaluated_at": cached.get("evaluated_at"),
                "samples_evaluated": cached.get("samples_evaluated"),
                "ensemble_accuracy": cached.get("models", {})
                .get("Dual Ensemble", {})
                .get("accuracy"),
                "ensemble_auc": cached.get("models", {})
                .get("Dual Ensemble", {})
                .get("roc_auc"),
            }
        except Exception:
            last_eval = None

    return {
        "id": ds_id,
        "name": meta.get("name", ds_id),
        "description": meta.get("description", ""),
        "domain": meta.get("domain", "deepfake_images"),
        "source_repo": meta.get("source_repo", "local"),
        "real_count": real_count,
        "fake_count": fake_count,
        "total_count": len(rows),
        "subtype_counts": meta.get("subtype_counts", {}),
        "builtin": builtin,
        "base_dir": str(base_dir),
        "last_eval": last_eval,
        "_rows": rows,
    }


def list_datasets_internal() -> dict[str, dict[str, Any]]:
    datasets: dict[str, dict[str, Any]] = {}

    # 1. Existing UADFV frames
    if UADFV_MANIFEST.is_file():
        uadfv = _build_dataset_descriptor(
            "uadfv_frames",
            {
                "name": "UADFV Benchmark Frames",
                "description": (
                    "Video-extracted facial frames from the UADFV dataset "
                    "(98 videos, 3 frames per video at 25%/50%/75%)."
                ),
                "domain": "video_deepfake_frames",
                "source_repo": "UADFV (local evaluation dataset)",
                "subtype_counts": {"real_video_frame": 147, "fake_video_frame": 147},
            },
            UADFV_BASE,
            UADFV_MANIFEST,
            builtin=True,
        )
        if uadfv:
            datasets[uadfv["id"]] = uadfv

    # 2. Subfolders inside bundled backend/datasets/ and runtime uploads
    seen_roots: list[Path] = [DATASETS_DIR]
    if RUNTIME_DATASETS_DIR != DATASETS_DIR:
        seen_roots.append(RUNTIME_DATASETS_DIR)
    for root_dir in seen_roots:
        if not root_dir.is_dir():
            continue
        for child in sorted(root_dir.iterdir()):
            if not child.is_dir():
                continue
            ds_id = child.name
            meta_file = child / "metadata.json"
            manifest_file = child / "manifest.csv"
            meta: dict[str, Any] = {}
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            is_custom = (
                root_dir == RUNTIME_DATASETS_DIR and root_dir != DATASETS_DIR
            ) or ds_id.startswith("custom_") or bool(meta.get("custom"))
            desc = _build_dataset_descriptor(
                ds_id,
                meta,
                child,
                manifest_file if manifest_file.is_file() else None,
                builtin=not is_custom,
            )
            if desc:
                datasets[ds_id] = desc

    # 3. External local folder entries in custom_registry.json
    reg = _load_custom_registry()
    for ds_id, entry in reg.items():
        if ds_id in datasets:
            continue
        folder = Path(entry.get("folder_path", ""))
        manifest = folder / "manifest.csv"
        desc = _build_dataset_descriptor(
            ds_id,
            entry,
            folder,
            manifest if manifest.is_file() else None,
            builtin=False,
        )
        if desc:
            datasets[ds_id] = desc

    return datasets


def list_datasets() -> list[dict[str, Any]]:
    all_ds = list_datasets_internal()
    out = []
    for ds in all_ds.values():
        public_copy = {k: v for k, v in ds.items() if k not in {"_rows", "base_dir"}}
        out.append(public_copy)
    return out


def get_dataset_samples(
    dataset_id: str,
    *,
    category: str = "all",
    offset: int = 0,
    limit: int = 24,
    search: str = "",
) -> dict[str, Any]:
    all_ds = list_datasets_internal()
    ds = all_ds.get(dataset_id)
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found")

    rows = ds["_rows"]
    if category in {"real", "fake"}:
        rows = [r for r in rows if r["category"] == category]
    if search.strip():
        q = search.strip().lower()
        rows = [
            r
            for r in rows
            if q in r["sample_id"].lower() or q in str(r["subtype"]).lower()
        ]

    total = len(rows)
    offset = max(0, int(offset))
    limit = max(1, min(100, int(limit)))
    page = rows[offset : offset + limit]

    samples = [
        {
            "sample_id": r["sample_id"],
            "category": r["category"],
            "label": r["label"],
            "subtype": r["subtype"],
            "width": r["width"],
            "height": r["height"],
            "image_url": f"/api/datasets/{dataset_id}/image/{r['sample_id']}",
        }
        for r in page
    ]

    return {
        "dataset": {k: v for k, v in ds.items() if k not in {"_rows", "base_dir"}},
        "total_filtered": total,
        "offset": offset,
        "limit": limit,
        "samples": samples,
    }


def resolve_sample_file(dataset_id: str, sample_id: str) -> tuple[Path, dict[str, Any]]:
    all_ds = list_datasets_internal()
    ds = all_ds.get(dataset_id)
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found")
    base = Path(ds["base_dir"]).resolve()
    for r in ds["_rows"]:
        if r["sample_id"] == sample_id:
            target = Path(r["abs_path"]).resolve()
            if not target.is_relative_to(base):
                raise PermissionError("Invalid sample path")
            return target, r
    raise KeyError(f"Sample '{sample_id}' not found in '{dataset_id}'")


def _classify_zip_member(member_path: str) -> str | None:
    parts = [p.lower() for p in Path(member_path).parts[:-1]]
    joined = "/".join(parts)
    if any(tok in joined for tok in ("real", "authentic", "pristine", "original")):
        if not any(tok in joined for tok in ("fake", "deepfake", "synth")):
            return "real"
    if any(tok in joined for tok in ("fake", "deepfake", "manipulated", "synth", "ai_gen")):
        return "fake"
    return None


def _save_normalized_sample(
    raw_bytes: bytes, dest_stem: Path
) -> tuple[Path, int, int] | None:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if min(w, h) < 24:
            return None
        out_path = dest_stem.with_suffix(".jpg")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(out_path, format="JPEG", quality=92)
        return out_path, w, h


def _finalize_custom_dataset(
    ds_id: str,
    name: str,
    description: str,
    rows: list[dict[str, Any]],
    source_repo: str,
) -> dict[str, Any]:
    ds_dir = RUNTIME_DATASETS_DIR / ds_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    real_count = sum(1 for r in rows if r["category"] == "real")
    fake_count = sum(1 for r in rows if r["category"] == "fake")
    if real_count == 0 and fake_count == 0:
        raise ValueError("No valid images were imported")

    manifest_path = ds_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "dataset",
                "source_repo",
                "label",
                "category",
                "subtype",
                "width",
                "height",
                "image_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "id": ds_id,
        "name": name,
        "description": description or "Custom user-imported image dataset.",
        "domain": "custom_upload",
        "source_repo": source_repo,
        "custom": True,
        "real_count": real_count,
        "fake_count": fake_count,
        "total_count": len(rows),
        "subtype_counts": {"real": real_count, "fake": fake_count},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (ds_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def import_zip_dataset(name: str, description: str, zip_bytes: bytes) -> dict[str, Any]:
    ds_id = f"custom_{_slugify(name)}_{int(time.time()) % 100000}"
    ds_dir = RUNTIME_DATASETS_DIR / ds_id
    rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in IMAGE_EXTS
        ]
        if len(members) > 600:
            raise ValueError("ZIP dataset supports up to 600 images per import")

        for idx, info in enumerate(members):
            category = _classify_zip_member(info.filename)
            if category is None:
                continue
            try:
                raw = zf.read(info)
                dest_stem = ds_dir / category / f"{ds_id}_{category}_{idx:04d}"
                saved = _save_normalized_sample(raw, dest_stem)
                if saved is None:
                    continue
                out_path, w, h = saved
                rows.append(
                    {
                        "sample_id": out_path.stem,
                        "dataset": name,
                        "source_repo": "zip_upload",
                        "label": 0 if category == "real" else 1,
                        "category": category,
                        "subtype": category,
                        "width": w,
                        "height": h,
                        "image_path": str(out_path.relative_to(ds_dir)).replace("\\", "/"),
                    }
                )
            except Exception:
                continue

    if not rows:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise ValueError(
            "No valid real/ or fake/ images found inside ZIP. "
            "Place images inside 'real/' and 'fake/' folders."
        )

    return _finalize_custom_dataset(ds_id, name, description, rows, "zip_upload")


def import_uploaded_files(
    name: str,
    description: str,
    real_payloads: list[tuple[str, bytes]],
    fake_payloads: list[tuple[str, bytes]],
) -> dict[str, Any]:
    ds_id = f"custom_{_slugify(name)}_{int(time.time()) % 100000}"
    ds_dir = RUNTIME_DATASETS_DIR / ds_id
    rows: list[dict[str, Any]] = []

    idx = 0
    for category, items in (("real", real_payloads), ("fake", fake_payloads)):
        for orig_name, raw in items:
            idx += 1
            try:
                dest_stem = ds_dir / category / f"{ds_id}_{category}_{idx:04d}"
                saved = _save_normalized_sample(raw, dest_stem)
                if saved is None:
                    continue
                out_path, w, h = saved
                rows.append(
                    {
                        "sample_id": out_path.stem,
                        "dataset": name,
                        "source_repo": "direct_upload",
                        "label": 0 if category == "real" else 1,
                        "category": category,
                        "subtype": Path(orig_name).stem[:32] or category,
                        "width": w,
                        "height": h,
                        "image_path": str(out_path.relative_to(ds_dir)).replace("\\", "/"),
                    }
                )
            except Exception:
                continue

    if not rows:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise ValueError("No valid JPG/PNG images were provided.")

    return _finalize_custom_dataset(ds_id, name, description, rows, "direct_upload")


def register_local_folder(name: str, description: str, folder_path: str) -> dict[str, Any]:
    folder = Path(folder_path).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"Folder not found: {folder}")

    manifest = folder / "manifest.csv"
    rows = (
        _read_manifest_csv(manifest, folder, "probe")
        if manifest.is_file()
        else _scan_real_fake_folders(folder, "probe")
    )
    if not rows:
        raise ValueError(
            "Folder must contain 'real/' and 'fake/' image subdirectories or a manifest.csv"
        )

    ds_id = f"custom_{_slugify(name)}_{int(time.time()) % 100000}"
    real_count = sum(1 for r in rows if r["category"] == "real")
    fake_count = sum(1 for r in rows if r["category"] == "fake")

    reg = _load_custom_registry()
    entry = {
        "id": ds_id,
        "name": name,
        "description": description or f"Linked local dataset at {folder}",
        "domain": "local_folder",
        "source_repo": f"local:{folder}",
        "folder_path": str(folder),
        "custom": True,
        "real_count": real_count,
        "fake_count": fake_count,
        "total_count": len(rows),
    }
    reg[ds_id] = entry
    _save_custom_registry(reg)
    return entry


def delete_custom_dataset(dataset_id: str) -> bool:
    all_ds = list_datasets_internal()
    ds = all_ds.get(dataset_id)
    if not ds:
        return False
    if ds.get("builtin", True):
        raise PermissionError("Built-in benchmark datasets cannot be deleted.")

    folder = RUNTIME_DATASETS_DIR / dataset_id
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)

    reg = _load_custom_registry()
    if dataset_id in reg:
        reg.pop(dataset_id)
        _save_custom_registry(reg)

    cache_file = RUNTIME_DATASETS_DIR / f"{dataset_id}_last_eval.json"
    if cache_file.is_file():
        cache_file.unlink(missing_ok=True)
    return True


def _compute_binary_metrics(
    y_true: list[int],
    scores_pct: list[float],
    threshold: float,
) -> dict[str, Any]:
    probs = [s / 100.0 for s in scores_pct]
    preds = [1 if s >= threshold else 0 for s in scores_pct]
    cm = confusion_matrix(y_true, preds, labels=[0, 1])

    has_both = len(set(y_true)) == 2
    auc = float(roc_auc_score(y_true, probs)) if has_both else None

    roc_points: list[dict[str, float]] = []
    if has_both:
        fpr, tpr, thresholds = roc_curve(y_true, probs)
        step = max(1, len(fpr) // 40)
        for idx in range(0, len(fpr), step):
            roc_points.append(
                {
                    "fpr": round(float(fpr[idx]), 4),
                    "tpr": round(float(tpr[idx]), 4),
                    "threshold": round(float(min(100.0, max(0.0, thresholds[idx] * 100.0))), 2),
                }
            )
        if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
            roc_points.append({"fpr": 1.0, "tpr": 1.0, "threshold": 0.0})

    return {
        "samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "roc_curve": roc_points,
    }


def _select_eval_rows(ds: dict[str, Any], sample_limit: int) -> list[dict[str, Any]]:
    rows = ds["_rows"]
    reals = [r for r in rows if r["category"] == "real"]
    fakes = [r for r in rows if r["category"] == "fake"]
    if not sample_limit or sample_limit <= 0:
        return reals + fakes

    half = max(1, sample_limit // 2)

    def even_pick(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if len(items) <= k:
            return items
        step = len(items) / k
        return [items[int(i * step)] for i in range(k)]

    return even_pick(reals, half) + even_pick(fakes, half)


def _evaluate_row(
    dataset_id: str,
    row: dict[str, Any],
    *,
    predict_fn: Callable[[Path, str], dict[str, Any]],
    detector: str,
    threshold: float,
) -> dict[str, Any]:
    try:
        pred = predict_fn(row["abs_path"], detector)
        x_score = float(pred["xception_score"])
        e_score = float(pred["efficientnet_score"])
        raw_ai = pred.get("ai_gen_score")
        ai_score = float(raw_ai) if raw_ai is not None else None
        raw_swin = pred.get("swinv2_score")
        swin_score = float(raw_swin) if raw_swin is not None else None
        has_camera_exif = bool(pred.get("has_camera_exif", False))
        cal = calibrate_prediction(
            x_score,
            e_score,
            threshold=threshold,
            ai_gen_pct=ai_score,
            swinv2_pct=swin_score,
            has_camera_exif=has_camera_exif,
        )
        ens_score = float(cal["ensemble_fake_percentage"])
        return {
            "sample_id": row["sample_id"],
            "category": row["category"],
            "true_label": int(row["label"]),
            "subtype": row["subtype"],
            "image_url": f"/api/datasets/{dataset_id}/image/{row['sample_id']}",
            "xception_score": round(x_score, 2),
            "efficientnet_score": round(e_score, 2),
            "ai_gen_score": round(ai_score, 2) if ai_score is not None else None,
            "swinv2_score": round(swin_score, 2) if swin_score is not None else None,
            "has_camera_exif": has_camera_exif,
            "ensemble_score": round(ens_score, 2),
            "predicted_label": 1 if ens_score >= threshold else 0,
            "verdict": cal["verdict"],
            "threat_source": cal.get("threat_source"),
            "correct": (1 if ens_score >= threshold else 0) == int(row["label"]),
            "face_method": pred.get("face_method", detector),
            "status": "ok",
        }
    except Exception as exc:
        return {
            "sample_id": row["sample_id"],
            "category": row["category"],
            "true_label": int(row["label"]),
            "subtype": row["subtype"],
            "image_url": f"/api/datasets/{dataset_id}/image/{row['sample_id']}",
            "status": "skipped",
            "error": str(exc)[:140],
        }


def plan_dataset_evaluation(dataset_id: str, sample_limit: int = 20) -> dict[str, Any]:
    """Return balanced sample IDs for incremental browser-driven evaluation."""
    all_ds = list_datasets_internal()
    ds = all_ds.get(dataset_id)
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found")
    selected = _select_eval_rows(ds, sample_limit)
    return {
        "dataset_id": dataset_id,
        "dataset_name": ds["name"],
        "samples_requested": len(selected),
        "sample_ids": [r["sample_id"] for r in selected],
    }


def evaluate_dataset_sample(
    dataset_id: str,
    sample_id: str,
    *,
    predict_fn: Callable[[Path, str], dict[str, Any]],
    detector: str = "mtcnn",
    threshold: float = 50.0,
) -> dict[str, Any]:
    """Evaluate a single sample from a registered dataset."""
    all_ds = list_datasets_internal()
    ds = all_ds.get(dataset_id)
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found")
    row = next((r for r in ds["_rows"] if r["sample_id"] == sample_id), None)
    if not row:
        raise KeyError(f"Sample '{sample_id}' not found in '{dataset_id}'")
    return _evaluate_row(
        dataset_id,
        row,
        predict_fn=predict_fn,
        detector=detector,
        threshold=threshold,
    )


def finalize_dataset_evaluation(
    dataset_id: str,
    predictions: list[dict[str, Any]],
    *,
    detector: str = "mtcnn",
    threshold: float = 50.0,
    samples_requested: int | None = None,
) -> dict[str, Any]:
    """Aggregate prediction rows into metrics, ROC curves, and cache the report."""
    all_ds = list_datasets_internal()
    ds = all_ds.get(dataset_id)
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found")

    valid_true: list[int] = []
    valid_x: list[float] = []
    valid_e: list[float] = []
    valid_ai: list[float] = []
    valid_ens: list[float] = []
    skipped = 0

    for item in predictions:
        if item.get("status") != "ok":
            skipped += 1
            continue
        valid_true.append(int(item["true_label"]))
        valid_x.append(float(item["xception_score"]))
        valid_e.append(float(item["efficientnet_score"]))
        if item.get("ai_gen_score") is not None:
            valid_ai.append(float(item["ai_gen_score"]))
        valid_ens.append(float(item["ensemble_score"]))

    if not valid_true:
        raise RuntimeError("No images in the selected dataset subset could be evaluated.")

    models_summary = {
        "XceptionNet": _compute_binary_metrics(valid_true, valid_x, threshold),
        "EfficientNet-B4": _compute_binary_metrics(valid_true, valid_e, threshold),
        "Dual Ensemble": _compute_binary_metrics(valid_true, valid_ens, threshold),
    }
    if len(valid_ai) == len(valid_true):
        models_summary["AI-Gen Detector"] = _compute_binary_metrics(
            valid_true, valid_ai, threshold
        )

    report = {
        "dataset_id": dataset_id,
        "dataset_name": ds["name"],
        "detector": detector,
        "threshold": float(threshold),
        "samples_requested": samples_requested if samples_requested is not None else len(predictions),
        "samples_evaluated": len(valid_true),
        "samples_skipped": skipped,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": models_summary,
        "predictions": predictions,
    }

    RUNTIME_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RUNTIME_DATASETS_DIR / f"{dataset_id}_last_eval.json"
    cache_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_dataset(
    dataset_id: str,
    *,
    predict_fn: Callable[[Path, str], dict[str, Any]],
    sample_limit: int = 40,
    detector: str = "mtcnn",
    threshold: float = 50.0,
) -> dict[str, Any]:
    """Run live dual-model evaluation over a balanced subset (or all) of a dataset."""
    all_ds = list_datasets_internal()
    ds = all_ds.get(dataset_id)
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found")

    selected = _select_eval_rows(ds, sample_limit)
    predictions = [
        _evaluate_row(
            dataset_id,
            row,
            predict_fn=predict_fn,
            detector=detector,
            threshold=threshold,
        )
        for row in selected
    ]
    return finalize_dataset_evaluation(
        dataset_id,
        predictions,
        detector=detector,
        threshold=threshold,
        samples_requested=len(selected),
    )


def get_last_evaluation_report(dataset_id: str) -> dict[str, Any] | None:
    for base in (RUNTIME_DATASETS_DIR, DATASETS_DIR):
        cache_path = base / f"{dataset_id}_last_eval.json"
        if cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))
    return None
