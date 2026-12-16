"""Download the pretrained FP16 AI-Generated Image Detector backbones from Hugging Face.

Populates:
  - backend/checkpoints/ai_gen_detector/swinv2  (haywoodsloan/ai-image-detector-deploy)
  - backend/checkpoints/ai_gen_detector/siglip  (Ateeqq/ai-vs-human-image-detector)
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


ROOT = Path(__file__).resolve().parents[1]
DEST_ROOT = ROOT / "backend" / "checkpoints" / "ai_gen_detector"

MODELS = [
    ("swinv2", "haywoodsloan/ai-image-detector-deploy"),
    ("siglip", "Ateeqq/ai-vs-human-image-detector"),
]


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    DEST_ROOT.mkdir(parents=True, exist_ok=True)

    for folder_name, model_id in MODELS:
        out_dir = DEST_ROOT / folder_name
        if (out_dir / "model.safetensors").is_file() and (out_dir / "config.json").is_file():
            print(f"[SKIP] {folder_name} already exists at {out_dir}")
            continue

        tmp_dir = DEST_ROOT / f".tmp_{folder_name}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

        print(f"[DOWNLOAD] Fetching {model_id} in FP16 ...", flush=True)
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForImageClassification.from_pretrained(
            model_id,
            dtype=torch.float16,
        )
        processor.save_pretrained(str(tmp_dir))
        model.save_pretrained(str(tmp_dir), safe_serialization=True)

        if out_dir.exists():
            shutil.rmtree(out_dir)
        tmp_dir.rename(out_dir)
        print(f"[OK] Saved {folder_name} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
