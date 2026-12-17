"""Download the pretrained FP16 AI-Generated Image Detector backbones from Hugging Face.

Populates:
  - backend/checkpoints/ai_gen_detector/swinv2  (haywoodsloan/ai-image-detector-deploy)
  - backend/checkpoints/ai_gen_detector/siglip  (Ateeqq/ai-vs-human-image-detector)
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import shutil
import tempfile

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


BACKEND_DIR = Path(__file__).resolve().parent
DEST_ROOT = BACKEND_DIR / "checkpoints" / "ai_gen_detector"

MODELS = [
    ("swinv2", "haywoodsloan/ai-image-detector-deploy"),
    ("siglip", "Ateeqq/ai-vs-human-image-detector"),
]


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    hf_tmp = Path(tempfile.gettempdir()) / "civical_hf_dl"
    os.environ.setdefault("HF_HOME", str(hf_tmp))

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
            low_cpu_mem_usage=True,
        )
        processor.save_pretrained(str(tmp_dir))
        model.save_pretrained(str(tmp_dir), safe_serialization=True)

        if out_dir.exists():
            shutil.rmtree(out_dir)
        tmp_dir.rename(out_dir)
        print(f"[OK] Saved {folder_name} -> {out_dir}", flush=True)

        del model, processor
        gc.collect()
        if hf_tmp.exists():
            shutil.rmtree(hf_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
