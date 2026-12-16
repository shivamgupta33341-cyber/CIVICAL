"""Create and upload the CIVICAL backend Docker Space to Hugging Face Spaces.

Uses huggingface_hub.HfApi so LFS weights (.pth) and folders upload cleanly
without altering the local Git repository history.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi, get_token


ROOT = Path(__file__).resolve().parents[1]

SPACE_README_TEMPLATE = """---
title: CIVICAL AI Backend
emoji: 🛡️
colorFrom: cyan
colorTo: slate
sdk: docker
app_port: 7860
---

# CIVICAL AI Detection & Forensics Backend

FastAPI + PyTorch deepfake detection, SwinV2/SigLIP AI-image detection,
ELA/FFT forensics, dataset evaluation, and Gemini Copilot backend.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy CIVICAL backend to Hugging Face Spaces")
    parser.add_argument(
        "--space",
        default=None,
        help="Target Space ID (<username>/<space-name>). Defaults to <hf_user>/civical-api.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Hugging Face Space as private.",
    )
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit(
            "No Hugging Face token found. Run '.\\backend\\.venv\\Scripts\\hf.exe auth login' "
            "with a WRITE token (or set HF_TOKEN) and retry."
        )

    api = HfApi(token=token)
    who = api.whoami()
    username = who.get("name")
    repo_id = args.space or f"{username}/civical-api"

    print(f"Creating/verifying Hugging Face Docker Space: {repo_id} ...", flush=True)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "space_stage"
        stage.mkdir(parents=True, exist_ok=True)

        # Copy Docker build files
        shutil.copy2(ROOT / "Dockerfile", stage / "Dockerfile")
        if (ROOT / ".dockerignore").is_file():
            shutil.copy2(ROOT / ".dockerignore", stage / ".dockerignore")
        (stage / "README.md").write_text(SPACE_README_TEMPLATE, encoding="utf-8")

        # Copy DeepfakeBench (excluding caches)
        shutil.copytree(
            ROOT / "DeepfakeBench",
            stage / "DeepfakeBench",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
        )

        # Copy backend (excluding venv, caches, local .env, SQLite DB, and ai_gen_detector cache)
        shutil.copytree(
            ROOT / "backend",
            stage / "backend",
            ignore=shutil.ignore_patterns(
                ".venv",
                "venv",
                "__pycache__",
                "*.pyc",
                ".env",
                "civical_history.db",
                "ai_gen_detector",
                "*_last_eval.json",
                "*.bak",
                "*.backup",
            ),
        )

        print("Uploading Space files and .pth checkpoints (LFS) ...", flush=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy CIVICAL backend Docker Space",
        )

    owner, name = repo_id.split("/", 1)
    space_url = f"https://huggingface.co/spaces/{repo_id}"
    api_url = f"https://{owner.lower()}-{name.lower().replace('_', '-')}.hf.space"
    print("\n=== HUGGING FACE SPACE DEPLOYED ===", flush=True)
    print(f"Space Page : {space_url}", flush=True)
    print(f"Backend URL: {api_url}", flush=True)


if __name__ == "__main__":
    main()
