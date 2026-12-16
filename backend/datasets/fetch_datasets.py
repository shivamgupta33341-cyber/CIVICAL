"""Download curated, balanced Real vs Fake image datasets for CIVICAL.

Sources (all public, unauthenticated):
1. CIPLab Real vs Fake Face Detection (minostauros/Real-and-Fake-Face-Detection on GitHub)
2. OpenRL DeepFakeFace InsightFace Swap vs Real (OpenRL/DeepFakeFace on Hugging Face)
3. OpenRL DeepFakeFace Diffusion AI vs Real (OpenRL/DeepFakeFace on Hugging Face)

Uses GitHub Contents API and HTTP Range requests on remote ZIP archives so
only the needed balanced subset of images is downloaded.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import time
from typing import Any
import zipfile

from PIL import Image
import requests


DATASETS_ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file-like object backed by HTTP Range requests."""

    def __init__(self, session: requests.Session, url: str, chunk_size: int = 1_048_576):
        super().__init__()
        self.session = session
        self.chunk_size = chunk_size
        self._pos = 0
        self._cache_start = 0
        self._cache_data = b""

        probe = self.session.get(
            url,
            headers={"Range": "bytes=0-0"},
            allow_redirects=True,
            timeout=20,
        )
        probe.raise_for_status()
        if probe.status_code != 206:
            raise RuntimeError(f"Server returned {probe.status_code} instead of 206 Partial Content")
        self.url = probe.url
        content_range = probe.headers.get("Content-Range", "")
        if "/" in content_range:
            self.size = int(content_range.split("/")[-1])
        else:
            raise RuntimeError(f"Server did not provide Content-Range for {url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self._pos = max(0, min(self.size, new_pos))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self._pos
        size = min(size, self.size - self._pos)
        if size == 0:
            return b""

        cache_end = self._cache_start + len(self._cache_data)
        if self._cache_start <= self._pos and (self._pos + size) <= cache_end:
            rel = self._pos - self._cache_start
            self._pos += size
            return self._cache_data[rel : rel + size]

        fetch_len = max(size, self.chunk_size)
        end = min(self.size - 1, self._pos + fetch_len - 1)
        resp = self.session.get(
            self.url,
            headers={"Range": f"bytes={self._pos}-{end}"},
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.content
        self._cache_start = self._pos
        self._cache_data = data
        chunk = data[:size]
        self._pos += len(chunk)
        return chunk


def _save_verified_jpeg(raw_bytes: bytes, dest_stem: Path, min_size: int = 64) -> tuple[Path, int, int] | None:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if min(w, h) < min_size:
            return None
        out_path = dest_stem.with_suffix(".jpg")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(out_path, format="JPEG", quality=92)
        return out_path, w, h


def _write_dataset_files(
    ds_dir: Path,
    meta: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    ds_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ds_dir / "manifest.csv"
    metadata_path = ds_dir / "metadata.json"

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

    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _find_github_real_fake_files(
    session: requests.Session,
    repo: str,
) -> tuple[str, list[str], list[str]]:
    """Inspect a GitHub repo via Contents API to find real/ and fake/ image paths."""
    repo_info = session.get(f"https://api.github.com/repos/{repo}", timeout=30)
    repo_info.raise_for_status()
    branch = repo_info.json().get("default_branch", "main")

    def list_dir(path: str = "") -> list[dict[str, Any]]:
        url = f"https://api.github.com/repos/{repo}/contents/{path}".rstrip("/")
        resp = session.get(url, params={"ref": branch}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else []

    real_paths: list[str] = []
    fake_paths: list[str] = []
    queue = [""]
    visited: set[str] = set()

    while queue and len(visited) < 25:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)
        entries = list_dir(current)
        for entry in entries:
            etype = entry.get("type")
            epath = entry.get("path", "")
            ename = entry.get("name", "").lower()
            if etype == "dir":
                if "real" in ename and "fake" not in ename:
                    files = [
                        f["path"]
                        for f in list_dir(epath)
                        if f.get("type") == "file"
                        and Path(f.get("name", "")).suffix.lower() in IMAGE_EXTS
                    ]
                    if files:
                        real_paths.extend(sorted(files))
                        continue
                if "fake" in ename and "real" not in ename:
                    files = [
                        f["path"]
                        for f in list_dir(epath)
                        if f.get("type") == "file"
                        and Path(f.get("name", "")).suffix.lower() in IMAGE_EXTS
                    ]
                    if files:
                        fake_paths.extend(sorted(files))
                        continue
                queue.append(epath)
            elif etype == "file" and Path(ename).suffix.lower() in IMAGE_EXTS:
                lower_path = epath.lower()
                if "/real/" in lower_path or "training_real/" in lower_path:
                    real_paths.append(epath)
                elif "/fake/" in lower_path or "training_fake/" in lower_path:
                    fake_paths.append(epath)
        if real_paths and fake_paths:
            break

    return branch, sorted(set(real_paths)), sorted(set(fake_paths))


def fetch_ciplab_dataset(session: requests.Session, per_category: int = 60) -> dict[str, Any]:
    """Fetch CIPLab Real vs Fake Face Detection subset from GitHub."""
    ds_id = "ciplab_real_vs_fake"
    ds_dir = DATASETS_ROOT / ds_id
    candidates = [
        ("minostauros/Real-and-Fake-Face-Detection", "CIPLab Real vs Fake Faces (Subset)"),
        ("SkyThonk/real-and-fake-face-detection", "Real vs Fake Face Benchmark (Subset)"),
    ]

    repo = ""
    name = ""
    branch = "main"
    real_paths: list[str] = []
    fake_paths: list[str] = []
    for cand_repo, cand_name in candidates:
        print(f"\n==> Checking github.com/{cand_repo} ...")
        try:
            b, rp, fp = _find_github_real_fake_files(session, cand_repo)
            if rp and fp:
                repo, name, branch, real_paths, fake_paths = cand_repo, cand_name, b, rp, fp
                break
        except Exception as exc:
            print(f"Skipping {cand_repo}: {exc}")

    if not real_paths or not fake_paths:
        raise RuntimeError("Could not find real/fake face image folders in GitHub sources")

    def pick_evenly(paths: list[str], count: int) -> list[str]:
        if len(paths) <= count:
            return paths
        step = len(paths) / count
        return [paths[int(i * step)] for i in range(count)]

    selected = [("real", p) for p in pick_evenly(real_paths, per_category)] + [
        ("fake", p) for p in pick_evenly(fake_paths, per_category)
    ]

    rows: list[dict[str, Any]] = []
    counts = {"real": 0, "fake": 0}
    subtypes: dict[str, int] = {}

    for idx, (category, rel_path) in enumerate(selected):
        raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{rel_path}"
        try:
            r = session.get(raw_url, timeout=30)
            r.raise_for_status()
            fname = Path(rel_path).stem
            subtype = "authentic_face"
            if category == "fake":
                lower = fname.lower()
                if lower.startswith("easy"):
                    subtype = "photoshop_easy"
                elif lower.startswith("mid"):
                    subtype = "photoshop_mid"
                elif lower.startswith("hard"):
                    subtype = "photoshop_hard"
                else:
                    subtype = "photoshop_edit"
            dest_stem = ds_dir / category / f"ciplab_{category}_{idx:04d}"
            saved = _save_verified_jpeg(r.content, dest_stem, min_size=64)
            if saved is None:
                continue
            out_path, w, h = saved
            counts[category] += 1
            subtypes[subtype] = subtypes.get(subtype, 0) + 1
            rows.append(
                {
                    "sample_id": out_path.stem,
                    "dataset": name,
                    "source_repo": f"github:{repo}",
                    "label": 0 if category == "real" else 1,
                    "category": category,
                    "subtype": subtype,
                    "width": w,
                    "height": h,
                    "image_path": str(out_path.relative_to(ds_dir)).replace("\\", "/"),
                }
            )
        except Exception:
            continue

    meta = {
        "id": ds_id,
        "name": name,
        "description": (
            "Expert-manipulated composite fake faces (easy/mid/hard) paired with real "
            "portrait photos from Yonsei CIPLab Real-and-Fake-Face-Detection."
        ),
        "domain": "composite_face_manipulation",
        "source_repo": f"github:{repo}",
        "real_count": counts["real"],
        "fake_count": counts["fake"],
        "total_count": len(rows),
        "subtype_counts": subtypes,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"Saved {len(rows)} images ({counts['real']} real, {counts['fake']} fake) to {ds_dir}")
    return _write_dataset_files(ds_dir, meta, rows)


def _extract_from_remote_zip(
    session: requests.Session,
    zip_url: str,
    count: int,
) -> list[tuple[str, bytes]]:
    range_file = HttpRangeFile(session, zip_url)
    samples: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(range_file) as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in IMAGE_EXTS
        ]
        members.sort(key=lambda info: info.header_offset)
        if not members:
            return samples
        # Take two contiguous clusters (start & middle) so HTTP Range cache hits almost every file
        half = max(1, count // 2)
        mid = len(members) // 2
        chosen = members[: half + 5] + members[mid : mid + (count - half) + 5]
        for info in chosen:
            if len(samples) >= count:
                break
            try:
                data = zf.read(info)
                samples.append((Path(info.filename).name, data))
            except Exception:
                continue
    return samples


def fetch_openrl_datasets(session: requests.Session) -> list[dict[str, Any]]:
    """Fetch balanced subsets from OpenRL/DeepFakeFace on Hugging Face via HTTP Range."""
    hf_base = "https://huggingface.co/datasets/OpenRL/DeepFakeFace/resolve/main"
    print("\n==> Reading OpenRL/DeepFakeFace real portraits (wiki.zip) ...", flush=True)
    real_pool = _extract_from_remote_zip(session, f"{hf_base}/wiki.zip", count=100)
    print(f"    loaded {len(real_pool)} real samples", flush=True)

    print("==> Reading OpenRL/DeepFakeFace InsightFace swaps (insight.zip) ...", flush=True)
    insight_pool = _extract_from_remote_zip(session, f"{hf_base}/insight.zip", count=50)
    print(f"    loaded {len(insight_pool)} insight samples", flush=True)

    print("==> Reading OpenRL/DeepFakeFace Diffusion Text2Img (text2img.zip) ...", flush=True)
    text2img_pool = _extract_from_remote_zip(session, f"{hf_base}/text2img.zip", count=25)
    print(f"    loaded {len(text2img_pool)} text2img samples", flush=True)

    print("==> Reading OpenRL/DeepFakeFace Diffusion Inpainting (inpainting.zip) ...", flush=True)
    inpaint_pool = _extract_from_remote_zip(session, f"{hf_base}/inpainting.zip", count=25)
    print(f"    loaded {len(inpaint_pool)} inpainting samples", flush=True)

    specs = [
        {
            "id": "openrl_deepfake_insight",
            "name": "OpenRL InsightFace Deepfakes (Subset)",
            "description": (
                "Neural face-swapped portraits (InsightFace) paired with real IMDB-WIKI "
                "portraits from OpenRL/DeepFakeFace."
            ),
            "domain": "neural_face_swap",
            "real_items": [(n, b, "imdb_wiki_real") for n, b in real_pool[:50]],
            "fake_items": [(n, b, "insightface_swap") for n, b in insight_pool[:50]],
        },
        {
            "id": "openrl_ai_diffusion",
            "name": "OpenRL AI Diffusion Faces (Subset)",
            "description": (
                "Synthetic portraits generated via Stable Diffusion Text2Img and Inpainting "
                "paired with real IMDB-WIKI portraits from OpenRL/DeepFakeFace."
            ),
            "domain": "ai_diffusion_face",
            "real_items": [(n, b, "imdb_wiki_real") for n, b in real_pool[50:100]],
            "fake_items": (
                [(n, b, "sd_text2img") for n, b in text2img_pool[:25]]
                + [(n, b, "sd_inpainting") for n, b in inpaint_pool[:25]]
            ),
        },
    ]

    metas: list[dict[str, Any]] = []
    for spec in specs:
        ds_dir = DATASETS_ROOT / spec["id"]
        rows: list[dict[str, Any]] = []
        counts = {"real": 0, "fake": 0}
        subtypes: dict[str, int] = {}

        combined = [("real", n, b, st) for n, b, st in spec["real_items"]] + [
            ("fake", n, b, st) for n, b, st in spec["fake_items"]
        ]
        for idx, (category, orig_name, raw_bytes, subtype) in enumerate(combined):
            try:
                dest_stem = ds_dir / category / f"{spec['id']}_{category}_{idx:04d}"
                saved = _save_verified_jpeg(raw_bytes, dest_stem, min_size=64)
                if saved is None:
                    continue
                out_path, w, h = saved
                counts[category] += 1
                subtypes[subtype] = subtypes.get(subtype, 0) + 1
                rows.append(
                    {
                        "sample_id": out_path.stem,
                        "dataset": spec["name"],
                        "source_repo": "huggingface:OpenRL/DeepFakeFace",
                        "label": 0 if category == "real" else 1,
                        "category": category,
                        "subtype": subtype,
                        "width": w,
                        "height": h,
                        "image_path": str(out_path.relative_to(ds_dir)).replace("\\", "/"),
                    }
                )
            except Exception:
                continue

        meta = {
            "id": spec["id"],
            "name": spec["name"],
            "description": spec["description"],
            "domain": spec["domain"],
            "source_repo": "huggingface:OpenRL/DeepFakeFace",
            "real_count": counts["real"],
            "fake_count": counts["fake"],
            "total_count": len(rows),
            "subtype_counts": subtypes,
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        print(
            f"Saved {len(rows)} images ({counts['real']} real, {counts['fake']} fake) to {ds_dir}",
            flush=True,
        )
        metas.append(_write_dataset_files(ds_dir, meta, rows))

    return metas


def main() -> None:
    session = requests.Session()
    session.headers.update({"User-Agent": "CIVICAL-DatasetFetcher/1.0"})
    summary: list[dict[str, Any]] = []

    ciplab_meta = DATASETS_ROOT / "ciplab_real_vs_fake" / "metadata.json"
    if ciplab_meta.is_file():
        print("Skipping ciplab_real_vs_fake (already downloaded)", flush=True)
        summary.append(json.loads(ciplab_meta.read_text(encoding="utf-8")))
    else:
        try:
            summary.append(fetch_ciplab_dataset(session, per_category=60))
        except Exception as exc:
            print(f"Dataset fetch warning (ciplab): {exc}", flush=True)

    openrl_meta = DATASETS_ROOT / "openrl_ai_diffusion" / "metadata.json"
    if openrl_meta.is_file():
        print("Skipping OpenRL datasets (already downloaded)", flush=True)
    else:
        try:
            summary.extend(fetch_openrl_datasets(session))
        except Exception as exc:
            print(f"Dataset fetch warning (OpenRL): {exc}", flush=True)

    print("\n=== ALL DATASETS READY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
