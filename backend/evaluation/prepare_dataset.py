
from pathlib import Path
import csv
import cv2

# ==========================================
# CIVICAL - UADFV DATASET PREPARATION
# ==========================================

# Original extracted dataset
SOURCE = Path(
    r"C:\Users\arpan\Downloads\fake_videos\fake_videos"
)

# Current evaluation folder
BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "dataset" / "test"
MANIFEST = BASE / "dataset" / "manifest.csv"

# Sample at 25%, 50% and 75% of each video
SAMPLE_POINTS = [0.25, 0.50, 0.75]

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}


def extract_frames(video_path, category, label):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Cannot open:", video_path.name)
        return []

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    if total_frames <= 0:
        cap.release()
        print("Invalid video:", video_path.name)
        return []

    output_folder = OUTPUT / category
    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    used_indices = set()

    for number, position in enumerate(
        SAMPLE_POINTS, start=1
    ):
        frame_index = min(
            total_frames - 1,
            int(total_frames * position)
        )

        if frame_index in used_indices:
            continue

        used_indices.add(frame_index)

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = cap.read()

        if not success or frame is None:
            print(
                "Frame read failed:",
                video_path.name,
                frame_index
            )
            continue

        output_name = (
            f"{video_path.stem}_frame_{number:02d}.jpg"
        )

        output_path = output_folder / output_name

        saved = cv2.imwrite(
            str(output_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 92]
        )

        if not saved:
            print("Image save failed:", output_name)
            continue

        timestamp = (
            round(frame_index / fps, 3)
            if fps > 0
            else ""
        )

        rows.append({
            "dataset": "UADFV",
            "video_id": f"{category}/{video_path.stem}",
            "source_video": str(
                video_path.relative_to(SOURCE)
            ),
            "label": label,
            "category": category,
            "frame_index": frame_index,
            "time_seconds": timestamp,
            "image_path": str(
                output_path.relative_to(BASE)
            ),
        })

    cap.release()
    return rows


def main():
    print("=" * 50)
    print("CIVICAL - UADFV DATASET PREPARATION")
    print("=" * 50)

    if not SOURCE.is_dir():
        print("Dataset folder not found:", SOURCE)
        return

    all_rows = []

    for category, label in [
        ("real", 0),
        ("fake", 1)
    ]:
        folder = SOURCE / category

        if not folder.is_dir():
            print("Missing category folder:", folder)
            return

        videos = sorted(
            path
            for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        )

        print()
        print("Category:", category)
        print("Videos found:", len(videos))

        for index, video_path in enumerate(
            videos, start=1
        ):
            extracted = extract_frames(
                video_path,
                category,
                label
            )

            all_rows.extend(extracted)

            print(
                f"[{index}/{len(videos)}]",
                video_path.name,
                "->",
                len(extracted),
                "frames"
            )

    if not all_rows:
        print("No frames were extracted.")
        return

    MANIFEST.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with MANIFEST.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset",
                "video_id",
                "source_video",
                "label",
                "category",
                "frame_index",
                "time_seconds",
                "image_path"
            ]
        )

        writer.writeheader()
        writer.writerows(all_rows)

    real_count = sum(
        row["label"] == 0 for row in all_rows
    )

    fake_count = sum(
        row["label"] == 1 for row in all_rows
    )

    print()
    print("=" * 50)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 50)
    print("Real frames:", real_count)
    print("Fake frames:", fake_count)
    print("Total frames:", len(all_rows))
    print("Manifest:", MANIFEST)


if __name__ == "__main__":
    main()
