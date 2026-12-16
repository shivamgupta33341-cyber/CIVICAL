
from pathlib import Path
from collections import Counter
import argparse
import csv

import requests


# ==========================================
# CIVICAL - DUAL MODEL DATASET EVALUATION
# ==========================================

BASE = Path(__file__).resolve().parent
MANIFEST = BASE / "dataset" / "manifest.csv"
RESULTS = BASE / "results"

API_URL = "http://127.0.0.1:8001/api/compare/image"


def load_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST}"
        )

    with MANIFEST.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def select_test_rows(rows, full):
    if full:
        return rows

    # Small test: 2 real + 2 fake videos
    selected = set()

    for category in ("real", "fake"):
        video_ids = sorted({
            row["video_id"]
            for row in rows
            if row["category"] == category
        })

        selected.update(video_ids[:2])

    return [
        row for row in rows
        if row["video_id"] in selected
    ]


def predict_frame(row):
    image_path = BASE / row["image_path"]

    record = {
        "video_id": row["video_id"],
        "image_path": row["image_path"],
        "label": row["label"],
        "category": row["category"],
        "time_seconds": row["time_seconds"],
        "xception_score": "",
        "efficientnet_score": "",
        "status": "",
        "error": "",
    }

    if not image_path.is_file():
        record["status"] = "missing_file"
        record["error"] = "Image not found"
        return record

    try:
        with image_path.open("rb") as image_file:
            response = requests.post(
                API_URL,
                files={
                    "file": (
                        image_path.name,
                        image_file,
                        "image/jpeg"
                    )
                },
                timeout=(10, 180)
            )

        if response.status_code != 200:
            record["status"] = (
                f"http_{response.status_code}"
            )
            record["error"] = response.text[:250]
            return record

        data = response.json()
        faces = data.get("faces", [])

        if not faces:
            record["status"] = "no_face"
            return record

        # The API sorts eligible detected faces
        # by area. Use the first analyzed face.
        face = faces[0]

        xception = float(
            face["xception_fake_percentage"]
        )

        efficientnet = float(
            face["efficientnet_fake_percentage"]
        )

        if not (
            0 <= xception <= 100
            and 0 <= efficientnet <= 100
        ):
            raise ValueError("Model scores out of range")

        record["xception_score"] = xception
        record["efficientnet_score"] = efficientnet
        record["status"] = "ok"

    except Exception as error:
        record["status"] = "error"
        record["error"] = str(error)[:250]

    return record


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all 294 extracted frames"
    )

    args = parser.parse_args()

    rows = select_test_rows(
        load_manifest(),
        full=args.all
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        "predictions.csv"
        if args.all
        else "smoke_predictions.csv"
    )

    output_path = RESULTS / filename

    print("=" * 50)
    print("CIVICAL - MODEL EVALUATION")
    print("=" * 50)
    print("Mode:", "FULL" if args.all else "SMALL TEST")
    print("Images:", len(rows))
    print("API:", API_URL)
    print()

    fieldnames = [
        "video_id",
        "image_path",
        "label",
        "category",
        "time_seconds",
        "xception_score",
        "efficientnet_score",
        "status",
        "error",
    ]

    statuses = Counter()

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()

        for index, row in enumerate(rows, start=1):
            record = predict_frame(row)

            writer.writerow(record)
            file.flush()

            statuses[record["status"]] += 1

            print(
                f"[{index}/{len(rows)}]",
                row["category"],
                Path(row["image_path"]).name,
                "->",
                record["status"]
            )

            if record["status"] == "ok":
                print(
                    "    Xception:",
                    record["xception_score"],
                    "| EfficientNet:",
                    record["efficientnet_score"]
                )
            elif record["error"]:
                print("    Error:", record["error"][:120])

    print()
    print("=" * 50)
    print("EVALUATION INFERENCE COMPLETE")
    print("=" * 50)

    for status, count in sorted(statuses.items()):
        print(status, ":", count)

    print("Saved predictions:", output_path)
    print(
        "Note: Scores are uncalibrated.",
        "Formal metrics require class mapping",
        "and dataset-independence verification."
    )


if __name__ == "__main__":
    main()
