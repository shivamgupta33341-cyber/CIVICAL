import numpy as np
from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv
import json
import math

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
PREDICTIONS = RESULTS / "predictions.csv"

MODELS = {
    "XceptionNet": "xception_score",
    "EfficientNet-B4": "efficientnet_score",
}

THRESHOLD = 50.0


def load_predictions():
    if not PREDICTIONS.is_file():
        raise FileNotFoundError(PREDICTIONS)

    with PREDICTIONS.open(
        "r", encoding="utf-8", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    expected = {
        "video_id", "label", "status",
        "xception_score", "efficientnet_score",
    }

    if rows and not expected.issubset(rows[0]):
        raise ValueError("Predictions CSV columns mismatch")

    valid = []
    excluded = []

    for row in rows:
        if row["status"] != "ok":
            excluded.append(row)
            continue

        try:
            label = int(row["label"])
            scores = {
                key: float(row[column])
                for key, column in MODELS.items()
            }

            if label not in (0, 1):
                raise ValueError("Invalid label")

            if not all(
                math.isfinite(s) and 0 <= s <= 100
                for s in scores.values()
            ):
                raise ValueError("Invalid model score")

            valid.append({
                "video_id": row["video_id"],
                "label": label,
                **scores,
            })

        except (ValueError, TypeError):
            excluded.append(row)

    return rows, valid, excluded


def make_video_predictions(frames):
    grouped = defaultdict(list)

    for frame in frames:
        grouped[frame["video_id"]].append(frame)

    videos = []

    for video_id, group in sorted(grouped.items()):
        labels = {row["label"] for row in group}

        if len(labels) != 1:
            raise ValueError(
                f"Conflicting labels in video {video_id}"
            )

        videos.append({
            "video_id": video_id,
            "label": group[0]["label"],
            "frames_used": len(group),
            "XceptionNet": mean(
                row["XceptionNet"] for row in group
            ),
            "EfficientNet-B4": mean(
                row["EfficientNet-B4"] for row in group
            ),
        })

    return videos


def calculate(rows, model):
    y_true = [r["label"] for r in rows]
    y_scores = [r[model] / 100.0 for r in rows]

    if set(y_true) != {0, 1}:
        raise ValueError(
            "Both Real and Fake labels are required"
        )

    y_pred = [
        int(score > THRESHOLD / 100)
        for score in y_scores
    ]

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    return {
        "samples": len(rows),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, y_pred, zero_division=0
        )),
        "f1_score": float(f1_score(
            y_true, y_pred, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(
            y_true, y_scores
        )),
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix(data, model):
    # Convert Python list into NumPy array
    cm = np.asarray(
        data["confusion_matrix"],
        dtype=int
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Real", "Fake"],
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display.plot(
        ax=ax,
        values_format="d",
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{model} - Video-Level Confusion Matrix"
    )

    fig.tight_layout()

    filename = (
        f"cm_{model.lower().replace('-', '_')}.png"
    )

    fig.savefig(
        RESULTS / filename,
        dpi=160
    )

    plt.close(fig)

    print("Saved Confusion Matrix:", filename)



def save_roc_curve(videos):
    y_true = [v["label"] for v in videos]

    fig, ax = plt.subplots(figsize=(7, 5))

    for model in MODELS:
        scores = [v[model] / 100.0 for v in videos]
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)

        ax.plot(
            fpr, tpr,
            linewidth=2,
            label=f"{model} (AUC={auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "--", label="Random baseline")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("CIVICAL - Video-Level ROC Curves")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS / "roc_curve.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    all_rows, frames, excluded = load_predictions()

    if not frames:
        raise ValueError("No valid predictions found")

    videos = make_video_predictions(frames)

    print("=" * 55)
    print("CIVICAL - UADFV MODEL ACCURACY EVALUATION")
    print("=" * 55)
    print("Total prediction rows:", len(all_rows))
    print("Valid frames:", len(frames))
    print("Excluded frames:", len(excluded))
    print("Evaluated videos:", len(videos))
    print()

    summary = {}

    for level, samples in [
        ("frame", frames),
        ("video", videos),
    ]:
        summary[level] = {}

        print(f"--- {level.upper()} LEVEL ---")

        for model in MODELS:
            metrics = calculate(samples, model)
            summary[level][model] = metrics

            print(f"\n{model}")
            print(f"  Accuracy : {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall   : {metrics['recall']:.4f}")
            print(f"  F1-Score : {metrics['f1_score']:.4f}")
            print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
            print("  Confusion:", metrics["confusion_matrix"])

            if level == "video":
                save_confusion_matrix(metrics, model)

        print()

    with (RESULTS / "video_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video_id", "label", "frames_used",
                "XceptionNet", "EfficientNet-B4",
            ],
        )
        writer.writeheader()
        writer.writerows(videos)

    with (RESULTS / "metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump({
            "dataset": "UADFV",
            "threshold": THRESHOLD,
            "label_mapping": {
                "0": "Real",
                "1": "Fake",
            },
            "total_frames": len(all_rows),
            "valid_frames": len(frames),
            "excluded_frames": len(excluded),
            "evaluated_videos": len(videos),
            "metrics": summary,
        }, f, indent=2)

    save_roc_curve(videos)

    print("METRICS CALCULATION COMPLETE")
    print("Results saved to:", RESULTS)


if __name__ == "__main__":
    main()
