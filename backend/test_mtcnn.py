
from pathlib import Path

import cv2
import numpy as np
from facenet_pytorch import MTCNN

# Existing CIVICAL test image
ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = ROOT / "backend" / "test_images" / "group.jpg"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Test image not found")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Use CPU initially to preserve RTX 3050 VRAM
detector = MTCNN(
    keep_all=True,
    min_face_size=40,
    device="cpu"
)

# Detect faces and 5 facial landmarks
boxes, scores, landmarks = detector.detect(
    rgb,
    landmarks=True
)

if boxes is None:
    print("No faces detected by MTCNN")
    raise SystemExit(0)

print("MTCNN faces detected:", len(boxes))

# Standard five-landmark reference positions
# Adapted for a 256x256 aligned face crop
reference = np.array([
    [30.2946, 51.6963],
    [65.5318, 51.5014],
    [48.0252, 71.7366],
    [33.5493, 92.3655],
    [62.7299, 92.2041]
], dtype=np.float32)

reference[:, 0] += 8
reference *= 256.0 / 112.0

# Extra margin around the aligned face
reference = (reference + 256 * 0.15) / 1.30


# Sort detected faces by bounding-box area
sorted_indices = sorted(
    range(len(boxes)),
    key=lambda i: (
        (boxes[i][2] - boxes[i][0])
        * (boxes[i][3] - boxes[i][1])
    ),
    reverse=True
)

# For this two-person test, keep only 2 largest faces
selected_indices = sorted_indices[:2]

print("Faces detected:", len(boxes))
print("Faces selected:", len(selected_indices))

for index, i in enumerate(selected_indices, start=1):
    box = boxes[i]
    score = scores[i]
    points = landmarks[i]

    # Keep your existing face-alignment code here

    source_points = np.asarray(
        points,
        dtype=np.float32
    )

    # Estimate similarity transform
    matrix, _ = cv2.estimateAffinePartial2D(
        source_points,
        reference,
        method=cv2.LMEDS
    )

    if matrix is None:
        print(f"Face {index}: alignment failed")
        continue

    aligned = cv2.warpAffine(
        image,
        matrix,
        (256, 256),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    output_path = (
        ROOT / "backend" / "test_images"
        / f"mtcnn_aligned_{index}.png"
    )

    cv2.imwrite(str(output_path), aligned)

    print(
        f"Face {index}: detection score "
        f"{float(score):.3f}"
    )

    print("Saved aligned crop:", output_path)

print("MTCNN alignment test completed")
