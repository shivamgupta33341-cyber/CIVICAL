
from pathlib import Path
import importlib.util
import sys

import cv2
import numpy as np
import torch

# -------------------------------
# Project paths
# -------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAINING = ROOT / "DeepfakeBench" / "training"

MODEL_SOURCE = (
    TRAINING / "networks" / "efficientnetb4.py"
)

CHECKPOINT = (
    ROOT / "backend" / "checkpoints" / "effnb4_best.pth"
)

IMAGE_PATH = (
    ROOT / "backend" / "test_images"
    / "mtcnn_aligned_1.png"
)

sys.path.insert(0, str(TRAINING))

# -------------------------------
# Load original DeepfakeBench class
# -------------------------------

spec = importlib.util.spec_from_file_location(
    "civical_efficientnetb4",
    MODEL_SOURCE
)

if spec is None or spec.loader is None:
    raise RuntimeError("Cannot locate EfficientNet-B4 source")

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

config = {
    "num_classes": 2,
    "inc": 3,
    "dropout": False,
    "mode": "Original",
    "pretrained": False
}

model = module.EfficientNetB4(config)

print("EfficientNet-B4 architecture created")

# -------------------------------
# Load trained deepfake weights
# -------------------------------

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

weights = {
    key.removeprefix("backbone."): value
    for key, value in checkpoint.items()
    if key.startswith("backbone.")
}

print("Checkpoint weights:", len(weights))

if not weights:
    raise RuntimeError("No backbone weights found")

try:
    model.load_state_dict(
        weights,
        strict=True
    )
except RuntimeError as error:
    print("Checkpoint architecture mismatch:")
    print(error)
    raise SystemExit(1)

print("Checkpoint loaded successfully!")

# -------------------------------
# Select GPU
# -------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)
model.eval()

print("Device:", device)

# -------------------------------
# Read and preprocess face
# -------------------------------

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Aligned test image not found")

image = cv2.resize(image, (256, 256))
image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

image = image.astype(np.float32) / 255.0
image = (image - 0.5) / 0.5

tensor = torch.from_numpy(
    image.transpose(2, 0, 1).copy()
).unsqueeze(0).to(device)

# -------------------------------
# Real AI inference
# -------------------------------

with torch.inference_mode():

    logits = model(tensor)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    fake_score = probabilities[0, 1].item()

print("Output shape:", tuple(logits.shape))
print("Fake-class score:", round(fake_score, 4))
print(
    "Fake-class percentage:",
    round(fake_score * 100, 2),
    "%"
)

print("EfficientNet-B4 inference completed!")
print("Note: Preliminary, uncalibrated prediction.")
