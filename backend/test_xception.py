
import argparse
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "DeepfakeBench" / "training"
CHECKPOINT = ROOT / "backend/checkpoints/xception_best.pth"

sys.path.insert(0, str(TRAINING))

# Load official DeepfakeBench Xception
source = TRAINING / "networks/xception.py"
spec = importlib.util.spec_from_file_location(
    "dfb_xception", source
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

config = {
    "mode": "original",
    "num_classes": 2,
    "inc": 3,
    "dropout": False,
}

model = module.Xception(config)

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

weights = {
    k.removeprefix("backbone."): v
    for k, v in checkpoint.items()
    if k.startswith("backbone.")
}

model.load_state_dict(weights, strict=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
model = model.to(device)
model.eval()

# Read image
parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
args = parser.parse_args()

image = cv2.imread(args.image)
if image is None:
    raise ValueError("Cannot read image. Check its path.")

# Basic face detection for initial testing
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

faces = cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(60, 60)
)

if len(faces) == 0:
    raise ValueError("No face detected. Try a clearer photo.")

# Select largest face for this initial test
x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

height, width = image.shape[:2]
side = int(max(w, h) * 1.5)
cx, cy = x + w // 2, y + h // 2

x1 = max(0, cx - side // 2)
y1 = max(0, cy - side // 2)
x2 = min(width, cx + side // 2)
y2 = min(height, cy + side // 2)

face = image[y1:y2, x1:x2]

# Convert BGR to RGB and resize
face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
face = cv2.resize(face, (256, 256))

# Normalize using DeepfakeBench Xception values
array = face.astype(np.float32) / 255.0
array = (array - 0.5) / 0.5

tensor = torch.from_numpy(
    array.transpose(2, 0, 1).copy()
).unsqueeze(0).to(device)

# Actual pretrained model inference
with torch.inference_mode():
    logits, _ = model(tensor)
    probability = torch.softmax(logits, dim=1)[0, 1].item()

print("Model: DeepfakeBench Xception")
print("Device:", device)
print("Faces detected:", len(faces))
print(f"Fake-class score: {probability:.4f}")
print(f"Fake-class percentage: {probability * 100:.2f}%")
print("Real image inference completed.")
print("Note: Preliminary test with approximate face crop.")
