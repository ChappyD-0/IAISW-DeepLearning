#!/usr/bin/env python3
"""
Fruit classifier — inference script.

Usage:
    python3 predict.py <path_to_image>

Loads the trained model saved by train.py and prints the predicted class
together with the probability for each of the 5 fruit categories.
"""

import sys
import os
import numpy as np
from PIL import Image

import torch
import torchvision.transforms as T

from model import FruitCNN

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "fruit_classifier.pth")
IMG_SIZE   = (100, 100)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Argument check ────────────────────────────────────────────────────────────
if len(sys.argv) != 2:
    print("Usage: python3 predict.py <path_to_image>")
    sys.exit(1)

img_path = sys.argv[1]
if not os.path.isfile(img_path):
    print(f"Error: file not found — {img_path}")
    sys.exit(1)

# ── Load model ────────────────────────────────────────────────────────────────
if not os.path.isfile(MODEL_PATH):
    print(f"Error: trained model not found at {MODEL_PATH}")
    print("Run train.py first to produce the model file.")
    sys.exit(1)

checkpoint   = torch.load(MODEL_PATH, map_location=device, weights_only=False)
class_names  = checkpoint["class_names"]
num_classes  = checkpoint["num_classes"]

model = FruitCNN(num_classes=num_classes).to(device)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# ── Preprocess image ──────────────────────────────────────────────────────────
transform = T.Compose([T.ToTensor()])   # PIL uint8 → float32 CHW [0,1]

img_pil    = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
img_tensor = transform(img_pil).unsqueeze(0).to(device)   # add batch dim

# ── Inference ─────────────────────────────────────────────────────────────────
with torch.no_grad():
    logits = model(img_tensor)
    probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

pred_idx = int(np.argmax(probs))

# ── Print results ─────────────────────────────────────────────────────────────
print(f"\nImage  : {img_path}")
print(f"Result : {class_names[pred_idx]}  ({probs[pred_idx] * 100:.1f}% confidence)\n")
print("All class probabilities:")
for i, (name, prob) in enumerate(zip(class_names, probs)):
    bar    = "█" * int(prob * 30)
    marker = "  <- predicted" if i == pred_idx else ""
    print(f"  {name:<12} {prob * 100:5.1f}%  {bar}{marker}")
