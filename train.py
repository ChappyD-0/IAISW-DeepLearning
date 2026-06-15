#!/usr/bin/env python3
"""
Fruit Image Classification — CNN Training Script
Dataset  : Fruits-360 (100×100 branch)
Classes  : Apple, Banana, Mango, Orange, Strawberry  (5 of 260 available)
Framework: PyTorch  (TensorFlow does not yet support Python 3.14)

Why only 5 classes?
  Selecting 5 representative fruit categories reduces training time and
  makes the project suitable for an academic demonstration without needing
  a GPU cluster.  The model still learns a non-trivial multi-class problem
  that requires real visual discrimination.

Why multiple convolutional layers?
  Each Conv→ReLU→MaxPool block learns a different level of abstraction:
    • Block 1 (32 filters)  — low-level edges, colour gradients
    • Block 2 (64 filters)  — shapes, contours
    • Block 3 (128 filters) — high-level textures, fruit-specific patterns
  Without stacking multiple blocks the model cannot learn these hierarchical
  features and would perform poorly on the classification task.
"""

import os
import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")              # save plots without a display
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from model import FruitCNN

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT  = os.path.join(
    BASE_DIR,
    "Data", "archive", "fruits-360_100x100", "fruits-360"
)
IMG_SIZE   = (100, 100)
BATCH_SIZE = 32
EPOCHS     = 20
PATIENCE   = 5         # EarlyStopping: epochs without val_loss improvement
MODEL_PATH = os.path.join(BASE_DIR, "fruit_classifier.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Folders inside Training/ and Test/ that belong to each class.
# Several variety folders are merged under one label so the model learns
# to recognise each fruit regardless of its exact variety.
# "orange 4" (lower-case) is the real folder name in the dataset.
SELECTED_FOLDERS = {
    "Apple":      ["Apple Red 1", "Apple Golden 1", "Apple Granny Smith 1"],
    "Banana":     ["Banana 1", "Banana 3", "Banana 4"],
    "Mango":      ["Mango 1", "Mango Red 1"],
    "Orange":     ["Orange 1", "Orange 2", "Orange 3", "orange 4"],
    "Strawberry": ["Strawberry 1", "Strawberry 2", "Strawberry 3"],
}

# Alphabetical order — must match predict.py
CLASS_NAMES = sorted(SELECTED_FOLDERS.keys())
NUM_CLASSES = len(CLASS_NAMES)

print("=" * 60)
print(f"Device : {device}")
print("Class index mapping:")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {i}: {name}")
print("=" * 60)

# ── Data loading ──────────────────────────────────────────────────────────────
def load_split(split: str):
    """Return numpy arrays (images float32 [0,1], labels int) for one split."""
    split_dir = os.path.join(DATA_ROOT, split)
    images, labels = [], []

    for label_idx, class_name in enumerate(CLASS_NAMES):
        count = 0
        for folder in SELECTED_FOLDERS[class_name]:
            folder_path = os.path.join(split_dir, folder)
            if not os.path.isdir(folder_path):
                print(f"  [warn] not found: {folder_path}")
                continue
            for fname in sorted(os.listdir(folder_path)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                try:
                    img = Image.open(os.path.join(folder_path, fname))
                    img = img.convert("RGB").resize(IMG_SIZE)
                    images.append(np.array(img, dtype=np.float32) / 255.0)
                    labels.append(label_idx)
                    count += 1
                except Exception as exc:
                    print(f"  [warn] skipping {fname}: {exc}")
        print(f"  {split}/{class_name}: {count} images")

    return (
        np.array(images, dtype=np.float32),
        np.array(labels, dtype=np.int64),
    )


print("\nLoading Training images …")
X_all, y_all = load_split("Training")
print(f"  → {len(X_all)} total")

print("\nLoading Test images …")
X_test, y_test = load_split("Test")
print(f"  → {len(X_test)} total")

# 80 / 20 train / validation split, stratified to keep class ratios equal
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all,
    test_size=0.20,
    stratify=y_all,
    random_state=42,
    shuffle=True,
)
print(f"\nSplit — train: {len(X_train)}  val: {len(X_val)}  test: {len(X_test)}")

# ── Dataset & DataLoader ──────────────────────────────────────────────────────
# Basic augmentation applied only at training time.
# RandomHorizontalFlip + RandomRotation + RandomAffine mimic the effects of
# recording fruits from various angles, improving generalisation.
train_transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15),
    T.RandomAffine(degrees=0, translate=(0.10, 0.10), scale=(0.90, 1.10)),
    T.ToTensor(),       # PIL uint8 [0,255] → tensor float32 [0,1], CHW
])

eval_transform = T.Compose([
    T.ToTensor(),
])


class FruitDataset(Dataset):
    def __init__(self, images_np, labels_np, transform=None):
        self.images    = images_np      # (N, H, W, C) float32 [0,1]
        self.labels    = labels_np      # (N,) int64
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Convert float [0,1] → uint8 PIL so torchvision transforms work
        img_pil = Image.fromarray(
            (self.images[idx] * 255).astype(np.uint8), mode="RGB"
        )
        img_tensor = self.transform(img_pil) if self.transform else T.ToTensor()(img_pil)
        return img_tensor, self.labels[idx]


train_loader = DataLoader(
    FruitDataset(X_train, y_train, train_transform),
    batch_size=BATCH_SIZE, shuffle=True,  num_workers=0,
)
val_loader = DataLoader(
    FruitDataset(X_val,   y_val,   eval_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
)
test_loader = DataLoader(
    FruitDataset(X_test,  y_test,  eval_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
)

# ── Class weights ─────────────────────────────────────────────────────────────
weights_arr   = compute_class_weight("balanced",
                                     classes=np.arange(NUM_CLASSES),
                                     y=y_train)
class_weights = torch.tensor(weights_arr, dtype=torch.float32).to(device)
print("\nClass weights (balanced):")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {name}: {weights_arr[i]:.3f}")

# ── Model, loss, optimizer ────────────────────────────────────────────────────
model     = FruitCNN(num_classes=NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters())

print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

# ── Training helpers ──────────────────────────────────────────────────────────
def run_epoch(loader, train: bool):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            logits = model(imgs)
            loss   = criterion(logits, lbls)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(lbls)
            correct    += (logits.argmax(1) == lbls).sum().item()
            total      += len(lbls)
    return total_loss / total, correct / total


# ── Training loop with EarlyStopping ─────────────────────────────────────────
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_loss  = float("inf")
best_weights   = None
patience_count = 0

print("\nStarting training …\n")
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_loader, train=True)
    vl_loss, vl_acc = run_epoch(val_loader,   train=False)

    history["train_loss"].append(tr_loss)
    history["train_acc"].append(tr_acc)
    history["val_loss"].append(vl_loss)
    history["val_acc"].append(vl_acc)

    print(f"Epoch {epoch:2d}/{EPOCHS}  "
          f"train_loss: {tr_loss:.4f}  train_acc: {tr_acc:.4f}  "
          f"val_loss: {vl_loss:.4f}  val_acc: {vl_acc:.4f}")

    # EarlyStopping
    if vl_loss < best_val_loss:
        best_val_loss = vl_loss
        best_weights  = copy.deepcopy(model.state_dict())
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"\nEarlyStopping: no improvement for {PATIENCE} epochs. "
                  f"Restoring best weights (val_loss={best_val_loss:.4f}).")
            break

# Restore the best weights found during training
model.load_state_dict(best_weights)

# ── Accuracy & loss plots ──────────────────────────────────────────────────────
epochs_ran = range(1, len(history["train_loss"]) + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(epochs_ran, history["train_acc"], label="Train", marker="o")
ax1.plot(epochs_ran, history["val_acc"],   label="Val",   marker="s")
ax1.set_title("Model Accuracy per Epoch")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
ax1.legend(); ax1.grid(True, alpha=0.4)

ax2.plot(epochs_ran, history["train_loss"], label="Train", marker="o")
ax2.plot(epochs_ran, history["val_loss"],   label="Val",   marker="s")
ax2.set_title("Model Loss per Epoch")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.legend(); ax2.grid(True, alpha=0.4)

plt.tight_layout()
plot_path = os.path.join(BASE_DIR, "training_curves.png")
plt.savefig(plot_path, dpi=150)
print(f"\nTraining curves saved → {plot_path}")

# ── Final evaluation on held-out test set ─────────────────────────────────────
test_loss, test_acc = run_epoch(test_loader, train=False)
print(f"\nTest accuracy : {test_acc * 100:.2f} %")
print(f"Test loss     : {test_loss:.4f}")

# ── Save model ────────────────────────────────────────────────────────────────
torch.save({"state_dict": model.state_dict(),
             "class_names": CLASS_NAMES,
             "num_classes": NUM_CLASSES}, MODEL_PATH)
print(f"\nModel saved → {MODEL_PATH}")
print("Training complete.")
