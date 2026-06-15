"""
FruitCNN architecture — shared between train.py and predict.py.

Architecture (PyTorch equivalent of the specified Keras design):
  ┌──────────────────────────────────────────────────────────┐
  │  Input  100×100×3                                        │
  │  Conv2d(3→32,  3×3, padding=1) + ReLU  → 100×100×32    │
  │  MaxPool2d(2)                            →  50× 50×32    │
  │  Conv2d(32→64, 3×3, padding=1) + ReLU  →  50× 50×64    │
  │  MaxPool2d(2)                            →  25× 25×64    │
  │  Conv2d(64→128,3×3, padding=1) + ReLU  →  25× 25×128   │
  │  MaxPool2d(2)                            →  12× 12×128   │
  │  Flatten                                 →  18 432        │
  │  Linear(18432→128) + ReLU               →    128          │
  │  Dropout(0.3)                                             │
  │  Linear(128→5)   ← raw logits (softmax at inference)    │
  └──────────────────────────────────────────────────────────┘

Note: TensorFlow does not support Python 3.14 yet, so PyTorch is used
instead.  The layer types, filter counts, strides, and dropout rate are
identical to the Keras specification.
"""

import torch.nn as nn


class FruitCNN(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()

        # Three convolutional blocks — each learns increasingly abstract
        # visual features: edges/colour → shapes → high-level textures.
        self.features = nn.Sequential(
            # Block 1 – 32 filters
            nn.Conv2d(3,  32,  kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),                # 100×100 → 50×50

            # Block 2 – 64 filters
            nn.Conv2d(32, 64,  kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),                # 50×50  → 25×25

            # Block 3 – 128 filters
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),                # 25×25  → 12×12
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),                                # 128×12×12 = 18 432
            nn.Linear(128 * 12 * 12, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),                # raw logits
        )

    def forward(self, x):
        return self.classifier(self.features(x))
