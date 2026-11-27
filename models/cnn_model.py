"""Small CPU-friendly CNN classifier on log-mel spectrograms."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from utils.logging_setup import get_logger

log = get_logger("cnn")


def _torch():
    import torch
    return torch


class _Net:
    pass


def _build_net(n_classes: int):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, n_cls: int):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Dropout(0.3),
                nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
                nn.Linear(64, n_cls),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    return Net(n_classes)


class CNNModel:
    name = "CNN"
    kind = "classifier"
    feature = "mel"

    def __init__(self):
        self.net = None
        self.classes_: list[str] = []

    def _prep(self, X_mel: np.ndarray):
        torch = _torch()
        # X_mel: (n, H, W) -> (n, 1, H, W)
        x = torch.tensor(np.asarray(X_mel, dtype=np.float32)).unsqueeze(1)
        return x

    def fit(self, X_mel: np.ndarray, y: list[str],
            X_val=None, y_val=None):
        torch = _torch()
        import torch.nn as nn

        self.classes_ = sorted(set(y))
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = torch.tensor([cls_to_idx[c] for c in y], dtype=torch.long)
        x = self._prep(X_mel)

        self.net = _build_net(len(self.classes_)).to(config.TORCH_DEVICE)
        opt = torch.optim.Adam(self.net.parameters(), lr=config.CNN_LR)
        loss_fn = nn.CrossEntropyLoss()
        ds = torch.utils.data.TensorDataset(x, y_idx)
        dl = torch.utils.data.DataLoader(ds, batch_size=config.CNN_BATCH_SIZE,
                                         shuffle=True)

        best_val, patience = np.inf, 0
        for epoch in range(config.CNN_EPOCHS):
            self.net.train()
            total = 0.0
            for xb, yb in dl:
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            train_loss = total / len(ds)

            # Early stopping on validation loss if provided.
            if X_val is not None and len(X_val):
                v = self._val_loss(X_val, y_val, cls_to_idx, loss_fn)
                if v < best_val - 1e-4:
                    best_val, patience = v, 0
                else:
                    patience += 1
                    if patience >= config.CNN_EARLY_STOP_PATIENCE:
                        log.info("CNN early stop at epoch %d", epoch + 1)
                        break
            log.info("CNN epoch %d/%d train_loss=%.4f",
                     epoch + 1, config.CNN_EPOCHS, train_loss)
        return self

    def _val_loss(self, X_val, y_val, cls_to_idx, loss_fn):
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            xv = self._prep(X_val)
            yv = torch.tensor([cls_to_idx.get(c, 0) for c in y_val], dtype=torch.long)
            return loss_fn(self.net(xv), yv).item()

    def predict_proba(self, X_mel: np.ndarray) -> np.ndarray:
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            logits = self.net(self._prep(X_mel))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X_mel: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X_mel)
        idx = proba.argmax(axis=1)
        return np.array([self.classes_[i] for i in idx])

    def save(self, path: str | Path):
        torch = _torch()
        torch.save({"state_dict": self.net.state_dict(),
                    "classes": self.classes_}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CNNModel":
        torch = _torch()
        obj = cls()
        d = torch.load(path, map_location=config.TORCH_DEVICE, weights_only=False)
        obj.classes_ = d["classes"]
        obj.net = _build_net(len(obj.classes_)).to(config.TORCH_DEVICE)
        obj.net.load_state_dict(d["state_dict"])
        obj.net.eval()
        return obj
