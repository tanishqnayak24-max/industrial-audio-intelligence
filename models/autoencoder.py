"""MLP Autoencoder anomaly detector on numerical features.

Trained ONLY on healthy (normal) segments. Anomaly score = reconstruction MSE.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

import config
from utils.logging_setup import get_logger

log = get_logger("autoencoder")


def _torch():
    import torch
    return torch


def _build_ae(in_dim: int, hidden: list[int]):
    import torch.nn as nn

    enc_layers, prev = [], in_dim
    for h in hidden:
        enc_layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    dec_layers, prev = [], hidden[-1]
    for h in reversed(hidden[:-1]):
        dec_layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    dec_layers += [nn.Linear(prev, in_dim)]

    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(*enc_layers)
            self.decoder = nn.Sequential(*dec_layers)

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return AE()


class AutoencoderModel:
    name = "Autoencoder"
    kind = "anomaly"
    feature = "numerical"

    def __init__(self):
        self.scaler = StandardScaler()
        self.net = None

    def fit(self, X_normal: np.ndarray, X_val_normal: np.ndarray | None = None):
        torch = _torch()
        import torch.nn as nn

        Xs = self.scaler.fit_transform(X_normal).astype(np.float32)
        x = torch.tensor(Xs)
        self.net = _build_ae(Xs.shape[1], config.AE_HIDDEN).to(config.TORCH_DEVICE)
        opt = torch.optim.Adam(self.net.parameters(), lr=config.AE_LR)
        loss_fn = nn.MSELoss()
        ds = torch.utils.data.TensorDataset(x, x)
        dl = torch.utils.data.DataLoader(ds, batch_size=config.AE_BATCH_SIZE,
                                         shuffle=True)

        best, patience = np.inf, 0
        for epoch in range(config.AE_EPOCHS):
            self.net.train()
            total = 0.0
            for xb, _ in dl:
                opt.zero_grad()
                loss = loss_fn(self.net(xb), xb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            tl = total / len(ds)
            if tl < best - 1e-5:
                best, patience = tl, 0
            else:
                patience += 1
                if patience >= config.AE_EARLY_STOP_PATIENCE:
                    log.info("AE early stop at epoch %d", epoch + 1)
                    break
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Reconstruction MSE per sample (higher = more anomalous)."""
        torch = _torch()
        self.net.eval()
        Xs = self.scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            x = torch.tensor(Xs)
            recon = self.net(x).cpu().numpy()
        return ((Xs - recon) ** 2).mean(axis=1)

    def save(self, path: str | Path):
        torch = _torch()
        import joblib
        torch.save(self.net.state_dict(), str(path) + ".pt")
        joblib.dump({"scaler": self.scaler, "in_dim": self.scaler.mean_.shape[0]},
                    str(path) + ".pkl")

    @classmethod
    def load(cls, path: str | Path) -> "AutoencoderModel":
        torch = _torch()
        import joblib
        obj = cls()
        d = joblib.load(str(path) + ".pkl")
        obj.scaler = d["scaler"]
        obj.net = _build_ae(d["in_dim"], config.AE_HIDDEN).to(config.TORCH_DEVICE)
        obj.net.load_state_dict(torch.load(str(path) + ".pt",
                                           map_location=config.TORCH_DEVICE))
        obj.net.eval()
        return obj
