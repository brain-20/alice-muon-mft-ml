from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
except Exception:
    xgb = None

try:
    import lightgbm as lgb
except Exception:
    lgb = None

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


@dataclass
class MLPConfig:
    epochs_oof: int
    epochs_full: int
    batch_size: int
    lr: float
    hidden: int = 128
    depth: int = 3
    dropout: float = 0.10


class TinyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        layers = []
        d = input_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.backbone = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.backbone(x))


@torch.no_grad()
def infer_probs(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 131072) -> np.ndarray:
    model.eval()
    probs = np.empty(X.shape[0], dtype=np.float32)
    i = 0
    while i < X.shape[0]:
        j = min(i + batch_size, X.shape[0])
        xb = torch.from_numpy(X[i:j]).to(device, non_blocking=True)
        logits = model(xb).squeeze(1)
        probs[i:j] = torch.sigmoid(logits).detach().cpu().numpy()
        i = j
    return probs


def train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    cfg: MLPConfig,
    device: torch.device,
    epochs: int,
) -> Tuple[nn.Module, np.ndarray, np.ndarray]:
    model = TinyMLP(X_tr.shape[1], hidden=cfg.hidden, depth=cfg.depth, dropout=cfg.dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    p_tr = infer_probs(model, X_tr, device=device)
    p_ev = infer_probs(model, X_eval, device=device)
    return model, p_tr, p_ev


def fit_xgb(X_tr: np.ndarray, y_tr: np.ndarray, params: dict):
    if xgb is None:
        raise ImportError("xgboost is required. Install: pip install xgboost")
    m = xgb.XGBClassifier(**params)
    m.fit(X_tr, y_tr)
    return m


def fit_lgb(X_tr: np.ndarray, y_tr: np.ndarray, params: dict):
    if lgb is None:
        raise ImportError("lightgbm is required. Install: pip install lightgbm")
    m = lgb.LGBMClassifier(**params)
    m.fit(X_tr, y_tr)
    return m


def fit_scaler(X: np.ndarray) -> StandardScaler:
    sc = StandardScaler()
    sc.fit(X)
    return sc
