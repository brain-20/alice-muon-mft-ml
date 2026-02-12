from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

try:
    from torch_geometric.data import Data as GeomData
    from torch_geometric.loader import DataLoader as GeomLoader
    from torch_geometric.nn import SAGEConv
    HAS_PYG = True
except Exception:
    HAS_PYG = False


def star_edge_index(n_candidates: int) -> torch.Tensor:
    n_nodes = n_candidates + 1
    src, dst = [], []
    for i in range(n_nodes):
        src.append(i); dst.append(i)
    for c in range(1, n_nodes):
        src.append(0); dst.append(c)
        src.append(c); dst.append(0)
    return torch.tensor([src, dst], dtype=torch.long)


def pad_to_dim(X: np.ndarray, target_dim: int) -> np.ndarray:
    if X.shape[1] == target_dim:
        return X
    if X.shape[1] > target_dim:
        return X[:, :target_dim]
    pad = np.zeros((X.shape[0], target_dim - X.shape[1]), dtype=X.dtype)
    return np.hstack([X, pad])


def get_star_feature_cols(df: pd.DataFrame, covariance_cols: list[str]) -> tuple[list[str], list[str]]:
    mch_cols = ["X_MCH", "Y_MCH", "phi_MCH", "tanL_MCH", "invqpt_MCH"] + [c for c in covariance_cols if c.startswith("MCH_")]
    for c in mch_cols:
        if c not in df.columns:
            raise KeyError(f"Missing {c} needed for STAR-GNN anchor features.")

    drops = {"Match", "IsMatchable", "pT", "p", "MCH_id"}
    all_cols = [c for c in df.columns if c not in drops]
    cand_cols = [c for c in all_cols if c not in mch_cols]
    return mch_cols, cand_cols


class StarGraphDataset(torch.utils.data.Dataset):
    def __init__(self, df_sub: pd.DataFrame, Xa: np.ndarray, Xc: np.ndarray, row_ids: np.ndarray,
                 max_groups: Optional[int] = None, seed: int = 1337):
        if not HAS_PYG:
            raise ImportError("torch_geometric is required for STAR-GNN. Install torch-geometric for your torch build.")
        self.df = df_sub
        self.Xa = Xa
        self.Xc = Xc
        self.row_ids = row_ids.astype(np.int64)

        grp = df_sub.groupby("MCH_id", sort=False).indices
        groups = list(grp.keys())
        if max_groups is not None and len(groups) > int(max_groups):
            rng = np.random.RandomState(seed)
            groups = rng.choice(groups, size=int(max_groups), replace=False).tolist()
        self.group_positions = [np.array(grp[g], dtype=np.int64) for g in groups]
        self._edge_cache = {}

    def __len__(self):
        return len(self.group_positions)

    def __getitem__(self, idx: int):
        pos = self.group_positions[idx]
        anchor_pos = pos[0]

        xa = self.Xa[anchor_pos:anchor_pos + 1]
        xc = self.Xc[pos]
        x = torch.from_numpy(np.vstack([xa, xc]).astype(np.float32))

        n_candidates = xc.shape[0]
        y_cand = pd.to_numeric(self.df.iloc[pos]["Match"], errors="coerce").fillna(0).astype(np.float32).values
        y = torch.from_numpy(np.concatenate([[0.0], y_cand]).astype(np.float32))

        rid = torch.from_numpy(np.concatenate([[-1], self.row_ids[pos]]).astype(np.int64))

        if n_candidates not in self._edge_cache:
            self._edge_cache[n_candidates] = star_edge_index(n_candidates)
        edge_index = self._edge_cache[n_candidates]

        data = GeomData(x=x, edge_index=edge_index, y=y)
        data.row_id = rid
        data.cand_mask = torch.tensor([False] + [True] * n_candidates, dtype=torch.bool)
        return data


class StarCandidateGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.lin = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x).view(-1)


@dataclass
class StarGNNConfig:
    enabled: bool
    epochs_oof: int
    epochs_full: int
    lr: float
    hidden: int
    dropout: float
    batch_graphs: int
    max_train_groups_oof: Optional[int] = None
    max_train_groups_full: Optional[int] = None
    max_test_groups: Optional[int] = None


def train_star_gnn_and_predict(train_ds: StarGraphDataset, eval_ds: StarGraphDataset, *,
                              in_dim: int, epochs: int, cfg: StarGNNConfig, device: torch.device):
    model = StarCandidateGNN(in_dim=in_dim, hidden=cfg.hidden, dropout=cfg.dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    dl_tr = GeomLoader(train_ds, batch_size=cfg.batch_graphs, shuffle=True, num_workers=0)
    dl_ev = GeomLoader(eval_ds, batch_size=cfg.batch_graphs, shuffle=False, num_workers=0)

    model.train()
    for _ in range(epochs):
        for batch in dl_tr:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(batch)
            mask = batch.cand_mask
            loss = loss_fn(logits[mask], batch.y[mask])
            loss.backward()
            opt.step()

    model.eval()
    out_row_ids, out_probs = [], []
    with torch.no_grad():
        for batch in dl_ev:
            batch = batch.to(device)
            logits = model(batch)
            mask = batch.cand_mask
            probs = torch.sigmoid(logits[mask]).detach().cpu().numpy()
            row_id = batch.row_id[mask].detach().cpu().numpy()
            out_row_ids.append(row_id)
            out_probs.append(probs)

    return model, np.concatenate(out_row_ids, axis=0), np.concatenate(out_probs, axis=0).astype(np.float32)


def predict_star_gnn(model: StarCandidateGNN, ds: StarGraphDataset, cfg: StarGNNConfig, device: torch.device):
    dl = GeomLoader(ds, batch_size=cfg.batch_graphs, shuffle=False, num_workers=0)
    model.eval()
    out_row_ids, out_probs = [], []
    with torch.no_grad():
        for batch in dl:
            batch = batch.to(device)
            logits = model(batch)
            mask = batch.cand_mask
            probs = torch.sigmoid(logits[mask]).detach().cpu().numpy()
            row_id = batch.row_id[mask].detach().cpu().numpy()
            out_row_ids.append(row_id)
            out_probs.append(probs)
    return np.concatenate(out_row_ids, axis=0), np.concatenate(out_probs, axis=0).astype(np.float32)
