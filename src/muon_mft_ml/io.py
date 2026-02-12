from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def resolve_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.exists():
        return p
    c = Path.cwd() / p.name
    if c.exists():
        return c
    raise FileNotFoundError(f"Could not find dataset: {path_like}")


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    if "tgl_MCH" in df.columns and "tanL_MCH" not in df.columns:
        ren["tgl_MCH"] = "tanL_MCH"
    if "tgl_MFT" in df.columns and "tanL_MFT" not in df.columns:
        ren["tgl_MFT"] = "tanL_MFT"
    return df.rename(columns=ren)


def add_group_id_from_muon_anchor(df: pd.DataFrame) -> pd.DataFrame:
    req = ["X_MCH", "Y_MCH", "phi_MCH", "tanL_MCH", "invqpt_MCH"]
    for c in req:
        if c not in df.columns:
            raise KeyError(f"Missing required Muon anchor column: {c}")
    key = np.stack(
        [
            pd.to_numeric(df["X_MCH"], errors="coerce").fillna(0.0).round(6),
            pd.to_numeric(df["Y_MCH"], errors="coerce").fillna(0.0).round(6),
            pd.to_numeric(df["phi_MCH"], errors="coerce").fillna(0.0).round(6),
            pd.to_numeric(df["tanL_MCH"], errors="coerce").fillna(0.0).round(6),
            pd.to_numeric(df["invqpt_MCH"], errors="coerce").fillna(0.0).round(6),
        ],
        axis=1,
    )
    df = df.copy()
    df["MCH_id"] = pd.Series(list(map(tuple, key))).astype("category").cat.codes
    return df


def apply_mft_eta_window(df: pd.DataFrame, eta_min: float, eta_max: float) -> pd.DataFrame:
    if "tanL_MFT" not in df.columns:
        raise KeyError("Need tanL_MFT to compute eta window.")
    tanL = pd.to_numeric(df["tanL_MFT"], errors="coerce").fillna(0.0).values
    eta = np.arcsinh(tanL)
    mask = (eta > eta_min) & (eta < eta_max)
    return df.loc[mask].reset_index(drop=True)


def add_total_momentum(df: pd.DataFrame) -> pd.DataFrame:
    if "pT" not in df.columns or "tanL_MCH" not in df.columns:
        raise KeyError("Need pT and tanL_MCH to compute p.")
    df = df.copy()
    tgl = pd.to_numeric(df["tanL_MCH"], errors="coerce").fillna(0.0).values
    pt = pd.to_numeric(df["pT"], errors="coerce").fillna(0.0).values
    df["p"] = pt * np.sqrt(1.0 + tgl * tgl)
    return df


def group_split(df: pd.DataFrame, group_col: str, test_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.RandomState(seed)
    groups = df[group_col].unique()
    rng.shuffle(groups)
    n_test = int(np.ceil(test_size * len(groups)))
    g_te = set(groups[:n_test])
    m = df[group_col].isin(g_te)
    return df.loc[~m].reset_index(drop=True), df.loc[m].reset_index(drop=True)


def load_dataset(path: str | Path, sep: str = r"\s+") -> pd.DataFrame:
    df = pd.read_csv(resolve_path(path), sep=sep, engine="python", header=0)
    return standardize_column_names(df)


def prepare_splits(
    path: str | Path,
    sep: str,
    eta_min: float,
    eta_max: float,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = load_dataset(path, sep=sep)
    df = apply_mft_eta_window(df, eta_min=eta_min, eta_max=eta_max)
    df = add_group_id_from_muon_anchor(df)
    df = add_total_momentum(df)
    tr, te = group_split(df, group_col="MCH_id", test_size=test_size, seed=seed)
    return df, tr, te
