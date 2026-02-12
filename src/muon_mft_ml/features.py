from __future__ import annotations

import numpy as np
import pandas as pd

PAIRWISE_COLS = ["dX", "dY", "dR", "dPhi", "dTanL", "dInvqpt"]

def wrap_delta_phi(dphi: np.ndarray) -> np.ndarray:
    return (dphi + np.pi) % (2.0 * np.pi) - np.pi

def add_pairwise_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    need = [
        "X_MCH", "Y_MCH", "phi_MCH", "tanL_MCH", "invqpt_MCH",
        "X_MFT", "Y_MFT", "phi_MFT", "tanL_MFT", "invqpt_MFT",
    ]
    for c in need:
        if c not in out.columns:
            raise KeyError(f"Missing {c} required for pairwise Δ-features.")

    x_mch = pd.to_numeric(out["X_MCH"], errors="coerce").fillna(0.0).values
    y_mch = pd.to_numeric(out["Y_MCH"], errors="coerce").fillna(0.0).values
    p_mch = pd.to_numeric(out["phi_MCH"], errors="coerce").fillna(0.0).values
    t_mch = pd.to_numeric(out["tanL_MCH"], errors="coerce").fillna(0.0).values
    q_mch = pd.to_numeric(out["invqpt_MCH"], errors="coerce").fillna(0.0).values

    x_mft = pd.to_numeric(out["X_MFT"], errors="coerce").fillna(0.0).values
    y_mft = pd.to_numeric(out["Y_MFT"], errors="coerce").fillna(0.0).values
    p_mft = pd.to_numeric(out["phi_MFT"], errors="coerce").fillna(0.0).values
    t_mft = pd.to_numeric(out["tanL_MFT"], errors="coerce").fillna(0.0).values
    q_mft = pd.to_numeric(out["invqpt_MFT"], errors="coerce").fillna(0.0).values

    dX = x_mch - x_mft
    dY = y_mch - y_mft
    dR = np.sqrt(dX * dX + dY * dY)
    dPhi = wrap_delta_phi(p_mch - p_mft)
    dTanL = t_mch - t_mft
    dInvqpt = q_mch - q_mft

    out["dX"] = dX
    out["dY"] = dY
    out["dR"] = dR
    out["dPhi"] = dPhi
    out["dTanL"] = dTanL
    out["dInvqpt"] = dInvqpt
    return out

def get_feature_columns(
    df: pd.DataFrame,
    use_pairwise_delta: bool,
    use_covariances: bool,
    covariance_cols: list[str],
) -> list[str]:
    drops = {"Match", "IsMatchable", "pT", "p", "MCH_id"}
    cols = [c for c in df.columns if c not in drops]

    if not use_covariances:
        cols = [c for c in cols if c not in set(covariance_cols)]
    else:
        missing = [c for c in covariance_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Covariances enabled but missing columns: {missing}")

    if not use_pairwise_delta:
        cols = [c for c in cols if c not in set(PAIRWISE_COLS)]
    else:
        for c in PAIRWISE_COLS:
            if c not in df.columns:
                raise KeyError(f"Missing Δ-feature column {c}. Did you call add_pairwise_delta_features()?")

    return cols
