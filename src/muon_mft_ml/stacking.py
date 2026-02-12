from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from .models_tabular import fit_xgb, fit_lgb, train_mlp, MLPConfig
from .models_gnn import (
    HAS_PYG,
    get_star_feature_cols,
    pad_to_dim,
    StarGraphDataset,
    StarGNNConfig,
    train_star_gnn_and_predict,
    predict_star_gnn,
)


def build_oof_base_scores(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    oof_folds: int,
    xgb_params: dict,
    lgb_params: dict,
    mlp_cfg: MLPConfig,
    gnn_cfg: StarGNNConfig,
    covariance_cols: list[str],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    df = train_df.copy()
    df["_rowid"] = np.arange(len(df), dtype=np.int64)

    y_all = pd.to_numeric(df["Match"], errors="coerce").fillna(0).astype(np.int32).values
    groups = df["MCH_id"].values
    X_all = df[feature_cols].values.astype(np.float32)

    n = len(df)
    oof_xgb = np.zeros(n, dtype=np.float32)
    oof_lgb = np.zeros(n, dtype=np.float32)
    oof_mlp = np.zeros(n, dtype=np.float32)
    oof_gnn = np.zeros(n, dtype=np.float32)

    gkf = GroupKFold(n_splits=oof_folds)

    for fold, (idx_tr, idx_va) in enumerate(gkf.split(X_all, y_all, groups=groups), start=1):
        df_tr = df.iloc[idx_tr].reset_index(drop=True)
        df_va = df.iloc[idx_va].reset_index(drop=True)

        X_tr = df_tr[feature_cols].values.astype(np.float32)
        X_va = df_va[feature_cols].values.astype(np.float32)
        y_tr = pd.to_numeric(df_tr["Match"], errors="coerce").fillna(0).astype(np.int32).values
        y_va = pd.to_numeric(df_va["Match"], errors="coerce").fillna(0).astype(np.int32).values

        # XGB
        m_xgb = fit_xgb(X_tr, y_tr, xgb_params)
        p_xgb = m_xgb.predict_proba(X_va)[:, 1].astype(np.float32)

        # LGB
        m_lgb = fit_lgb(X_tr, y_tr, lgb_params)
        p_lgb = m_lgb.predict_proba(X_va)[:, 1].astype(np.float32)

        # MLP (scaled)
        sc = StandardScaler()
        X_tr_sc = sc.fit_transform(X_tr).astype(np.float32)
        X_va_sc = sc.transform(X_va).astype(np.float32)
        _, _, p_mlp = train_mlp(X_tr_sc, y_tr, X_va_sc, mlp_cfg, device=device, epochs=mlp_cfg.epochs_oof)

        # STAR-GNN (optional)
        if gnn_cfg.enabled:
            if not HAS_PYG:
                raise ImportError("torch_geometric is required for STAR-GNN (set enabled=false to disable).")

            mch_cols, cand_cols = get_star_feature_cols(df_tr, covariance_cols=covariance_cols)
            sc_a = StandardScaler()
            sc_c = StandardScaler()

            Xa_tr = sc_a.fit_transform(df_tr[mch_cols].values.astype(np.float32)).astype(np.float32)
            Xc_tr = sc_c.fit_transform(df_tr[cand_cols].values.astype(np.float32)).astype(np.float32)

            Xa_va = sc_a.transform(df_va[mch_cols].values.astype(np.float32)).astype(np.float32)
            Xc_va = sc_c.transform(df_va[cand_cols].values.astype(np.float32)).astype(np.float32)

            D = max(Xa_tr.shape[1], Xc_tr.shape[1])
            Xa_tr = pad_to_dim(Xa_tr, D); Xc_tr = pad_to_dim(Xc_tr, D)
            Xa_va = pad_to_dim(Xa_va, D); Xc_va = pad_to_dim(Xc_va, D)

            rowid_tr = df_tr["_rowid"].values
            rowid_va = df_va["_rowid"].values

            ds_tr = StarGraphDataset(df_tr, Xa_tr, Xc_tr, rowid_tr, max_groups=gnn_cfg.max_train_groups_oof)
            ds_va = StarGraphDataset(df_va, Xa_va, Xc_va, rowid_va, max_groups=None)

            _, rid_va, p_gnn = train_star_gnn_and_predict(
                ds_tr, ds_va, in_dim=D, epochs=gnn_cfg.epochs_oof, cfg=gnn_cfg, device=device
            )
            oof_gnn[rid_va] = p_gnn
            p_gnn_fold = oof_gnn[df_va["_rowid"].values]
        else:
            p_gnn_fold = np.zeros_like(y_va, dtype=np.float32)

        # write back
        oof_xgb[df_va["_rowid"].values] = p_xgb
        oof_lgb[df_va["_rowid"].values] = p_lgb
        oof_mlp[df_va["_rowid"].values] = p_mlp

        msg = (
            f"fold {fold}/{oof_folds}: "
            f"AUC(xgb)={roc_auc_score(y_va, p_xgb):.4f} "
            f"AUC(lgb)={roc_auc_score(y_va, p_lgb):.4f} "
            f"AUC(mlp)={roc_auc_score(y_va, p_mlp):.4f}"
        )
        if gnn_cfg.enabled:
            msg += f" AUC(gnn)={roc_auc_score(y_va, p_gnn_fold):.4f}"
        print(msg)

    oof = np.vstack([oof_xgb, oof_lgb, oof_mlp, oof_gnn]).T
    return oof, y_all.astype(np.int32)


def fit_meta(oof_scores: np.ndarray, y: np.ndarray) -> LogisticRegression:
    meta = LogisticRegression(max_iter=3000)
    meta.fit(oof_scores, y)
    return meta


def fit_full_base_models_and_score_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    xgb_params: dict,
    lgb_params: dict,
    mlp_cfg: MLPConfig,
    gnn_cfg: StarGNNConfig,
    covariance_cols: list[str],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    X_tr = train_df[feature_cols].values.astype(np.float32)
    X_te = test_df[feature_cols].values.astype(np.float32)
    y_tr = pd.to_numeric(train_df["Match"], errors="coerce").fillna(0).astype(np.int32).values
    y_te = pd.to_numeric(test_df["Match"], errors="coerce").fillna(0).astype(np.int32).values

    m_xgb = fit_xgb(X_tr, y_tr, xgb_params)
    p_xgb = m_xgb.predict_proba(X_te)[:, 1].astype(np.float32)

    m_lgb = fit_lgb(X_tr, y_tr, lgb_params)
    p_lgb = m_lgb.predict_proba(X_te)[:, 1].astype(np.float32)

    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr).astype(np.float32)
    X_te_sc = sc.transform(X_te).astype(np.float32)
    _, _, p_mlp = train_mlp(X_tr_sc, y_tr, X_te_sc, mlp_cfg, device=device, epochs=mlp_cfg.epochs_full)

    p_gnn = np.zeros(len(test_df), dtype=np.float32)
    if gnn_cfg.enabled:
        if not HAS_PYG:
            raise ImportError("torch_geometric is required for STAR-GNN (set enabled=false to disable).")

        tr2 = train_df.copy()
        te2 = test_df.copy()
        tr2["_rowid"] = np.arange(len(tr2), dtype=np.int64)
        te2["_rowid"] = np.arange(len(te2), dtype=np.int64)

        mch_cols, cand_cols = get_star_feature_cols(tr2, covariance_cols=covariance_cols)
        sc_a = StandardScaler()
        sc_c = StandardScaler()

        Xa_tr = sc_a.fit_transform(tr2[mch_cols].values.astype(np.float32)).astype(np.float32)
        Xc_tr = sc_c.fit_transform(tr2[cand_cols].values.astype(np.float32)).astype(np.float32)

        Xa_te = sc_a.transform(te2[mch_cols].values.astype(np.float32)).astype(np.float32)
        Xc_te = sc_c.transform(te2[cand_cols].values.astype(np.float32)).astype(np.float32)

        D = max(Xa_tr.shape[1], Xc_tr.shape[1])
        Xa_tr = pad_to_dim(Xa_tr, D); Xc_tr = pad_to_dim(Xc_tr, D)
        Xa_te = pad_to_dim(Xa_te, D); Xc_te = pad_to_dim(Xc_te, D)

        ds_tr = StarGraphDataset(tr2, Xa_tr, Xc_tr, tr2["_rowid"].values, max_groups=gnn_cfg.max_train_groups_full)
        ds_te = StarGraphDataset(te2, Xa_te, Xc_te, te2["_rowid"].values, max_groups=gnn_cfg.max_test_groups)

        gnn_model, _, _ = train_star_gnn_and_predict(ds_tr, ds_te, in_dim=D, epochs=gnn_cfg.epochs_full, cfg=gnn_cfg, device=device)
        rid_te, p_te = predict_star_gnn(gnn_model, ds_te, cfg=gnn_cfg, device=device)
        p_gnn[rid_te] = p_te

    base_test = np.vstack([p_xgb, p_lgb, p_mlp, p_gnn]).T
    return base_test, y_te
