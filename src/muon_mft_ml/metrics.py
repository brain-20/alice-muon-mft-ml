from __future__ import annotations

import numpy as np
import pandas as pd


def tune_threshold_top1_per_group(df: pd.DataFrame, probs: np.ndarray, grid_points: int = 201) -> float:
    thresholds = np.linspace(0.0, 1.0, grid_points)
    tmp = df.copy()
    tmp["__p"] = probs
    gb = tmp.groupby("MCH_id", sort=False)["__p"]
    idx_max = gb.idxmax()
    max_vals = gb.max()
    idx_max = idx_max.reindex(max_vals.index)

    chosen_idx = idx_max.values.astype(int)
    max_val = max_vals.values

    chosen_is_true = (
        pd.to_numeric(df.loc[chosen_idx, "Match"], errors="coerce")
        .fillna(0)
        .astype(int)
        .values
        == 1
    )
    has_true_any = (df.groupby("MCH_id")["Match"].max().values == 1)

    best_f1, best_t = -1.0, 0.5
    for t in thresholds:
        accept = (max_val >= t)
        TP = int(np.sum(accept & chosen_is_true))
        FP = int(np.sum(accept & (~chosen_is_true)))
        FN = int(np.sum((~accept) & has_true_any))
        denom = (2 * TP + FP + FN)
        f1 = (2 * TP / denom) if denom > 0 else 0.0
        if (f1 > best_f1) or (np.isclose(f1, best_f1) and t > best_t):
            best_f1, best_t = f1, t
    return float(best_t)


def predict_top1_threshold(df: pd.DataFrame, probs: np.ndarray, thr: float) -> np.ndarray:
    tmp = df.copy()
    tmp["__p"] = probs
    gb = tmp.groupby("MCH_id", sort=False)["__p"]
    idx_max = gb.idxmax()
    max_vals = gb.max()
    idx_max = idx_max.reindex(max_vals.index)

    chosen = idx_max.values.astype(int)
    accept = (max_vals.values >= thr)

    y_pred = np.zeros(len(df), dtype=int)
    y_pred[chosen[accept]] = 1
    return y_pred


def predict_chi2_with_cut(df: pd.DataFrame, cut: float) -> np.ndarray:
    gb = df.groupby("MCH_id")["chi2"]
    idx_min = gb.idxmin()
    min_vals = gb.min()
    idx_min = idx_min.reindex(min_vals.index)

    accept = (min_vals.values <= cut)
    chosen = idx_min.values.astype(int)

    y_pred = np.zeros(len(df), dtype=int)
    y_pred[chosen[accept]] = 1
    return y_pred


def compute_binned_metrics_groupwise(df: pd.DataFrame, y_pred_bin: np.ndarray, edges: np.ndarray, x_col: str = "pT"):
    tmp = df.copy()
    tmp["pred_bin"] = y_pred_bin.astype(int)
    gb = tmp.groupby("MCH_id", sort=False)

    x_g = gb[x_col].first().values
    match_any = (gb["Match"].max() == 1).values
    pairable = match_any

    pred_any = (gb["pred_bin"].max() == 1).values
    tmp["__tp_row"] = ((tmp["pred_bin"] == 1) & (tmp["Match"] == 1)).astype(int)
    pred_true = (gb["__tp_row"].max() == 1).values
    pred_fake_only = pred_any & (~pred_true)

    n_bins = len(edges) - 1
    purity = np.full(n_bins, np.nan)
    peff = np.full(n_bins, np.nan)
    teff = np.full(n_bins, np.nan)
    feff = np.full(n_bins, np.nan)

    den_purity = np.zeros(n_bins, dtype=int)
    den_eff = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        left, right = edges[i], edges[i + 1]
        in_bin = (x_g >= left) & (x_g < right) if i < n_bins - 1 else (x_g >= left) & (x_g <= right)

        N_pairable = int(np.sum(pairable & in_bin))
        N_rec_all = int(np.sum(pred_any & in_bin))
        N_true_all = int(np.sum(pred_true & in_bin))

        N_rec_pairable = int(np.sum(pairable & pred_any & in_bin))
        N_true_pairable = int(np.sum(pairable & pred_true & in_bin))
        N_fake_pairable = int(np.sum(pairable & pred_fake_only & in_bin))

        den_purity[i] = N_rec_all
        den_eff[i] = N_pairable

        purity[i] = (N_true_all / N_rec_all) if N_rec_all > 0 else np.nan
        if N_pairable > 0:
            peff[i] = N_rec_pairable / N_pairable
            teff[i] = N_true_pairable / N_pairable
            feff[i] = N_fake_pairable / N_pairable

    metrics = {"purity": purity, "peff": peff, "teff": teff, "feff": feff}
    counts = {"den_purity": den_purity, "den_eff": den_eff}
    return metrics, counts


def binomial_sigma(p: float, n: int) -> float:
    if n <= 0 or np.isnan(p):
        return float("nan")
    return float(np.sqrt(p * (1.0 - p) / n))


def stat_sigmas(metrics: dict, counts: dict) -> dict:
    n = len(metrics["purity"])
    s = {k: np.full(n, np.nan) for k in metrics.keys()}
    for i in range(n):
        s["purity"][i] = binomial_sigma(metrics["purity"][i], counts["den_purity"][i])
        s["peff"][i] = binomial_sigma(metrics["peff"][i], counts["den_eff"][i])
        s["teff"][i] = binomial_sigma(metrics["teff"][i], counts["den_eff"][i])
        s["feff"][i] = binomial_sigma(metrics["feff"][i], counts["den_eff"][i])
    return s
