from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import torch

from muon_mft_ml.io import prepare_splits
from muon_mft_ml.features import add_pairwise_delta_features, get_feature_columns
from muon_mft_ml.models_tabular import MLPConfig
from muon_mft_ml.models_gnn import StarGNNConfig
from muon_mft_ml.stacking import build_oof_base_scores, fit_meta, fit_full_base_models_and_score_test
from muon_mft_ml.metrics import (
    tune_threshold_top1_per_group,
    predict_top1_threshold,
    predict_chi2_with_cut,
    compute_binned_metrics_groupwise,
    stat_sigmas,
)
from muon_mft_ml.plotting import make_edges, plot_metrics
from muon_mft_ml.artifacts import ensure_dir, save_parquet, save_npz, save_json
from muon_mft_ml.utils import TimerBook


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    run_name = cfg["run_name"]
    out_root = Path(cfg["output"]["root_dir"]) / run_name
    ensure_dir(out_root)

    timer = TimerBook()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with timer.timeit("load+split"):
        full_df, tr_df, te_df = prepare_splits(
            cfg["data"]["path"],
            sep=cfg["data"].get("sep", r"\\s+"),
            eta_min=cfg["data"]["eta_window"]["eta_min"],
            eta_max=cfg["data"]["eta_window"]["eta_max"],
            test_size=float(cfg["data"]["test_size"]),
            seed=int(cfg["data"]["seed"]),
        )

    save_parquet(full_df, out_root/"data/full.parquet")
    save_parquet(tr_df, out_root/"data/train.parquet")
    save_parquet(te_df, out_root/"data/test.parquet")

    pt_edges = make_edges(cfg["binning"]["pt_min"], cfg["binning"]["pt_max"], cfg["binning"]["pt_bin_width"])

    cov_cols = cfg["features"]["covariance_cols"]
    use_cov = bool(cfg["features"]["use_covariances"])
    chi2_cut = float(cfg["selection"]["chi2_cut"])
    grid_points = int(cfg["selection"]["threshold_grid_points"])

    oof_folds = int(cfg["models"]["oof_folds"])
    xgb_params = dict(cfg["models"]["xgb"])
    lgb_params = dict(cfg["models"]["lgb"])
    mlp_cfg = MLPConfig(**cfg["models"]["mlp"])
    gnn_cfg = StarGNNConfig(**cfg["models"]["star_gnn"])

    results_summary = {}

    for use_delta in cfg["features"]["use_pairwise_delta"]:
        tag = "plusDelta" if use_delta else "noDelta"
        print("\n" + "#"*90)
        print(f"RUN CONFIG: {tag}")
        print("#"*90)

        tr = add_pairwise_delta_features(tr_df) if use_delta else tr_df
        te = add_pairwise_delta_features(te_df) if use_delta else te_df

        feature_cols = get_feature_columns(tr, use_pairwise_delta=use_delta, use_covariances=use_cov, covariance_cols=cov_cols)

        with timer.timeit(f"oof_base_scores_{tag}"):
            oof_scores, y_tr = build_oof_base_scores(
                tr, feature_cols,
                oof_folds=oof_folds,
                xgb_params=xgb_params,
                lgb_params=lgb_params,
                mlp_cfg=mlp_cfg,
                gnn_cfg=gnn_cfg,
                covariance_cols=cov_cols,
                device=device,
            )
        save_npz(out_root/f"scores/oof_{tag}.npz", oof=oof_scores, y=y_tr)

        with timer.timeit(f"fit_meta_{tag}"):
            meta = fit_meta(oof_scores, y_tr)

        with timer.timeit(f"full_base_test_scores_{tag}"):
            base_test, y_te = fit_full_base_models_and_score_test(
                tr, te, feature_cols,
                xgb_params=xgb_params,
                lgb_params=lgb_params,
                mlp_cfg=mlp_cfg,
                gnn_cfg=gnn_cfg,
                covariance_cols=cov_cols,
                device=device,
            )
        p_meta = meta.predict_proba(base_test)[:, 1].astype(np.float32)
        save_npz(out_root/f"scores/test_{tag}.npz", base=base_test, p_meta=p_meta, y=y_te)

        # threshold tuning on TRAIN (OOF predictions) with group-wise top1
        with timer.timeit(f"threshold_tune_{tag}"):
            p_meta_oof = meta.predict_proba(oof_scores)[:, 1].astype(np.float32)
            thr = tune_threshold_top1_per_group(tr, p_meta_oof, grid_points=grid_points)
        print(f"Tuned threshold (group-wise top1, F1 on OOF): t = {thr:.3f}")
        results_summary[tag] = {"threshold": float(thr)}

        # predictions on TEST
        y_pred_ml = predict_top1_threshold(te, p_meta, thr)
        y_pred_chi2 = predict_chi2_with_cut(te, chi2_cut)

        # compute binned metrics
        m_ml, c_ml = compute_binned_metrics_groupwise(te, y_pred_ml, pt_edges, x_col="pT")
        s_ml = stat_sigmas(m_ml, c_ml)

        m_c2, c_c2 = compute_binned_metrics_groupwise(te, y_pred_chi2, pt_edges, x_col="pT")
        s_c2 = stat_sigmas(m_c2, c_c2)

        # save numerical results
        save_json(out_root/f"metrics/{tag}_ml.json", {"edges": pt_edges.tolist(), "metrics": {k: v.tolist() for k, v in m_ml.items()}, "sigmas": {k: v.tolist() for k, v in s_ml.items()}, "counts": {k: v.tolist() for k, v in c_ml.items()}})
        save_json(out_root/f"metrics/{tag}_chi2.json", {"edges": pt_edges.tolist(), "metrics": {k: v.tolist() for k, v in m_c2.items()}, "sigmas": {k: v.tolist() for k, v in s_c2.items()}, "counts": {k: v.tolist() for k, v in c_c2.items()}})

        # plots
        if cfg["output"].get("save_plots", True):
            fmt = cfg["output"].get("plot_format", "png")
            plot_dir = out_root/"plots"/tag
            ensure_dir(plot_dir)

            for metric_key, pretty in [("purity", "Pairing purity"), ("peff", "Pairing efficiency"), ("teff", "True efficiency"), ("feff", "Fake efficiency")]:
                series = {
                    f"Stacked ML ({tag})": {"y": m_ml[metric_key], "sig": s_ml[metric_key], "marker": "o", "color": "tab:blue"},
                    f"$\\chi^2 \\leq {chi2_cut:g}$": {"y": m_c2[metric_key], "sig": s_c2[metric_key], "marker": "s", "color": "tab:orange"},
                }
                plot_metrics(
                    pt_edges,
                    series,
                    xlabel=r"$p_T$ (GeV/$c$)",
                    ylabel=pretty,
                    outpath=plot_dir/f"{metric_key}.{fmt}",
                )

    save_json(out_root/"run_summary.json", results_summary)
    print(timer.summary())
    print(f"Done. Outputs in: {out_root.resolve()}")


if __name__ == "__main__":
    main()
