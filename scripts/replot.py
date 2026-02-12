from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from muon_mft_ml.artifacts import load_json, ensure_dir
from muon_mft_ml.plotting import plot_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=str, help="outputs/<run_name>")
    ap.add_argument("--format", default="png")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = run_dir/"plots_replot"
    ensure_dir(out_dir)

    for tag in ["noDelta", "plusDelta"]:
        for kind in ["ml", "chi2"]:
            p = run_dir/"metrics"/f"{tag}_{kind}.json"
            if not p.exists():
                continue

        # load both
        ml = load_json(run_dir/"metrics"/f"{tag}_ml.json")
        c2 = load_json(run_dir/"metrics"/f"{tag}_chi2.json")
        edges = np.array(ml["edges"], dtype=float)

        for metric_key, pretty in [("purity", "Pairing purity"), ("peff", "Pairing efficiency"), ("teff", "True efficiency"), ("feff", "Fake efficiency")]:
            series = {
                f"Stacked ML ({tag})": {"y": np.array(ml["metrics"][metric_key], dtype=float), "sig": np.array(ml["sigmas"][metric_key], dtype=float), "marker": "o", "color": "tab:blue"},
                "$\\chi^2$ baseline": {"y": np.array(c2["metrics"][metric_key], dtype=float), "sig": np.array(c2["sigmas"][metric_key], dtype=float), "marker": "s", "color": "tab:orange"},
            }
            plot_metrics(edges, series, xlabel=r"$p_T$ (GeV/$c$)", ylabel=pretty, outpath=out_dir/f"{tag}_{metric_key}.{args.format}")

    print(f"Replotted to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
