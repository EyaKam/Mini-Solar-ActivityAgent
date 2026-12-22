"""Recompute the numbers behind the error-analysis report from the saved predictions (no training, no test set).

    python src/check_report.py
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_v2 import load, score  # noqa: E402
from eval import best_threshold  # noqa: E402

# median positive flux per fold (splits.csv) and mean TSS per fold over the five models of the report
FOLD_TSS = [0.574, 0.652, 0.606, 0.628, 0.485]


def exact_spearman(x: list, y: list) -> tuple:
    """rho and the two-sided p from all orderings (valid with ties and very few points)."""
    rx, ry = rankdata(x), rankdata(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    everything = [np.corrcoef(rx, np.array(p))[0, 1] for p in itertools.permutations(ry)]
    return rho, np.mean(np.abs(everything) >= abs(rho) - 1e-12)


def main() -> None:
    splits = pd.read_csv("results/splits.csv", dtype={"id": str, "ar": str}).set_index("id")

    by_fold = {}
    for f in range(5):
        t = pd.concat([load("results/preds", m, f) for m in ("aia_cnn", "hmi_cnn_resnet18")], axis=1, join="inner")
        by_fold[f] = pd.DataFrame({"prob": t.mean(axis=1)}).join(splits[["y", "cls", "peak_flux", "ar", "fold"]])

    s = score(by_fold)
    print("late fusion (mean of AIA CNN and HMI ResNet probabilities)")
    print(f"  TSS {s.TSS.mean():.3f} with the threshold of the scored fold, {s['TSS blind'].mean():.3f} "
          f"with the threshold of the other folds\n")

    positives = splits[(splits.split == "train") & (splits.y == 1)]
    medians = positives.groupby("fold").peak_flux.median().tolist()
    rho, p = exact_spearman(medians, FOLD_TSS)
    print("flare strength against TSS, 5 folds")
    print(f"  Spearman rho {rho:.3f}, exact two-sided p {p:.3f}\n")

    everything = []
    for t in by_fold.values():
        everything.append(t.assign(flagged=t.prob >= best_threshold(t.y.to_numpy(), t.prob.to_numpy())))
    hits = pd.concat(everything).query("y == 1")
    print(f"same question per sample ({len(hits)} positives, {hits.ar.nunique()} regions)")
    groups = {"M1 to M2": (1e-5, 2e-5), "M2 to M5": (2e-5, 5e-5), "M5 and above": (5e-5, 1.0)}
    for label, (low, high) in groups.items():
        g = hits[(hits.peak_flux >= low) & (hits.peak_flux < high)]
        print(f"  {label:13s} caught {g.flagged.mean():.3f}  ({len(g)} samples, {g.ar.nunique()} regions)")

    # weak (below M2) against stronger, redrawing whole regions because their samples are near-copies
    rng = np.random.default_rng(0)
    regions = [g for _, g in hits.groupby("ar")]
    gaps = []
    for _ in range(2000):
        d = pd.concat([regions[i] for i in rng.integers(len(regions), size=len(regions))])
        weak = d.peak_flux < 2e-5
        if 0 < weak.sum() < len(d):
            gaps.append(d[~weak].flagged.mean() - d[weak].flagged.mean())
    low, high = np.percentile(gaps, [2.5, 97.5])
    weak = hits.peak_flux < 2e-5
    print(f"  stronger minus weak: {hits[~weak].flagged.mean() - hits[weak].flagged.mean():+.3f}, "
          f"95% interval [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
