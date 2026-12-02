"""Step 1: compare models on the same samples, fold by fold. Reads prediction files only, trains nothing.

For each fold, every model is scored on the ids they all share. The threshold is chosen on that fold's
validation predictions to maximise TSS (the agreed rule), and applied to every model in the same way.

Run from the repo root:
    python src/compare.py --models aia_cnn hmi_cnn_resnet18
    python src/compare.py --models aia_cnn hmi_cnn_resnet18 --avg     # adds the simple mean of the two
Output: printed table, and results/compare_step1.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from dataset import load_config  # noqa: E402
from eval import best_threshold, metrics  # noqa: E402


def load_probs(preds_dir: str, name: str, fold: int) -> pd.Series:
    path = os.path.join(preds_dir, f"{name}_fold{fold}_validation.csv")
    table = pd.read_csv(path, dtype={"id": str})
    return table.set_index("id")["prob"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models on shared samples, fold by fold.")
    parser.add_argument("--models", nargs="+", required=True, help="prediction names without _fold<k>")
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--avg", action="store_true", help="also score the simple mean of the models")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    preds_dir = config.get("preds_dir", "results/preds")
    folds = args.folds if args.folds is not None else list(range(int(config["n_folds"])))
    splits = pd.read_csv(config["splits_file"], dtype={"id": str}).set_index("id")

    rows = []
    for fold in folds:
        probs = {m: load_probs(preds_dir, m, fold) for m in args.models}
        common = sorted(set.intersection(*(set(s.index) for s in probs.values())))
        y = splits.loc[common, "y"].to_numpy(float)
        table = {m: probs[m].loc[common].to_numpy(float) for m in args.models}
        if args.avg:
            table["mean of models"] = np.mean([table[m] for m in args.models], axis=0)
        for name, prob in table.items():
            threshold = best_threshold(y, prob)
            m = metrics(y, prob, threshold)
            rows.append({"fold": fold, "model": name, "samples": len(common), "TSS": m["TSS"], "AUC": m["AUC"]})
        print(f"fold {fold}: {len(common)} shared samples, {int(y.sum())} flaring", flush=True)

    df = pd.DataFrame(rows)
    print("\nTSS by fold")
    print(df.pivot(index="model", columns="fold", values="TSS").round(3).to_string())
    summary = df.groupby("model")[["TSS", "AUC"]].agg(["mean", "std"]).round(3)
    print("\nmean and standard deviation over folds")
    print(summary.to_string())
    out = os.path.join("results", "compare_step1.csv")
    os.makedirs("results", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
