"""Compare the train_v2.py runs with their control, and with the current best (mean of AIA CNN and HMI ResNet).

    python src/compare_v2.py                      # every v2_ run found in results/preds
    python src/compare_v2.py --control <tag>      # another control

Two TSS values per model:
    TSS        threshold chosen on the scored fold (the project's convention, a bit optimistic)
    TSS blind  threshold chosen on the other folds, then applied to this one
A run is kept if its mean TSS beats the control by 0.03 over all 5 folds (rule of the README).
Runs are compared on the samples they share. Nothing is trained and the test set is not read.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval import best_threshold, metrics  # noqa: E402

BEST = ("aia_cnn", "hmi_cnn_resnet18")
MIN_GAIN = 0.03


def load(preds_dir: str, name: str, fold: int) -> pd.Series:
    return pd.read_csv(os.path.join(preds_dir, f"{name}_fold{fold}_validation.csv"), dtype={"id": str}).set_index("id")["prob"]


def score(by_fold: dict) -> pd.DataFrame:
    """by_fold: {fold: table with columns y and prob}."""
    rows = []
    for fold, t in by_fold.items():
        y, p = t.y.to_numpy(), t.prob.to_numpy()
        row = {"fold": fold, "TSS": metrics(y, p, best_threshold(y, p))["TSS"], "AUC": roc_auc_score(y, p)}
        others = [o for f, o in by_fold.items() if f != fold]
        if others:
            o = pd.concat(others)
            row["TSS blind"] = metrics(y, p, best_threshold(o.y.to_numpy(), o.prob.to_numpy()))["TSS"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the v2 runs.")
    parser.add_argument("--control", default="v2_both_t1_binary_94-131_s256")
    parser.add_argument("--preds-dir", default="results/preds")
    parser.add_argument("--splits", default="results/splits.csv")
    args = parser.parse_args()

    y = pd.read_csv(args.splits, dtype={"id": str}).set_index("id")["y"]
    found = {}
    for path in glob.glob(os.path.join(args.preds_dir, "v2_*_validation.csv")):
        m = re.match(r"(.+)_fold(\d+)_validation\.csv", os.path.basename(path))
        if m and not m.group(1).endswith("_limit"):
            found.setdefault(m.group(1), []).append(int(m.group(2)))
    if not found:
        sys.exit("no v2_ predictions yet: run src/train_v2.py first")

    control = found.get(args.control, [])
    if not control:
        print(f"control '{args.control}' not run yet: no verdict can be given\n")

    for name in sorted(found, key=lambda n: (n != args.control, n)):
        folds = sorted(found[name])
        alone = {f: pd.DataFrame({"prob": load(args.preds_dir, name, f)}).join(y) for f in folds}
        table = score(alone)
        print(f"=== {name}{'  (control)' if name == args.control else ''} | folds {folds}")
        print(table.round(3).to_string())
        print("mean  " + "  ".join(f"{k} {v:.3f}" for k, v in table.mean().items()))

        shared = sorted(set(folds) & set(control))
        if name != args.control and shared:
            pairs = {f: alone[f].join(load(args.preds_dir, args.control, f).rename("control"), how="inner") for f in shared}
            new = score({f: t[["prob", "y"]] for f, t in pairs.items()})
            old = score({f: t[["control", "y"]].rename(columns={"control": "prob"}) for f, t in pairs.items()})
            gain = new.TSS - old.TSS
            verdict = ("KEEP" if gain.mean() >= MIN_GAIN else "not kept") if len(shared) == 5 else "need all 5 folds"
            print(f"vs control: TSS {gain.mean():+.3f} (better on {int((gain > 0).sum())}/{len(shared)} folds) -> {verdict}")

        if all(os.path.exists(os.path.join(args.preds_dir, f"{m}_fold{f}_validation.csv")) for m in BEST for f in folds):
            old, new = {}, {}
            for f in folds:
                parts = [load(args.preds_dir, m, f) for m in BEST]
                t = pd.concat(parts + [alone[f].prob.rename("new")], axis=1, join="inner")
                t.columns = ["a", "h", "new"]
                t = t.join(y)
                old[f] = pd.DataFrame({"prob": (t.a + t.h) / 2, "y": t.y})
                new[f] = pd.DataFrame({"prob": (t.a + t.h + t.new) / 3, "y": t.y})
            print(f"current best {score(old).TSS.mean():.3f} -> with this model added to the average "
                  f"{score(new).TSS.mean():.3f}")
        print()


if __name__ == "__main__":
    main()
