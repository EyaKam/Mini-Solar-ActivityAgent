"""Grad-CAM gallery of hits, false alarms AND misses for one trained model (plan step 3).

Needs the dataset and the model's weights, so run it on Kaggle:
    python src/gradcam_gallery.py --weights weights/hmi_cnn_resnet18_fold0.pt
    python src/gradcam_gallery.py --name both_cnn --input both --arch cnn --weights models/both_cnn_fold0.pt

Samples are drawn at random (fixed seed), one per active region, inside each group. They are NOT the
most confident ones, so the gallery shows typical behaviour. The threshold is the one that maximises
TSS on this fold. Output: results/gradcam/<name>_fold<k>.png and .csv
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("", "data", "models", ".."):
    sys.path.insert(0, os.path.join(HERE, sub))
from cnn import build_model  # noqa: E402
from dataset import SolarDataset, load_config  # noqa: E402
from eval import best_threshold  # noqa: E402
from gradcam import GradCAM, superposer  # noqa: E402

GROUPS = {"hit": "Hit (flare, flagged)", "false_alarm": "False alarm", "miss": "Miss (flare, not flagged)"}


def pick(table: pd.DataFrame, threshold: float, n: int, seed: int) -> pd.DataFrame:
    """Up to n samples per group, each from a different active region."""
    flagged = table.prob >= threshold
    masks = {"hit": (table.y == 1) & flagged, "false_alarm": (table.y == 0) & flagged, "miss": (table.y == 1) & ~flagged}
    chosen = []
    for group, mask in masks.items():
        part = table[mask].sample(frac=1, random_state=seed).drop_duplicates("ar").head(n)
        chosen.append(part.assign(group=group))
    return pd.concat(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM gallery: hits, false alarms, misses.")
    parser.add_argument("--name", default="hmi_cnn_resnet18", help="prediction name without _fold<k>")
    parser.add_argument("--input", choices=["hmi", "aia", "both"], default="hmi")
    parser.add_argument("--arch", choices=["cnn", "resnet18"], default="resnet18")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--preds-dir", default="results/preds")
    parser.add_argument("--out-dir", default="results/gradcam")
    args = parser.parse_args()

    config = {**load_config(args.config), "val_fold": args.fold}
    dataset = SolarDataset(config, "validation", data_root=args.data_root)
    preds = pd.read_csv(os.path.join(args.preds_dir, f"{args.name}_fold{args.fold}_validation.csv"))
    table = preds.merge(dataset.table[["id", "y", "cls", "ar"]], on="id")
    threshold = best_threshold(table.y.to_numpy(), table.prob.to_numpy())
    chosen = pick(table, threshold, args.n, args.seed)

    model = build_model(args.input, config, arch=args.arch)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    position = {sample_id: i for i, sample_id in enumerate(dataset.table.id)}

    figure, axes = plt.subplots(len(GROUPS), args.n, figsize=(2.6 * args.n, 2.9 * len(GROUPS)), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    worst = 0.0
    with GradCAM(model) as cam:
        for row, group in enumerate(GROUPS):
            for column, sample in enumerate(chosen[chosen.group == group].itertuples()):
                item = dataset[position[sample.id]]
                x = torch.cat([item["hmi"], item["aia"]]) if args.input == "both" else item[args.input]
                heat, prob = cam(x.unsqueeze(0))
                worst = max(worst, abs(prob - sample.prob))
                channel = dataset.hmi_channels[0] if args.input != "aia" else dataset.aia_channels[0]
                stats = dataset.norm[channel]
                shown = item["hmi" if args.input != "aia" else "aia"][0].numpy() * stats["std"] + stats["mean"]
                axes[row][column].imshow(superposer(np.clip(shown, 0, 1), heat))
                axes[row][column].set_title(f"{GROUPS[group]}\n{sample.cls}, p={sample.prob:.2f}, AR {sample.ar}", fontsize=8)

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, f"{args.name}_fold{args.fold}")
    figure.suptitle(f"{args.name}, fold {args.fold}, threshold {threshold:.3f}")
    figure.tight_layout()
    figure.savefig(base + ".png", dpi=130)
    chosen[["group", "id", "ar", "cls", "y", "prob"]].to_csv(base + ".csv", index=False)
    print(f"wrote {base}.png and .csv | counts: {chosen.group.value_counts().to_dict()}")
    print(f"largest gap with the saved probabilities: {worst:.4f}"
          + ("  <- WARNING: these weights or this preprocessing do not match the CSV" if worst > 0.02 else ""))


if __name__ == "__main__":
    main()
