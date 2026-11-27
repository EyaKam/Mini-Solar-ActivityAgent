"""Training loop shared by the image models (contract from the work plan).

Contract
    train(model, train_loader, val_loader, config, options) -> path of the saved checkpoint
    evaluate(model, loader, threshold) -> dict of metrics (same formulas as eval.py)

Imbalance strategies (about 6% of training samples are positive); compare them on fold 0 and log each in results.csv
    --imbalance weight     weighted BCE, positives weighted by negatives/positives (default)
    --imbalance focal      focal loss (gamma 2), no weight: hard examples count more
    --imbalance oversample balanced sampling: each batch draws positives and negatives equally, plain BCE

Model choice
    --arch cnn       small CNN from scratch (step 4)
    --arch resnet18  ResNet-18, --pretrained for ImageNet weights (the encoder for fusion)

Input
    --input aia    AIA channels only (94, 131)
    --input hmi    HMI magnetogram only
    --input both   model C, early fusion: HMI + AIA stacked as one tensor (1 + 2 = 3 channels),
                   fed to the same single-branch architecture as aia/hmi

Leakage rule
    --select last (default) keeps the final epoch. --select best picks the epoch on validation: optimistic,
    and for folds 1 to 4 it leaks into the fusion model. Use last for every run that feeds fusion.

Output name
    <input>_<arch>_<strategy>_fold<k>, with the parts left out when they are the default:
    aia_cnn_fold0 for the default run, aia_cnn_focal_fold0, aia_resnet18_oversample_fold0, ...
    eval.py scores each name: python src/eval.py --name <name> --val-fold <k>

Run (from the repo root)
    python src/train.py --input aia                       # official fold 0, default settings
    python src/train.py --input aia --imbalance focal     # one strategy to compare
    python src/train.py --input aia --val-fold 1          # out-of-fold run
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
sys.path.insert(0, os.path.join(HERE, "models"))
from dataset import SolarDataset, load_config, make_loader  # noqa: E402
from eval import best_threshold, metrics  # noqa: E402
from cnn import build_model  # noqa: E402


class FocalLoss(nn.Module):
    """Focal loss on logits: (1 - p_t)^gamma * BCE. Easy samples (p_t near 1) contribute little."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        return ((1 - p_t) ** self.gamma * bce).mean()


def make_train_loader(config: dict, data_root: str, imbalance: str) -> DataLoader:
    """Training loader. For 'oversample' the batches are drawn with balanced probability."""
    if imbalance != "oversample":
        return make_loader(config, "train", data_root=data_root)
    dataset = SolarDataset(config, "train", augment=True, data_root=data_root)
    labels = dataset.labels
    class_count = np.array([max(int((labels == 0).sum()), 1), max(int((labels == 1).sum()), 1)])
    weights = torch.tensor(1.0 / class_count[labels.astype(int)], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
    return DataLoader(dataset, batch_size=int(config["batch_size"]), sampler=sampler,
                      num_workers=int(config["num_workers"]), drop_last=False)


def get_input(batch: dict, input_name: str) -> torch.Tensor:
    """The tensor a model reads for this batch. 'both' stacks HMI then AIA on the channel axis
    (1 + 2 = 3 channels): early fusion, model C."""
    if input_name == "both":
        return torch.cat([batch["hmi"], batch["aia"]], dim=1)
    return batch[input_name]


def model_name(args, fold: int) -> str:
    arch = "" if args.arch == "cnn" else f"_{args.arch}"
    strategy = "" if args.imbalance == "weight" else f"_{args.imbalance}"
    return f"{args.input}_cnn{arch}{strategy}_fold{fold}"


@torch.no_grad()
def predict(model: nn.Module, loader, device: str, input_name: str) -> pd.DataFrame:
    model.eval()
    ids, probs, labels = [], [], []
    for batch in loader:
        logits = model(get_input(batch, input_name).to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch["label"].numpy())
        ids.extend(batch["id"])
    return pd.DataFrame({"id": ids, "prob": np.concatenate(probs), "y": np.concatenate(labels)})


def evaluate(model: nn.Module, loader, threshold: float, device: str = "cpu", input_name: str = "aia") -> dict:
    """Metrics of the model on one loader at a given threshold (contract function)."""
    table = predict(model, loader, device, input_name)
    return metrics(table.y.to_numpy(), table.prob.to_numpy(), threshold)


def train_one_epoch(model, loader, loss_fn, optimizer, device: str, input_name: str) -> float:
    model.train()
    total, count = 0.0, 0
    started = time.time()
    for step, batch in enumerate(loader, 1):
        if step == 1 or step % 50 == 0:
            print(f"    batch {step}/{len(loader)} | {time.time() - started:.0f}s", flush=True)
        x, y = get_input(batch, input_name).to(device), batch["label"].to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        count += len(y)
    return total / count


def train(model, train_loader, val_loader, config: dict, options: dict) -> str:
    """Contract function. Returns the checkpoint path. Writes validation predictions as a side effect."""
    device, input_name, fold, name = options["device"], options["input"], options["val_fold"], options["name"]
    labels = train_loader.dataset.labels
    n_pos, n_neg = int(labels.sum()), int(len(labels) - labels.sum())
    print(f"\n=== {name} | fold {fold} left out | train {len(labels)} ({n_pos} positives) | "
          f"validation {len(val_loader.dataset)} | device {device} ===", flush=True)

    model = model.to(device)
    if options["imbalance"] == "focal":
        loss_fn = FocalLoss(gamma=2.0)
    elif options["imbalance"] == "weight":
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    else:  # oversample: the sampler already balances the classes
        loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=options["epochs"])

    best = {"TSS": -np.inf, "epoch": 0, "state": None}
    for epoch in range(1, options["epochs"] + 1):
        started = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, input_name)
        scheduler.step()
        val = predict(model, val_loader, device, input_name)
        threshold = best_threshold(val.y.to_numpy(), val.prob.to_numpy())
        m = metrics(val.y.to_numpy(), val.prob.to_numpy(), threshold)
        print(f"epoch {epoch:2d}/{options['epochs']} | loss {loss:.4f} | val TSS {m['TSS']:.3f}  "
              f"AUC {m['AUC']:.3f} | {time.time() - started:.0f}s", flush=True)
        if options["select"] == "last" or m["TSS"] > best["TSS"]:
            best = {"TSS": m["TSS"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}

    model.load_state_dict(best["state"])
    print(f"kept epoch {best['epoch']} (validation TSS {best['TSS']:.3f}, selection: {options['select']})")

    os.makedirs(options["models_dir"], exist_ok=True)
    ckpt = os.path.join(options["models_dir"], f"{name}.pt")
    torch.save(best["state"], ckpt)

    table = predict(model, val_loader, device, input_name)[["id", "prob"]]
    os.makedirs(options["preds_dir"], exist_ok=True)
    out = os.path.join(options["preds_dir"], f"{name}_validation.csv")
    table.to_csv(out, index=False)
    print(f"wrote {out} ({len(table)} rows)", flush=True)
    return ckpt


def run_fold(config: dict, fold: int, args, device: str) -> None:
    config = {**config, "val_fold": fold}
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers
    torch.manual_seed(int(config["seed"]) + fold)
    np.random.seed(int(config["seed"]) + fold)

    train_loader = make_train_loader(config, args.data_root, args.imbalance)
    val_loader = make_loader(config, "validation", data_root=args.data_root)
    model = build_model(args.input, config, arch=args.arch, width=args.width, pretrained=args.pretrained)
    name = model_name(args, fold)
    options = {
        "device": device, "input": args.input, "val_fold": fold, "name": name,
        "imbalance": args.imbalance, "epochs": args.epochs, "lr": args.lr,
        "weight_decay": args.weight_decay, "select": args.select,
        "models_dir": args.models_dir, "preds_dir": config.get("preds_dir", "results/preds"),
    }
    train(model, train_loader, val_loader, config, options)

    if args.with_test:  # end of the project only, by agreement
        test_loader = make_loader(config, "test", data_root=args.data_root)
        model.load_state_dict(torch.load(os.path.join(args.models_dir, f"{name}.pt"), map_location=device))
        table = predict(model, test_loader, device, args.input)[["id", "prob"]]
        out = os.path.join(options["preds_dir"], f"{name}_test.csv")
        table.to_csv(out, index=False)
        print(f"wrote {out} ({len(table)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an image model (AIA or HMI) and write its predictions.")
    parser.add_argument("--input", choices=["aia", "hmi", "both"], required=True,
                        help="both = model C, early fusion (HMI + AIA stacked as 3 channels)")
    parser.add_argument("--arch", choices=["cnn", "resnet18"], default="cnn")
    parser.add_argument("--pretrained", action="store_true", help="ImageNet weights (resnet18 only)")
    parser.add_argument("--imbalance", choices=["weight", "focal", "oversample"], default="weight")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--val-fold", type=int, default=None, help="fold left out (default: val_fold of the config)")
    parser.add_argument("--all-folds", action="store_true", help="run every fold, one after the other")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--select", choices=["best", "last"], default="last",
                        help="last (default, safe for fusion) or best (picks the epoch on validation: optimistic)")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--with-test", action="store_true", help="also write test predictions (end of project only)")
    args = parser.parse_args()

    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.all_folds:
        folds = list(range(int(config["n_folds"])))
    else:
        folds = [args.val_fold if args.val_fold is not None else int(config["val_fold"])]
    for fold in folds:
        run_fold(config, fold, args, device)
    print(f"\nnext: python src/eval.py --name {model_name(args, folds[0])} --val-fold {folds[0]}")


if __name__ == "__main__":
    main()