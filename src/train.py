"""Training loop shared by the image models (contract from the work plan).

Contract
    train(model, train_loader, val_loader, config, options) -> path of the saved checkpoint
    evaluate(model, loader, threshold) -> dict of metrics (same formulas as eval.py)

What it does
    1. trains on folds 1 to 4 (train split), using the batch key chosen with --input (aia or hmi),
    2. after each epoch scores the validation fold,
    3. keeps the final epoch (--select last, default) or the best one (--select best),
    4. writes the predictions to results/preds/<input>_cnn_fold<k>_validation.csv (columns id, prob).

Leakage rule
    --select best chooses the epoch using the validation fold. That is fine for fold 0 only if the
    score is reported as optimistic. For folds 1 to 4 it leaks into the fusion model, so use --select last
    (the default) for every run that feeds fusion.

Class imbalance
    The loss weights positives by (negatives / positives), about 15 here. The threshold is NOT tuned here;
    eval.py picks it on validation.

Run (from the repo root)
    python src/train.py --input aia                       # fold 0, official validation
    python src/train.py --input aia --val-fold 1          # out-of-fold run
    python src/train.py --input aia --all-folds           # five runs, one after the other
    python src/eval.py --name aia_cnn_fold0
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
sys.path.insert(0, os.path.join(HERE, "models"))
from dataset import load_config, make_loader  # noqa: E402
from eval import best_threshold, metrics  # noqa: E402
from cnn import build_model  # noqa: E402


@torch.no_grad()
def predict(model: nn.Module, loader, device: str, input_name: str) -> pd.DataFrame:
    model.eval()
    ids, probs, labels = [], [], []
    for batch in loader:
        logits = model(batch[input_name].to(device))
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
        x, y = batch[input_name].to(device), batch["label"].to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        count += len(y)
    return total / count


def train(model, train_loader, val_loader, config: dict, options: dict) -> str:
    """Contract function. Returns the checkpoint path. Writes validation predictions as a side effect."""
    device, input_name, fold = options["device"], options["input"], options["val_fold"]
    labels = train_loader.dataset.labels
    n_pos, n_neg = int(labels.sum()), int(len(labels) - labels.sum())
    print(f"\n=== {input_name} | fold {fold} left out | train {len(labels)} ({n_pos} positives) | "
          f"validation {len(val_loader.dataset)} | device {device} ===", flush=True)

    model = model.to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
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
    ckpt = os.path.join(options["models_dir"], f"{input_name}_cnn_fold{fold}.pt")
    torch.save(best["state"], ckpt)

    table = predict(model, val_loader, device, input_name)[["id", "prob"]]
    out = os.path.join(options["preds_dir"], f"{input_name}_cnn_fold{fold}_validation.csv")
    os.makedirs(options["preds_dir"], exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out} ({len(table)} rows)", flush=True)
    return ckpt


def run_fold(config: dict, fold: int, args, device: str) -> None:
    config = {**config, "val_fold": fold}
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers
    torch.manual_seed(int(config["seed"]) + fold)
    np.random.seed(int(config["seed"]) + fold)

    train_loader = make_loader(config, "train", data_root=args.data_root)
    val_loader = make_loader(config, "validation", data_root=args.data_root)
    model = build_model(args.input, config, width=args.width)
    options = {
        "device": device, "input": args.input, "val_fold": fold, "epochs": args.epochs,
        "lr": args.lr, "weight_decay": args.weight_decay, "select": args.select,
        "models_dir": args.models_dir, "preds_dir": config.get("preds_dir", "results/preds"),
    }
    train(model, train_loader, val_loader, config, options)

    if args.with_test:  # end of the project only, by agreement
        test_loader = make_loader(config, "test", data_root=args.data_root)
        ckpt = os.path.join(args.models_dir, f"{args.input}_cnn_fold{fold}.pt")
        model.load_state_dict(torch.load(ckpt, map_location=device))
        table = predict(model, test_loader, device, args.input)[["id", "prob"]]
        out = os.path.join(options["preds_dir"], f"{args.input}_cnn_fold{fold}_test.csv")
        table.to_csv(out, index=False)
        print(f"wrote {out} ({len(table)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an image CNN (AIA or HMI) and write its predictions.")
    parser.add_argument("--input", choices=["aia", "hmi"], required=True)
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
    print(f"\nnext: python src/eval.py --name {args.input}_cnn_fold{folds[0]}")


if __name__ == "__main__":
    main()
