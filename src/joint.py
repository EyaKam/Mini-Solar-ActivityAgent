"""Model D, joint version: the HMI encoder and the AIA encoder are trained together, in the same fold.

Why this version: every fold trains its own pair of encoders from images, and the fusion layer is trained on the
same fold's features. No vector ever comes from a different model, so there is no mismatch between folds.

Architecture (per fold)
    AIA images -> AIA encoder (cnn or resnet18, 2 channels)  -> vector a
    HMI images -> HMI encoder (cnn or resnet18, 1 channel)   -> vector h
    attention over the two vectors -> weight per modality (hmi_weight + aia_weight = 1) -> one logit

Each encoder is a separate network: AIA and HMI have different channel counts, so one shared
convolution is not possible. "Common" here means one model, trained end to end, per fold.

Rules (same as train.py)
    --select last (the final epoch is kept, no epoch is chosen on validation)
    weighted BCE for the imbalance (about 6% positives)
    the threshold is chosen on the validation fold only to report TSS, as agreed

Run from the repo root, on Kaggle with GPU (about 25 to 30 minutes per fold for the cnn):
    python src/joint.py --val-fold 0
    python src/eval.py --name joint_cnn_fold0 --val-fold 0
Quick check of the code without data:
    python src/joint.py --self-test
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
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
sys.path.insert(0, os.path.join(HERE, "models"))
from dataset import SolarDataset, load_config  # noqa: E402
from eval import best_threshold, metrics  # noqa: E402
from cnn import build_model  # noqa: E402


class JointDataset(SolarDataset):
    """Only the samples where the AIA images AND the HMI magnetogram are present."""

    def __init__(self, config: dict, part: str, augment: bool = False, data_root: str = None):
        super().__init__(config, part, augment=augment, data_root=data_root)
        before = len(self.table)
        for channel in self.hmi_channels:
            if channel not in self.table.columns:
                raise KeyError(f"column '{channel}' is missing from the index: check prepare_aia.py")
            self.table = self.table[self.table[channel].astype(str) != ""]
        self.table = self.table.reset_index(drop=True)
        print(f"{part}: {len(self.table)} samples with AIA and HMI (out of {before} with AIA)", flush=True)


class JointModel(nn.Module):
    def __init__(self, config: dict, arch: str = "cnn", width: int = 16, pretrained: bool = False,
                 hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.aia_enc = build_model("aia", config, arch=arch, width=width, pretrained=pretrained)
        self.hmi_enc = build_model("hmi", config, arch=arch, width=width, pretrained=pretrained)
        dim = 16 * width if arch == "cnn" else 512   # SmallCNN encode: mean and max of 8*width channels
        self.proj_hmi = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.proj_aia = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, aia: torch.Tensor, hmi: torch.Tensor):
        z_hmi = self.proj_hmi(self.hmi_enc.encode(hmi))
        z_aia = self.proj_aia(self.aia_enc.encode(aia))
        z = torch.stack([z_hmi, z_aia], dim=1)                       # (batch, 2, hidden): index 0 = HMI
        w = torch.softmax(self.score(z).squeeze(-1), dim=1)          # (batch, 2)
        fused = (w.unsqueeze(-1) * z).sum(dim=1)
        return self.head(fused).squeeze(1), w


def run_epoch(model, loader, loss_fn, optimizer, device, train: bool):
    model.train(train)
    total, count, probs, weights, ids, labels = 0.0, 0, [], [], [], []
    with torch.set_grad_enabled(train):
        for step, batch in enumerate(loader, 1):
            if train and (step == 1 or step % 100 == 0):
                print(f"    batch {step}/{len(loader)}", flush=True)
            aia, hmi, y = batch["aia"].to(device), batch["hmi"].to(device), batch["label"].to(device)
            logits, w = model(aia, hmi)
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            count += len(y)
            if not train:
                probs.append(torch.sigmoid(logits).cpu().numpy())
                weights.append(w.cpu().numpy())
                labels.append(y.cpu().numpy())
                ids.extend(batch["id"])
    avg = total / count
    if train:
        return avg, None
    return avg, (ids, np.concatenate(probs), np.concatenate(weights), np.concatenate(labels))


def train_fold(config: dict, fold: int, args, device: str) -> None:
    config = {**config, "val_fold": fold}
    torch.manual_seed(int(config["seed"]) + fold)
    workers = int(config["num_workers"])
    batch = args.batch_size or int(config["batch_size"])

    train_ds = JointDataset(config, "train", augment=True, data_root=args.data_root)
    val_ds = JointDataset(config, "validation", data_root=args.data_root)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers)

    labels = train_ds.labels
    n_pos, n_neg = int(labels.sum()), int(len(labels) - labels.sum())
    print(f"\n=== joint_{args.arch} | fold {fold} left out | train {len(labels)} ({n_pos} positives) | "
          f"validation {len(val_ds)} ({int(val_ds.labels.sum())} positives) | device {device} ===", flush=True)

    model = JointModel(config, arch=args.arch, width=args.width, pretrained=args.pretrained).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss, _ = run_epoch(model, train_loader, loss_fn, optimizer, device, train=True)
        scheduler.step()
        _, (ids, prob, _, y) = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False)
        threshold = best_threshold(y, prob)
        m = metrics(y, prob, threshold)
        print(f"epoch {epoch:2d}/{args.epochs} | loss {train_loss:.4f} | val TSS {m['TSS']:.3f} "
              f"AUC {m['AUC']:.3f} | {time.time() - started:.0f}s", flush=True)

    # --select last: the model after the final epoch is the one we keep
    name = f"joint_{args.arch}_fold{fold}"
    os.makedirs(args.models_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.models_dir, f"{name}.pt"))

    _, (ids, prob, weights, _) = run_epoch(model, val_loader, loss_fn, None, device, train=False)
    preds_dir = config.get("preds_dir", "results/preds")
    os.makedirs(preds_dir, exist_ok=True)
    pd.DataFrame({"id": ids, "prob": prob}).to_csv(os.path.join(preds_dir, f"{name}_validation.csv"), index=False)
    os.makedirs("results/fusion", exist_ok=True)
    pd.DataFrame({"id": ids, "hmi_weight": weights[:, 0], "aia_weight": weights[:, 1]}).to_csv(
        os.path.join("results", "fusion", f"{name}_weights.csv"), index=False)
    print(f"mean HMI weight {weights[:, 0].mean():.3f} | wrote {preds_dir}/{name}_validation.csv", flush=True)


def self_test() -> None:
    config = {"aia_channels": ["94", "131"], "hmi_channels": ["magnetogram"]}
    for arch in ("cnn", "resnet18"):
        model = JointModel(config, arch=arch)
        aia, hmi = torch.randn(4, 2, 256, 256), torch.randn(4, 1, 256, 256)
        logit, w = model(aia, hmi)
        assert logit.shape == (4,), logit.shape
        assert w.shape == (4, 2) and torch.allclose(w.sum(1), torch.ones(4), atol=1e-5)
        loss = nn.BCEWithLogitsLoss()(logit, torch.tensor([0.0, 1.0, 0.0, 1.0]))
        loss.backward()
        print(f"{arch:9s} OK | logits {tuple(logit.shape)} | weights sum to 1 | "
              f"parameters {sum(p.numel() for p in model.parameters()):,}")
    print("self-test OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Model D, joint: two encoders trained together per fold.")
    parser.add_argument("--val-fold", type=int, default=None)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--arch", choices=["cnn", "resnet18"], default="cnn")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.all_folds:
        folds = list(range(int(config["n_folds"])))
    else:
        folds = [args.val_fold if args.val_fold is not None else int(config["val_fold"])]
    for fold in folds:
        train_fold(config, fold, args, device)
    print(f"\nnext: python src/eval.py --name joint_{args.arch}_fold{folds[0]} --val-fold {folds[0]}")


if __name__ == "__main__":
    main()
