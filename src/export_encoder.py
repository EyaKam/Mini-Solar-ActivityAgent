"""Export the encoder vectors (512 numbers per sample) for the fusion model.

For each fold k, the model trained on the other four folds is used on fold k only.
Concatenating the five folds gives one vector per sample, each produced by a model that never saw that sample.
Training-fold vectors are never exported: a model has seen those samples, so its vectors would be too good.

Run from the repo root (the same as train.py):
    python src/export_encoder.py --input aia --arch resnet18 --stem aia_cnn_resnet18
    -> results/encoders/aia_cnn_resnet18_vectors.npz  (ids, vectors, folds)
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
sys.path.insert(0, os.path.join(HERE, "models"))
from dataset import load_config, make_loader  # noqa: E402
from cnn import build_model  # noqa: E402


def export_fold(stem: str, fold: int, input_name: str, arch: str, config: dict, device: str, models_dir: str, data_root: str = None):
    config = {**config, "val_fold": fold}
    model = build_model(input_name, config, arch=arch)
    checkpoint = os.path.join(models_dir, f"{stem}_fold{fold}.pt")
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device).eval()

    ids, vectors = [], []
    with torch.no_grad():
        for batch in make_loader(config, "validation", data_root=data_root):
            vectors.append(model.encode(batch[input_name].to(device)).cpu().numpy())
            ids.extend(batch["id"])
    vectors = np.concatenate(vectors)
    print(f"fold {fold}: {len(ids)} samples, vectors of length {vectors.shape[1]} from {checkpoint}", flush=True)
    return ids, vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Export out-of-fold encoder vectors for fusion.")
    parser.add_argument("--input", choices=["aia", "hmi"], required=True)
    parser.add_argument("--arch", choices=["cnn", "resnet18"], required=True)
    parser.add_argument("--stem", required=True, help="model name without the fold, e.g. aia_cnn_resnet18")
    parser.add_argument("--folds", default=None, help="comma-separated folds (default: all folds of the config)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out-dir", default="results/encoders")
    args = parser.parse_args()

    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = [int(f) for f in args.folds.split(",")] if args.folds else list(range(int(config["n_folds"])))

    all_ids, all_vectors, all_folds = [], [], []
    for fold in folds:
        ids, vectors = export_fold(args.stem, fold, args.input, args.arch, config, device, args.models_dir, args.data_root)
        all_ids.extend(ids)
        all_vectors.append(vectors)
        all_folds.extend([fold] * len(ids))

    vectors = np.concatenate(all_vectors)
    ids = np.array(all_ids)
    if len(set(ids.tolist())) != len(ids):
        raise SystemExit("some samples appear in more than one fold: stop, the export is wrong")
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{args.stem}_vectors.npz")
    np.savez(out, ids=ids, vectors=vectors, folds=np.array(all_folds))
    print(f"wrote {out}: {len(ids)} samples, {vectors.shape[1]} numbers each", flush=True)


if __name__ == "__main__":
    main()
