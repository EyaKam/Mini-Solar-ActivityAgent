"""Three experiments against the same control: more time steps, flare strength as a second target, more AIA channels.

The small CNN, the folds, the optimiser and the "keep the last epoch" rule are the same as in train.py.
Change ONE option at a time and compare with the control (first command).

    control        python src/train_v2.py --all-folds
    4 time steps   python src/train_v2.py --all-folds --steps 4
    flare strength python src/train_v2.py --all-folds --target aux
    more AIA       python src/train_v2.py --all-folds --aia 94 131 171 193 211
    CNN + GRU      python src/train_v2.py --all-folds --arch gru
    compare        python src/compare_v2.py

Inputs
    --steps 1   the last image only (what every model used until now)
    --steps 4   last image, then the change since 12 h, 5 h and 1 h 30 before it
    --arch gru     one small CNN reads each of the 4 images (oldest to newest, not differences), then a GRU
                   follows how they change. Implies --steps 4. The default, --arch cnn, stacks everything.
    --target aux   second output that predicts log10(peak flux). The flare probability still comes from
                   the yes/no output, so scores are computed exactly as before.

The samples are those of the earlier models (usable = True in results/index.csv), whatever the options,
so scores are comparable. A missing earlier image is replaced by the next later one (change = 0).
A channel missing altogether is replaced by its average value.

Images are decoded once into a cache of uint8 arrays (one file per channel). The test set is never read.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("", "data", "models"):
    sys.path.insert(0, os.path.join(HERE, sub))
from cnn import SmallCNN  # noqa: E402
from dataset import load_config  # noqa: E402
from eval import best_threshold, metrics  # noqa: E402
from prepare_aia import read_end_times  # noqa: E402
from split import find_data_root  # noqa: E402

# minutes before the start of the forecast window: the four images of an SDOBenchmark sample
SLOTS = (720, 300, 90, 10)
MAGNETOGRAM = "magnetogram"


# ------------------------------------------------------------------- cache ----
def files_by_slot(sample_dir: str, end: pd.Timestamp, last_max_minutes: float) -> list:
    """[{channel: file name} for each slot]. An image goes to the nearest slot."""
    slots = [{} for _ in SLOTS]
    if not os.path.isdir(sample_dir):
        return slots
    for name in os.listdir(sample_dir):
        if not name.endswith(".jpg") or "__" not in name:
            continue
        stamp, channel = name[:-4].split("__")
        before = (end - pd.to_datetime(stamp, format="%Y-%m-%dT%H%M%S")).total_seconds() / 60
        k = min(range(len(SLOTS)), key=lambda i: abs(before - SLOTS[i]))
        is_last = k == len(SLOTS) - 1
        if is_last and not -5 <= before <= last_max_minutes:    # same rule as prepare_aia.py
            continue
        if not is_last and abs(before - SLOTS[k]) > 60:
            continue
        distance = abs(before - SLOTS[k])
        if channel not in slots[k] or distance < slots[k][channel][0]:
            slots[k][channel] = (distance, name)
    return [{c: name for c, (_, name) in slot.items()} for slot in slots]


def cache_paths(cache_dir: str, channel: str, size: int) -> tuple:
    base = os.path.join(cache_dir, f"{channel}_{size}")
    return base + ".npy", base + "_present.npy"


def build_cache(table: pd.DataFrame, channels: list, size: int, cache_dir: str, data_root: str,
                config: dict, threads: int) -> None:
    """One array per channel: (samples, 4 time steps, size, size) uint8, plus which images exist."""
    os.makedirs(cache_dir, exist_ok=True)
    ids_file = os.path.join(cache_dir, "ids.json")
    ids = table.id.tolist()
    if os.path.exists(ids_file):
        with open(ids_file) as f:
            assert json.load(f) == ids, f"{cache_dir} was built for other samples: delete it or use --cache-dir"
    else:
        with open(ids_file, "w") as f:
            json.dump(ids, f)

    todo = [c for c in channels if not all(os.path.exists(p) for p in cache_paths(cache_dir, c, size))]
    if not todo:
        return
    gigabytes = len(todo) * len(table) * len(SLOTS) * size * size / 1e9
    print(f"caching {todo} at {size} px: {gigabytes:.1f} GB in {cache_dir} (done once)", flush=True)
    end_times = read_end_times(data_root)
    arrays = {c: np.lib.format.open_memmap(cache_paths(cache_dir, c, size)[0] + ".tmp", mode="w+", dtype=np.uint8,
                                           shape=(len(table), len(SLOTS), size, size)) for c in todo}
    present = {c: np.zeros((len(table), len(SLOTS)), dtype=bool) for c in todo}
    paths, names = table.path.tolist(), table.id.tolist()

    def one(i: int) -> None:
        folder = os.path.join(data_root, paths[i])
        slots = files_by_slot(folder, end_times[names[i]], float(config["last_step_max_minutes"]))
        for k, files in enumerate(slots):
            for c in todo:
                if c not in files:
                    continue
                image = Image.open(os.path.join(folder, files[c])).convert("L")
                if np.asarray(image).std() < float(config["blank_std"]):
                    continue
                if image.size != (size, size):
                    image = image.resize((size, size), Image.BILINEAR)
                arrays[c][i, k] = np.asarray(image, dtype=np.uint8)
                present[c][i, k] = True

    started = time.time()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for n, _ in enumerate(pool.map(one, range(len(table))), 1):
            if n % 1000 == 0 or n == len(table):
                print(f"  {n}/{len(table)} samples ({time.time() - started:.0f}s)", flush=True)
    for c in todo:
        data_file, present_file = cache_paths(cache_dir, c, size)
        arrays[c].flush()
        del arrays[c]                                   # close before renaming (needed on Windows)
        os.replace(data_file + ".tmp", data_file)       # an interrupted run leaves no half-built cache
        np.save(present_file, present[c])
        print(f"  {c}: share of images found per time step (oldest first) "
              f"{np.round(present[c].mean(axis=0), 3).tolist()}", flush=True)


def channel_stats(cache_dir: str, channel: str, size: int, train_rows: np.ndarray, config: dict) -> tuple:
    """(mean, std) on a 0..1 scale. Magnetogram: fixed, keeps the sign. Others: training folds only."""
    if channel == MAGNETOGRAM:
        return 128 / 255, 128 / 255
    if os.path.exists(config["norm_file"]):
        with open(config["norm_file"]) as f:
            known = json.load(f)
        if channel in known:
            return known[channel]["mean"], known[channel]["std"]
    data_file, present_file = cache_paths(cache_dir, channel, size)
    data, present = np.load(data_file, mmap_mode="r"), np.load(present_file)
    rows = train_rows[present[train_rows, -1]]
    assert len(rows), f"no image found for channel {channel}: check its name"
    total = total_sq = count = 0.0
    for start in range(0, len(rows), 256):
        x = data[rows[start:start + 256], -1].astype(np.float64) / 255.0
        total, total_sq, count = total + x.sum(), total_sq + (x ** 2).sum(), count + x.size
    mean = total / count
    return mean, float(np.sqrt(total_sq / count - mean ** 2))


# ----------------------------------------------------------------- loading ----
class CachedDataset(Dataset):
    def __init__(self, table: pd.DataFrame, rows: np.ndarray, channels: list, stats: dict, size: int,
                 cache_dir: str, steps: int, augment: bool, flux_stats: tuple, sequence: bool = False):
        self.sequence = sequence                         # True: images in time order instead of differences
        self.rows, self.channels, self.stats, self.size = rows, channels, stats, size
        self.cache_dir, self.steps, self.augment = cache_dir, steps, augment
        self.ids = table.id.to_numpy()[rows]
        self.labels = table.y.to_numpy()[rows].astype(np.float32)
        self.flux = ((log_flux(table.peak_flux.to_numpy()[rows]) - flux_stats[0]) / flux_stats[1]).astype(np.float32)
        self.present = {c: np.load(cache_paths(cache_dir, c, size)[1]) for c in channels}
        self._data = None                                # opened in each worker, not copied to it

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple:
        if self._data is None:
            self._data = {c: np.load(cache_paths(self.cache_dir, c, self.size)[0], mmap_mode="r") for c in self.channels}
        row = self.rows[i]
        planes = []
        for c in self.channels:
            have = self.present[c][row]
            frames = [None] * len(SLOTS)
            later = None
            for k in reversed(range(len(SLOTS))):        # newest to oldest, a gap takes the next later image
                if have[k]:
                    later = k
                frames[k] = later
            if later is None:
                planes += [np.zeros((self.size, self.size), np.float32)] * self.steps
                continue
            if frames[-1] is None:                       # newest image missing: take the most recent one
                newest = max(k for k in range(len(SLOTS)) if have[k])
                frames = [newest if f is None else f for f in frames]
            mean, std = self.stats[c]

            def read(k: int) -> np.ndarray:
                return (self._data[c][row, frames[k]].astype(np.float32) / 255.0 - mean) / std

            if self.sequence:
                planes += [read(k) for k in range(len(SLOTS))]
                continue
            last = read(len(SLOTS) - 1)
            planes.append(last)
            if self.steps == 4:
                planes += [last - read(k) for k in range(len(SLOTS) - 1)]
        x = torch.from_numpy(np.stack(planes).astype(np.float32))
        if self.augment and torch.rand(1).item() < 0.5:
            x = x.flip(-2)                               # vertical flip only, as in dataset.py
        return x, self.labels[i], self.flux[i]


def log_flux(flux: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(flux, 1e-7, 1e-2))           # below 1e-7 the dataset means "nothing happened"


# ---------------------------------------------------------------- training ----
class CnnGru(nn.Module):
    """The same small CNN on every time step, then a GRU over the 4 vectors (oldest first)."""

    def __init__(self, in_channels: int, width: int, n_outputs: int, hidden: int = 128):
        super().__init__()
        self.in_channels = in_channels
        self.frame = SmallCNN(in_channels=in_channels, width=width)
        self.frame.head = nn.Identity()
        self.gru = nn.GRU(16 * width, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, n_outputs))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x is (batch, channels * steps, H, W) with all the steps of a channel together
        batch, _, height, width = x.shape
        frames = x.view(batch, self.in_channels, -1, height, width).transpose(1, 2)    # (batch, steps, channels, H, W)
        vectors = self.frame.encode(frames.reshape(-1, self.in_channels, height, width))
        _, last_state = self.gru(vectors.view(batch, frames.shape[1], -1))
        return last_state[-1]


def build_model(in_channels: int, target: str, width: int, arch: str = "cnn") -> nn.Module:
    if arch == "gru":                                    # in_channels is per time step
        return CnnGru(in_channels, width, 2 if target == "aux" else 1)
    model = SmallCNN(in_channels=in_channels, width=width)
    if target == "aux":
        model.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(16 * width, 2))
    return model


def outputs(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model.head(model.encode(x))                   # (batch, 1) or (batch, 2)


@torch.no_grad()
def predict(model: nn.Module, loader, device: str) -> np.ndarray:
    model.eval()
    return np.concatenate([torch.sigmoid(outputs(model, x.to(device))[:, 0].float()).cpu().numpy()
                           for x, _, _ in loader])


def run_fold(table: pd.DataFrame, fold: int, channels: list, args, config: dict, device: str) -> None:
    seed = int(config["seed"]) + fold
    torch.manual_seed(seed)
    np.random.seed(seed)

    usable = table.usable.to_numpy()
    train_rows = np.flatnonzero(usable & (table.fold.to_numpy() != fold))
    val_rows = np.flatnonzero(usable & (table.fold.to_numpy() == fold))
    if args.limit:                                       # code check only
        train_rows, val_rows = train_rows[:args.limit], val_rows[:args.limit]

    stats = {c: channel_stats(args.cache_dir, c, args.size, train_rows, config) for c in channels}
    train_flux = log_flux(table.peak_flux.to_numpy()[train_rows])
    flux_stats = (train_flux.mean(), train_flux.std() + 1e-8)

    def loader(rows, train: bool) -> DataLoader:
        dataset = CachedDataset(table, rows, channels, stats, args.size, args.cache_dir, args.steps, train, flux_stats,
                                sequence=args.arch == "gru")
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=train, num_workers=args.num_workers,
                          pin_memory=device == "cuda", persistent_workers=args.num_workers > 0)

    train_loader, val_loader = loader(train_rows, True), loader(val_rows, False)
    y_train, y_val = table.y.to_numpy()[train_rows], table.y.to_numpy()[val_rows]
    n_pos, n_neg = int(y_train.sum()), int(len(y_train) - y_train.sum())
    in_channels = len(channels) if args.arch == "gru" else len(channels) * args.steps
    model = build_model(in_channels, args.target, args.width, args.arch).to(device)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    print(f"\n=== {args.tag} | fold {fold} left out | train {len(train_rows)} ({n_pos} positives) | "
          f"validation {len(val_rows)} ({int(y_val.sum())}) | {len(channels) * args.steps} input planes | {args.arch} | {device} ===",
          flush=True)

    for epoch in range(1, args.epochs + 1):
        started, total = time.time(), 0.0
        model.train()
        for x, y, flux in train_loader:
            x, y, flux = x.to(device), y.to(device), flux.to(device)
            optimizer.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                out = outputs(model, x)
                loss = bce(out[:, 0], y)
                if args.target == "aux":
                    loss = loss + args.flux_weight * nn.functional.smooth_l1_loss(out[:, 1], flux)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(y)
        scheduler.step()
        line = f"epoch {epoch:2d}/{args.epochs} | loss {total / len(train_rows):.4f}"
        if 0 < y_val.sum() < len(y_val):
            prob = predict(model, val_loader, device)
            m = metrics(y_val, prob, best_threshold(y_val, prob))   # shown only: no epoch is chosen with it
            line += f" | val TSS {m['TSS']:.3f} AUC {m['AUC']:.3f}"
        print(f"{line} | {time.time() - started:.0f}s", flush=True)

    name = f"{args.tag}_fold{fold}"
    os.makedirs(args.models_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.models_dir, f"{name}.pt"))
    os.makedirs(args.preds_dir, exist_ok=True)
    out_file = os.path.join(args.preds_dir, f"{name}_validation.csv")
    pd.DataFrame({"id": table.id.to_numpy()[val_rows], "prob": predict(model, val_loader, device)}).to_csv(out_file, index=False)
    print(f"wrote {out_file} ({len(val_rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Small CNN with time steps, flux target and extra AIA channels.")
    parser.add_argument("--input", choices=["aia", "hmi", "both"], default="both")
    parser.add_argument("--steps", type=int, choices=[1, 4], default=1)
    parser.add_argument("--arch", choices=["cnn", "gru"], default="cnn")
    parser.add_argument("--target", choices=["binary", "aux"], default="binary")
    parser.add_argument("--flux-weight", type=float, default=0.5, help="weight of the flux error with --target aux")
    parser.add_argument("--aia", nargs="+", default=None, help="AIA channels (default: aia_channels of the config)")
    parser.add_argument("--size", type=int, default=256, help="image side; 128 takes 4 times less disk")
    parser.add_argument("--val-fold", type=int, default=None)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--threads", type=int, default=16, help="images read in parallel while caching")
    parser.add_argument("--cache-dir", default="/kaggle/temp/solar_cache" if os.path.isdir("/kaggle") else "data/cache")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--preds-dir", default="results/preds")
    parser.add_argument("--tag", default=None, help="name of the run (default: built from the options)")
    parser.add_argument("--limit", type=int, default=0, help="use only N samples per part, to check the code runs")
    args = parser.parse_args()

    config = load_config(args.config)
    aia = [str(c) for c in (args.aia or config["aia_channels"])]
    channels = {"aia": aia, "hmi": [MAGNETOGRAM], "both": [MAGNETOGRAM] + aia}[args.input]
    if args.arch == "gru":
        args.steps = 4
    args.batch_size = args.batch_size or int(config["batch_size"])
    args.num_workers = int(config["num_workers"]) if args.num_workers is None else args.num_workers
    if args.tag is None:
        args.tag = f"v2_{args.input}_t{args.steps}_{args.target}" + ("_gru" if args.arch == "gru" else "")
        if args.input != "hmi":
            args.tag += "_" + "-".join(aia)
        args.tag += f"_s{args.size}" + ("_limit" if args.limit else "")

    splits = pd.read_csv(config["splits_file"], dtype={"ar": str})
    index = pd.read_csv(config["index_file"], dtype=str, keep_default_na=False)[["id", "usable"]]
    table = splits.merge(index, on="id", validate="one_to_one")
    table = table[table.split == "train"].reset_index(drop=True)     # the test set is never read
    table["usable"] = table.usable == "True"

    data_root = find_data_root(args.data_root or config["data_root"])
    build_cache(table, channels, args.size, args.cache_dir, data_root, config, args.threads)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = range(int(config["n_folds"])) if args.all_folds else \
        [args.val_fold if args.val_fold is not None else int(config["val_fold"])]
    for fold in folds:
        run_fold(table, fold, channels, args, config, device)
    print(f"\nnext: python src/compare_v2.py")


if __name__ == "__main__":
    main()
