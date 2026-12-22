"""Physical measurements on the HMI magnetogram of each sample (no network, no GPU).

    python src/magnetic_features.py             # on Kaggle -> results/magnetic_features.csv
    python src/magnetic_features.py --self-test # checks the measurements on drawn shapes
    python src/flare_history.py --measures results/magnetic_features.csv     # does it help?

In the JPG, grey 128 is zero field, white and black are the two polarities, saturated at full scale.
Measured on the last image:
    strong_area       pixels with a strong field
    flux              total field strength where there is a field
    balance           smaller polarity / larger polarity (1 = as much positive as negative)
    contact           area where strong positive and strong negative are close (the polarity inversion line)
    contact_gradient  how sharply the field changes there
    r_value           field strength near that line (after Schrijver's R)
and the change of flux and contact since the image 12 hours before.
The thresholds below were fixed before looking at any score. The test set is not read.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))

STRONG = 0.5      # fraction of full scale above which the field is "strong"
FIELD = 0.2       # above this there is a field, below it is mostly noise
NEAR = 11         # px, width of the neighbourhood that counts as "touching"
WIDE = 31         # px, neighbourhood of the inversion line used for r_value
NAMES = ["strong_area", "flux", "balance", "contact", "contact_gradient", "r_value"]


def grow(mask: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))) > 0


def measure(grey: np.ndarray) -> dict:
    """grey: uint8 magnetogram."""
    smooth = np.asarray(Image.fromarray(grey).filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)
    field = (smooth - 128.0) / 127.0
    strength = np.abs(field)
    positive, negative = field > STRONG, field < -STRONG
    contact = grow(positive, NEAR) & grow(negative, NEAR)
    gy, gx = np.gradient(field)
    steepness = np.hypot(gx, gy)
    near_line = grow(contact, WIDE) if contact.any() else contact
    plus, minus = field[field > FIELD].sum(), -field[field < -FIELD].sum()
    return {"strong_area": np.log1p((positive | negative).sum()),
            "flux": np.log1p(strength[strength > FIELD].sum()),
            "balance": float(min(plus, minus) / max(plus, minus)) if max(plus, minus) > 0 else 0.0,
            "contact": np.log1p(contact.sum()),
            "contact_gradient": float(steepness[contact].mean()) if contact.any() else 0.0,
            "r_value": np.log1p(strength[near_line & (strength > FIELD)].sum())}


def self_test() -> None:
    def picture(gap: int) -> np.ndarray:
        image = np.full((256, 256), 128, np.uint8)
        image[100:150, 60:120] = 255                     # positive spot
        image[100:150, 120 + gap:180 + gap] = 0          # negative spot, `gap` pixels further right
        return image

    empty, far, close = measure(np.full((256, 256), 128, np.uint8)), measure(picture(50)), measure(picture(2))
    assert all(empty[n] == 0 for n in NAMES), empty
    assert far["contact"] == 0 and far["r_value"] == 0 and far["strong_area"] > 0 and far["balance"] > 0.95, far
    assert close["contact"] > 0 and close["r_value"] > 0 and close["contact_gradient"] > 0, close
    print("self-test OK: no field -> all zero; spots far apart -> no contact; spots side by side -> contact")


def main() -> None:
    parser = argparse.ArgumentParser(description="Magnetic measurements per sample.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out", default="results/magnetic_features.csv")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()

    from dataset import load_config
    from prepare_aia import read_end_times
    from split import find_data_root
    from train_v2 import files_by_slot

    config = load_config(args.config)
    data_root = find_data_root(args.data_root or config["data_root"])
    end_times = read_end_times(data_root)
    splits = pd.read_csv(config["splits_file"], dtype={"ar": str})
    splits = splits[splits.split == "train"].reset_index(drop=True)      # the test set is never read

    def one(row) -> dict:
        folder = os.path.join(data_root, row.path)
        slots = files_by_slot(folder, end_times[row.id], float(config["last_step_max_minutes"]))
        found = []
        for files in slots:                                              # oldest first
            values = None
            if "magnetogram" in files:
                grey = np.asarray(Image.open(os.path.join(folder, files["magnetogram"])).convert("L"), dtype=np.uint8)
                if grey.std() >= float(config["blank_std"]):
                    values = measure(grey)
            found.append(values)
        available = [v for v in found if v is not None]
        last = found[-1] or (available[-1] if available else dict.fromkeys(NAMES, 0.0))
        first = found[0] or (available[0] if available else last)        # oldest available image
        return {"id": row.id, **last, "flux_change": last["flux"] - first["flux"],
                "contact_change": last["contact"] - first["contact"], "images_found": len(available)}

    started, rows = time.time(), []
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for n, result in enumerate(pool.map(one, splits.itertuples()), 1):
            rows.append(result)
            if n % 1000 == 0 or n == len(splits):
                print(f"  {n}/{len(splits)} samples ({time.time() - started:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(table)} rows); images found per sample: "
          f"{table.images_found.value_counts().sort_index().to_dict()}")
    print(table.drop(columns="id").describe().loc[["mean", "50%", "max"]].round(2).T.to_string())


if __name__ == "__main__":
    main()
