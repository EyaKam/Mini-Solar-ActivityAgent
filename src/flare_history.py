"""Does the region's past flare activity (NOAA GOES X-ray reports) improve the current best model?

    python src/flare_history.py                   # both lists together (default)
    python src/flare_history.py --source noaa     # or: hek
    python src/flare_history.py --extra <tag> --extra-dir <folder>   # also give it one more model's predictions

Reads data/goes/goes-xrs-report_*.txt, downloaded from
https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-flares/x-rays/goes/xrs/
(they stop in late June 2017) and data/hek/hek_*.json, the "SSW Latest Events" flares of the
Heliophysics Event Knowledgebase (https://www.lmsal.com/hek/her), which give a region number more often.

No leak: a sample only sees flares of its own region that had ENDED before its last image.
The combination is a logistic regression fitted on four folds and scored on the fifth.
The test set is not read.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_v2 import load, score  # noqa: E402
from eval import best_threshold  # noqa: E402

# date, start, end, peak, [location], class letter + 10 x intensity, satellite, integrated flux, [region]
LINE = re.compile(r"^\d{5}(\d{6})\s+(\d{4})\s+(\d{4}|\s{4}).{0,60}?\s([ABCMX])\s*(\d{1,3})\s+G\S{2}(?:\s+\S+E-\d\d)?(?:\s+(\d{4,5})\s)?")
SCALE = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}
MIN_GAIN = 0.03


def read_reports(folder: str) -> pd.DataFrame:
    rows, unread = [], 0
    for path in sorted(glob.glob(os.path.join(folder, "goes-xrs-report_*.txt"))):
        with open(path, encoding="latin-1") as f:
            for line in f:
                if not line.strip():
                    continue
                m = LINE.match(line.rstrip("\n") + " ")
                if not m:
                    unread += 1
                    continue
                date, start, end, letter, value, region = m.groups()
                day = pd.to_datetime(date, format="%y%m%d")
                minutes = lambda hhmm: int(hhmm[:2]) * 60 + int(hhmm[2:])
                stop = minutes(end if end.strip() else start)
                if stop < minutes(start):                 # the flare ran past midnight
                    stop += 24 * 60
                ar = None
                if region:
                    ar = int(region) + (10000 if int(region) < 10000 else 0)
                rows.append({"start": day + pd.Timedelta(minutes=minutes(start)), "end": day + pd.Timedelta(minutes=stop),
                             "flux": SCALE[letter] * int(value) / 10, "ar": ar})
    assert rows, f"no report found in {folder}"
    print(f"NOAA: {len(rows)} flares ({unread} lines not understood)")
    return pd.DataFrame(rows)


def read_hek(folder: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "hek_*.json"))):
        with open(path, encoding="utf-8") as f:
            answer = json.load(f)
        assert not answer.get("overmax"), f"{path} is truncated: download it in shorter periods"
        for e in answer["result"]:
            m = re.fullmatch(r"([ABCMX])(\d+(?:\.\d+)?)", (e.get("fl_goescls") or "").strip())
            if not m:
                continue
            ar = int(e.get("ar_noaanum") or 0)
            ar = None if ar <= 0 else ar + (10000 if ar < 10000 else 0)
            rows.append({"start": pd.to_datetime(e["event_starttime"]), "end": pd.to_datetime(e["event_endtime"]),
                         "flux": SCALE[m.group(1)] * float(m.group(2)), "ar": ar})
    assert rows, f"no HEK file found in {folder}"
    events = pd.DataFrame(rows).drop_duplicates(subset=["start", "flux"])   # a flare can be in two monthly files
    print(f"HEK: {len(events)} flares")
    return events


def merge(noaa: pd.DataFrame, hek: pd.DataFrame) -> pd.DataFrame:
    """One row per flare. Same flare = starts within 5 minutes and flux within 25%. NOAA's values come first."""
    events = noaa.sort_values("start").reset_index(drop=True)
    starts, flux = events.start.to_numpy(), events.flux.to_numpy()
    region = events.ar.to_numpy(dtype=float).copy()
    used, extra = np.zeros(len(events), dtype=bool), []
    window = np.timedelta64(5, "m")
    for e in hek.sort_values("start").itertuples():
        low = np.searchsorted(starts, np.datetime64(e.start) - window, side="left")
        high = np.searchsorted(starts, np.datetime64(e.start) + window, side="right")
        near = [i for i in range(low, high) if not used[i] and 0.8 <= e.flux / flux[i] <= 1.25]
        if not near:
            extra.append({"start": e.start, "end": e.end, "flux": e.flux, "ar": e.ar})
            continue
        i = min(near, key=lambda k: abs(starts[k] - np.datetime64(e.start)))
        used[i] = True
        if np.isnan(region[i]) and not pd.isna(e.ar):
            region[i] = e.ar
    print(f"merged: {int(used.sum())} flares in both lists, {len(extra)} only in HEK, {int((~used).sum())} only in NOAA")
    return pd.concat([events.assign(ar=region), pd.DataFrame(extra)], ignore_index=True)


def history(events: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Six numbers per sample, from the region's flares that ended before time t."""
    by_region = {ar: g for ar, g in events.groupby("ar")}
    empty = events.iloc[:0]
    out = []
    for ar, t in zip(samples.ar, samples.t):
        g = by_region.get(int(ar), empty)
        past = g[g.end <= t]
        day = past[past.end > t - pd.Timedelta(hours=24)]
        three = past[past.end > t - pd.Timedelta(hours=72)]
        out.append({"max_24h": np.log10(max(day.flux.max() if len(day) else 0, 1e-8)),
                    "max_72h": np.log10(max(three.flux.max() if len(three) else 0, 1e-8)),
                    "sum_24h": np.log10(max(day.flux.sum(), 1e-8)),
                    "n_c_24h": np.log1p((day.flux >= 1e-6).sum()),
                    "n_m_ever": np.log1p((past.flux >= 1e-5).sum()),
                    "m_72h": float((three.flux >= 1e-5).any())})
    return pd.DataFrame(out, index=samples.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flare history on top of the current best model.")
    parser.add_argument("--source", choices=["both", "noaa", "hek"], default="both")
    parser.add_argument("--extra", default=None, help="prediction name without _fold<k>, e.g. a train_v2.py tag")
    parser.add_argument("--extra-dir", default="results/preds")
    parser.add_argument("--measures", default=None, help="CSV written by src/magnetic_features.py")
    args = parser.parse_args()
    source = args.source
    splits = pd.read_csv("results/splits.csv", dtype={"id": str}).set_index("id")
    index = pd.read_csv("results/index.csv", dtype=str, keep_default_na=False).set_index("id")
    table = splits.join(index[["magnetogram", "usable"]])
    table = table[(table.split == "train") & (table.usable == "True")].copy()
    table["t"] = pd.to_datetime(table.magnetogram.str.extract(r"(\d{4}-\d\d-\d\dT\d{6})__")[0], format="%Y-%m-%dT%H%M%S")

    if source == "noaa":
        events = read_reports("data/goes")
    elif source == "hek":
        events = read_hek("data/hek")
    else:
        events = merge(read_reports("data/goes"), read_hek("data/hek"))
    large = events[events.flux >= 0.99e-5]
    print(f"with a region number: {events.ar.notna().mean():.0%} of all flares, {large.ar.notna().mean():.0%} of M and X")
    events = events.dropna(subset=["ar"]).astype({"ar": int})

    # check of the region matching: rebuild the label from the reports (flares peaking in the next 24 h)
    by_region = {ar: g for ar, g in events.groupby("ar")}
    covered = table[table.t < pd.Timestamp("2017-06-25" if source == "noaa" else "2017-12-31")]
    rebuilt = []
    for ar, t in zip(covered.ar, covered.t):
        g = by_region.get(int(ar))
        hit = g is not None and ((g.flux >= 1e-5) & (g.end > t) & (g.start <= t + pd.Timedelta(hours=24, minutes=10))).any()
        rebuilt.append(int(hit))
    rebuilt = pd.Series(rebuilt, index=covered.index)
    print(f"label check: {rebuilt[covered.y == 1].mean():.1%} of positive samples have an M+ flare in the reports, "
          f"{rebuilt[covered.y == 0].mean():.1%} of negative ones do\n")

    features = history(events, table)
    cols = list(features.columns)
    parts = []
    for f in range(5):
        p = pd.concat([load("results/preds", m, f) for m in ("aia_cnn", "hmi_cnn_resnet18")], axis=1, join="inner")
        p.columns = ["aia", "hmi"]
        if args.extra:
            p = p.join(load(args.extra_dir, args.extra, f).rename("extra"), how="inner")
        parts.append(p.join(table[["y", "ar", "fold"]]).join(features))
    data = pd.concat(parts)
    models = ["aia", "hmi"] + (["extra"] if args.extra else [])
    for c in models:
        clipped = data[c].clip(1e-6, 1 - 1e-6)
        data["l_" + c] = np.log(clipped / (1 - clipped))
    data["average"] = (data.aia + data.hmi) / 2
    print(f"samples with a past flare in 72 h: {(data.max_72h > -8).mean():.0%} "
          f"(positives {(data[data.y == 1].max_72h > -8).mean():.0%})\n")

    def by_fold(columns):
        out = {}
        for f in range(5):
            train, test = data[data.fold != f], data[data.fold == f]
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            model.fit(train[columns], train.y)
            out[f] = pd.DataFrame({"prob": model.predict_proba(test[columns])[:, 1], "y": test.y, "ar": test.ar}, index=test.index)
        return out

    runs = {
        "current best (average)": {f: data[data.fold == f][["average", "y", "ar"]].rename(columns={"average": "prob"}) for f in range(5)},
        "images, learned weights": by_fold(["l_aia", "l_hmi"]),
        "flare history only": by_fold(cols),
        "images + flare history": by_fold(["l_aia", "l_hmi"] + cols),
    }
    for name, run in runs.items():
        s = score(run)
        print(f"{name:26s} TSS {s.TSS.mean():.3f}  blind {s['TSS blind'].mean():.3f}  AUC {s.AUC.mean():.3f}  "
              f"folds {s.TSS.round(3).tolist()}")

    if args.extra:
        runs["+ extra model + history"] = by_fold(["l_" + c for c in models] + cols)
        s = score(runs["+ extra model + history"])
        before = score(runs["images + flare history"]).TSS.mean()
        print(f"{'+ extra model + history':26s} TSS {s.TSS.mean():.3f}  blind {s['TSS blind'].mean():.3f}  AUC {s.AUC.mean():.3f}  "
              f"folds {s.TSS.round(3).tolist()}")
        print(f"the extra model changes 'images + flare history' by {s.TSS.mean() - before:+.3f}")

    measured = None
    if args.measures:
        table_m = pd.read_csv(args.measures, dtype={"id": str}).set_index("id").drop(columns="images_found", errors="ignore")
        assert data.index.isin(table_m.index).all(), f"{args.measures} does not cover all samples"
        data = data.join(table_m)                        # by_fold reads `data`, so it sees the new columns
        extra = list(table_m.columns)
        for name, columns in {"measurements only": extra,
                              "images + measurements": ["l_aia", "l_hmi"] + extra,
                              "+ history + measurements": ["l_aia", "l_hmi"] + cols + extra}.items():
            runs[name] = by_fold(columns)
            s = score(runs[name])
            print(f"{name:26s} TSS {s.TSS.mean():.3f}  blind {s['TSS blind'].mean():.3f}  AUC {s.AUC.mean():.3f}  "
                  f"folds {s.TSS.round(3).tolist()}")
        measured = score(runs["+ history + measurements"]).TSS - score(runs["images + flare history"]).TSS

    # 95% interval of the gain, redrawing whole active regions inside each fold
    base, new = runs["current best (average)"], runs["images + flare history"]
    rng = np.random.default_rng(0)
    prepared = []
    for f in range(5):
        y, ar = base[f].y.to_numpy(), base[f].ar.to_numpy()
        flags = [r[f].prob.to_numpy() >= best_threshold(y, r[f].prob.to_numpy()) for r in (base, new)]
        prepared.append((y, flags, [np.flatnonzero(ar == a) for a in np.unique(ar)]))
    gains = []
    for _ in range(1000):
        per_fold = []
        for y, (old, fresh), regions in prepared:
            rows = np.concatenate([regions[k] for k in rng.integers(len(regions), size=len(regions))])
            t = y[rows] == 1
            per_fold.append((fresh[rows][t].mean() - fresh[rows][~t].mean()) - (old[rows][t].mean() - old[rows][~t].mean()))
        gains.append(np.mean(per_fold))
    gain = score(new).TSS.mean() - score(base).TSS.mean()
    low, high = np.percentile(gains, [2.5, 97.5])
    print(f"\ngain over current best: {gain:+.3f}, 95% interval [{low:+.3f}, {high:+.3f}] -> "
          f"{'KEEP' if gain >= MIN_GAIN else 'not kept (rule: at least +0.03)'}")
    if measured is not None:
        print(f"measurements on top of history: {measured.mean():+.3f} (better on {int((measured > 0).sum())}/5 folds) -> "
              f"{'KEEP' if measured.mean() >= MIN_GAIN else 'not kept (rule: at least +0.03)'}")


if __name__ == "__main__":
    main()
