"""Magnetic parameters of each sample's active region, from the HMI SHARP series of Stanford's JSOC.

    python src/sharp_features.py --self-test                # checks the matching on made-up answers
    python src/sharp_features.py --month 2014-01            # downloads one month only, to try it
    python src/sharp_features.py                            # downloads what is missing -> results/sharp_features.csv
    python src/flare_history.py --measures results/sharp_features.csv       # does it help?

Keyword values only (no image), series hmi.sharp_cea_720s, one record every 3 hours, saved in data/sharp/.
A sample gets the last record of its region at or before its last magnetogram (never later, at most 6 h
older), and the change of a few values since 24 hours before. JSOC times are TAI, about half a minute
ahead of UTC, so this errs on the early side.
These are the "definitive" values, computed after the fact: a live forecast would use the near-real-time
series, which differ a little. The test set is not read.
"""
import argparse
import calendar
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

URL = "http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info"
SERIES = "hmi.sharp_cea_720s"
# the 18 parameters of Bobra & Couvidat (2015)
PARAMS = ["USFLUX", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZD", "TOTUSJZ", "MEANALP", "MEANJZH",
          "TOTUSJH", "ABSNJZH", "SAVNCPP", "MEANPOT", "TOTPOT", "MEANSHR", "SHRGT45", "R_VALUE", "AREA_ACR"]
CHANGING = ["USFLUX", "TOTUSJH", "TOTPOT", "SHRGT45", "R_VALUE"]
KEYS = ["T_REC", "HARPNUM", "NOAA_AR", "NOAA_ARS", "LON_FWT"] + PARAMS
MAX_AGE = pd.Timedelta(hours=6)
DAY = pd.Timedelta(hours=24)


def download(month: str, folder: str) -> str:
    """month: 'YYYY-MM'. Does nothing if the file is already there."""
    path = os.path.join(folder, f"sharp_{month}.json")
    if os.path.exists(path):
        return path
    year, number = int(month[:4]), int(month[5:])
    days = calendar.monthrange(year, number)[1]
    query = {"op": "rs_list", "ds": f"{SERIES}[][{year}.{number:02d}.01_00:00:00_TAI/{days}d@3h]", "key": ",".join(KEYS)}
    with urllib.request.urlopen(URL + "?" + urllib.parse.urlencode(query), timeout=300) as response:
        text = response.read().decode("utf-8")
    records = read_answer(json.loads(text))                  # stops here if JSOC answered with an error
    os.makedirs(folder, exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".part", path)
    print(f"  {month}: {len(records)} records, {len(text) / 1e6:.1f} MB", flush=True)
    return path


def read_answer(answer: dict) -> pd.DataFrame:
    if answer.get("status") != 0:
        raise RuntimeError(f"JSOC refused the query: {answer.get('error', answer)}")
    columns = {k["name"]: k["values"] for k in answer.get("keywords", [])}
    if not columns:                                          # a month without any record
        return pd.DataFrame(columns=KEYS)
    missing = [k for k in KEYS if k not in columns]
    assert not missing, f"keywords absent from the answer: {missing}"
    return pd.DataFrame({k: columns[k] for k in KEYS})


def prepare(records: pd.DataFrame) -> pd.DataFrame:
    """One row per (NOAA region, time). If two patches carry the same region, the one with most flux is kept."""
    records = records.copy()
    records["time"] = pd.to_datetime(records.T_REC.str.replace("_TAI", "", regex=False), format="%Y.%m.%d_%H:%M:%S",
                                     errors="coerce")
    for name in PARAMS + ["LON_FWT", "NOAA_AR"]:
        records[name] = pd.to_numeric(records[name], errors="coerce")       # "MISSING" becomes NaN
    numbers = []
    for listed, main in zip(records.NOAA_ARS, records.NOAA_AR):
        found = {int(x) for x in str(listed).split(",") if x.strip().isdigit() and int(x) > 0}
        if main == main and main > 0:
            found.add(int(main))
        numbers.append(sorted(found))
    records["ar"] = numbers
    records = records.explode("ar").dropna(subset=["ar", "time", "USFLUX"])
    records = records.sort_values("USFLUX").drop_duplicates(subset=["ar", "time"], keep="last")
    return records.astype({"ar": int}).sort_values(["ar", "time"])


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build(records: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """samples: columns ar and t (NaT when the sample has no image). Returns one row per sample."""
    by_region = {ar: (g.time.to_numpy(), g) for ar, g in records.groupby("ar")}

    def last_record(ar, when):
        if ar not in by_region or pd.isna(when):
            return None
        times, rows = by_region[ar]
        i = np.searchsorted(times, np.datetime64(when), side="right") - 1
        if i < 0 or when - pd.Timestamp(times[i]) > MAX_AGE:
            return None
        return rows.iloc[i]

    out = []
    for ar, t in zip(samples.ar, samples.t):
        now = last_record(int(ar), t)
        before = last_record(int(ar), t - DAY) if now is not None else None
        row = {name: 0.0 for name in PARAMS}
        row.update({f"{name}_change": 0.0 for name in CHANGING})
        row.update({"limb": 0.0, "sharp_found": float(now is not None)})
        if now is not None:
            for name in PARAMS:
                if now[name] == now[name]:
                    row[name] = signed_log(now[name])
            if now.LON_FWT == now.LON_FWT:
                row["limb"] = abs(now.LON_FWT) / 90.0
        if before is not None:
            for name in CHANGING:
                change = signed_log(now[name]) - signed_log(before[name])
                if change == change:
                    row[f"{name}_change"] = change
        out.append(row)
    return pd.DataFrame(out, index=samples.index)


def read_samples(splits_file: str = "results/splits.csv", index_file: str = "results/index.csv") -> pd.DataFrame:
    splits = pd.read_csv(splits_file, dtype={"id": str}).set_index("id")
    splits = splits[splits.split == "train"]                 # the test set is never read
    index = pd.read_csv(index_file, dtype=str, keep_default_na=False).set_index("id")
    stamp = index.magnetogram.reindex(splits.index).str.extract(r"(\d{4}-\d\d-\d\dT\d{6})__")[0]
    return splits[["ar"]].assign(t=pd.to_datetime(stamp, format="%Y-%m-%dT%H%M%S"))


def self_test() -> None:
    def answer(rows):
        return {"status": 0, "keywords": [{"name": k, "values": [r.get(k, "1.0") for r in rows]} for k in KEYS]}

    def row(time, ars, flux, harp="1"):
        return {"T_REC": time, "HARPNUM": harp, "NOAA_AR": ars.split(",")[0], "NOAA_ARS": ars,
                "USFLUX": str(flux), "LON_FWT": "45.0", "MEANGAM": "MISSING"}

    records = prepare(read_answer(answer([
        row("2014.01.01_00:00:00_TAI", "11111", 100),
        row("2014.01.02_00:00:00_TAI", "11111,22222", 300),
        row("2014.01.02_00:00:00_TAI", "22222", 50, "2"),    # smaller patch of region 22222: ignored
        row("2014.01.02_03:00:00_TAI", "11111", 999)])))     # after the sample: must not be used
    samples = pd.DataFrame({"ar": [11111, 22222, 11111, 33333, 11111],
                            "t": pd.to_datetime(["2014-01-02 01:00", "2014-01-02 01:00", "2014-01-05 00:00",
                                                 "2014-01-02 01:00", None])})
    out = build(records, samples)
    assert np.isclose(out.USFLUX[0], np.log1p(300)) and np.isclose(out.USFLUX_change[0], np.log1p(300) - np.log1p(100)), out
    assert np.isclose(out.USFLUX[1], np.log1p(300)) and out.USFLUX_change[1] == 0, out
    assert out.sharp_found.tolist() == [1, 1, 0, 0, 0], out.sharp_found.tolist()
    assert out.MEANGAM[0] == 0 and out.limb[0] == 0.5 and not out.isna().any().any(), out
    try:
        read_answer({"status": 1, "error": "bad record set"})
    except RuntimeError:
        print("self-test OK: no later record used, stale and unknown regions left empty, errors reported")
        return
    raise AssertionError("an error answer was accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description="SHARP parameters per sample.")
    parser.add_argument("--folder", default="data/sharp")
    parser.add_argument("--out", default="results/sharp_features.csv")
    parser.add_argument("--month", default=None, help="only download this month (YYYY-MM) and show what came back")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.month:
        path = download(args.month, args.folder)
        with open(path, encoding="utf-8") as f:
            records = prepare(read_answer(json.load(f)))
        print(f"{path}: {len(records)} (region, time) rows, {records.ar.nunique()} NOAA regions")
        print(records[["ar", "T_REC", "USFLUX", "TOTUSJH", "R_VALUE"]].head().to_string(index=False))
        return

    samples = read_samples()
    needed = samples.t.dropna()
    months = sorted(set((needed.dt.to_period("M")).astype(str)) | set((needed - DAY - MAX_AGE).dt.to_period("M").astype(str)))
    print(f"{len(months)} months needed, from {months[0]} to {months[-1]}")
    parts = []
    for month in months:
        with open(download(month, args.folder), encoding="utf-8") as f:
            parts.append(read_answer(json.load(f)))
    records = prepare(pd.concat([p for p in parts if len(p)], ignore_index=True))
    table = build(records, samples)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index_label="id")
    print(f"wrote {args.out} ({len(table)} samples); SHARP record found for {table.sharp_found.mean():.1%} of them")


if __name__ == "__main__":
    main()
