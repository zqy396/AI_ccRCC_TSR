"""Stromal fraction from measured areas or explicitly mapped segmentation outputs."""
import argparse
import csv
import math
from pathlib import Path
import sys


def stromal_percent(tumor, stroma):
    """Areas must be finite and measured in the same units."""
    if not all(math.isfinite(x) and x >= 0 for x in (tumor, stroma)):
        raise ValueError("expected non-negative finite areas")
    denominator = tumor + stroma
    if not math.isfinite(denominator):
        raise ValueError("non-finite total area")
    return stroma / denominator * 100 if denominator else None


def measure(path, tumor, stroma, scores):
    import numpy as np
    array = np.load(path, allow_pickle=False, mmap_mode="r")
    if not isinstance(array, np.ndarray) or not array.size or array.dtype.kind not in "iuf":
        raise ValueError("expected a non-empty numeric NPY array")
    if not np.isfinite(array).all():
        raise ValueError("non-finite array values")
    if tumor < 0 or stroma < 0 or tumor == stroma:
        raise ValueError("choose two distinct non-negative labels")
    if scores:
        if array.ndim != 3 or max(tumor, stroma) >= array.shape[2]:
            raise ValueError("expected H x W x C scores with both channels present")
        array = array.argmax(axis=-1)
    elif array.ndim != 2 or array.dtype.kind not in "iu":
        raise ValueError("expected a 2D integer label image")
    return int(np.count_nonzero(array == tumor)), int(np.count_nonzero(array == stroma))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    tab = sub.add_parser("areas", help="CSV with sample_id,tumor_area,stroma_area")
    tab.add_argument("csv", type=Path)
    for name in ("labels", "scores"):
        a = sub.add_parser(name, help="2D labels or channel-last scores in NPY files")
        a.add_argument("files", type=Path, nargs="+")
        a.add_argument("--tumor", type=int, required=True)
        a.add_argument("--stroma", type=int, required=True)
    args = p.parse_args()
    result = []
    seen = set()

    def add(sample, tumor, stroma):
        if not sample or sample in seen:
            raise ValueError("missing or duplicate sample_id")
        seen.add(sample)
        pct = stromal_percent(tumor, stroma)
        result.append([sample, "NA" if pct is None else f"{pct:.6f}"])

    try:
        if args.mode == "areas":
            with args.csv.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not {"sample_id", "tumor_area", "stroma_area"} <= set(reader.fieldnames or []):
                    raise ValueError("required columns: sample_id,tumor_area,stroma_area")
                for row in reader:
                    add((row["sample_id"] or "").strip(), float(row["tumor_area"]), float(row["stroma_area"]))
        else:
            for path in args.files:
                add(path.stem, *measure(path, args.tumor, args.stroma, args.mode == "scores"))
        if not result:
            raise ValueError("no observations")
    except (ValueError, TypeError, OSError) as exc:
        p.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sample_id", "stromal_fraction_percent"])
    writer.writerows(result)


if __name__ == "__main__":
    main()
