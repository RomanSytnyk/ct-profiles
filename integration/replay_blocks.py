"""Reproduce the two controlled block returns from local scroll data."""
import argparse
import csv
import json
from pathlib import Path
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECK = runpy.run_path(str(ROOT / "integration" / "check_reader.py"))
STAGE = runpy.run_path(str(ROOT / "benchmark" / "stage.py"))

import numpy as np
import zarr

# Surface segment -> (field manifest, withheld ZYX, expected counts before and after).
CASES = {
    "w00": ("768_w00", (113, 29, 30), 119604, 146627),
    "w060": ("768_w060", (92, 24, 34), 128435, 147456),
}


def coverage(folder):
    group = zarr.open_group(str(folder), mode="r")
    full = (group["reason"][:] == 0).all(axis=0)
    np.testing.assert_array_equal(full, group["complete"][:])
    return full


def check_full_rebuild(updated, rebuilt):
    groups = [zarr.open_group(str(p), mode="r") for p in (updated, rebuilt)]
    for name in ("0", "reason", "support", "complete"):
        np.testing.assert_array_equal(groups[0][name][:], groups[1][name][:])
    for name in ("repair.csv", "joint.csv"):
        if (updated / name).read_bytes() != (rebuilt / name).read_bytes():
            raise ValueError(f"{name} differs from a full rebuild")


def replay(args, work):
    name, key, expected_before, expected_after = CASES[args.segment]
    spec = STAGE["FIELDS"][name]
    y, x, _ = spec["window"]
    source = args.root / spec["scan"]
    surface = args.root / spec["surface"]
    if not surface.is_dir():
        raise FileNotFoundError(surface)
    if any(p.resolve() in work.resolve().parents for p in (source, surface)):
        raise ValueError("use a temporary directory outside the input arrays and surfaces")
    # Only the copy returned by stage() is ever modified.
    scan = work / "scan.zarr"
    staged = STAGE["stage"](name, source, scan)
    block = scan.joinpath(*map(str, key))
    held = work / "withheld"
    block.rename(held)
    params = ("extract", "--ct", scan, "--surface", surface, "--storage", "mirror",
              "--window", y, x, 384, 384, "--tile", 128, "--engine", args.engine,
              "--reader-layers", spec["reader_layers"])
    before, after, fresh = (work / s for s in ("before", "after", "fresh"))
    call = CHECK["command"]
    call("render.py", *params, "--out", before)
    old = coverage(before)
    with (before / "repair.csv").open(newline="") as stream:
        counts = [int(r["alone"]) for r in csv.DictReader(stream)
                  if tuple(int(r[c]) for c in ("cz", "cy", "cx")) == key]
    if len(counts) != 1:
        raise ValueError("expected one repair record for the held block")
    predicted = counts[0]
    held.rename(block)
    call("render.py", *params, "--refresh", before, "--out", after)
    new = coverage(after)
    if np.any(old & ~new):
        raise ValueError("a previously complete profile lost support")
    recovered = int((new & ~old).sum())
    np.testing.assert_array_equal([old.sum(), new.sum(), recovered],
                                  [expected_before, expected_after, predicted])
    call("render.py", *params, "--out", fresh)
    check_full_rebuild(after, fresh)
    report = dict(segment=args.segment, engine=args.engine, yx=[y, x], withheld_zyx=key,
                  source_chunks=staged["blocks"], before=int(old.sum()), after=int(new.sum()),
                  predicted=predicted, recovered=recovered, still_incomplete=int((~new).sum()),
                  matches_full_rebuild=True, model_checked=False)
    if args.villa is not None:
        backend = CHECK["SCORE"]["backend"](args.villa, args.weights)
        for label, folder in (("before", before), ("after", after)):
            result = CHECK["compare"](folder, args.villa, args.weights, backend)
            np.testing.assert_equal(result["complete"], report[label])
            report["reader_" + label] = result
        report["model_checked"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", choices=CASES)
    parser.add_argument("--root", type=Path, required=True,
                        help="Directory containing PHerc0841 or PHerc1447 in the original layout")
    parser.add_argument("--engine", choices=("python", "native"), default="python")
    parser.add_argument("--villa", type=Path, help="Local pinned Villa tree for optional scoring")
    parser.add_argument("--weights", type=Path, help="Local Reader-v3 weights for optional scoring")
    args = parser.parse_args()
    if (args.villa is None) != (args.weights is None):
        parser.error("--villa and --weights must be provided together")
    with tempfile.TemporaryDirectory() as work:
        result = replay(args, Path(work))
    print(json.dumps({"status": "PASS", **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
