"""Prepare one paired field on a temporary subset of a local CT mirror."""

import argparse
import csv
import json
from pathlib import Path
import runpy
import tempfile

import numpy as np
import tifffile
import zarr

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STAGE = runpy.run_path(str(PROJECT / "benchmark/stage.py"))
STAGE["FIELDS"].update(json.loads((HERE / "field_0800.json").read_text()))
RENDER = runpy.run_path(str(PROJECT / "tool/render.py"))
export_validity = runpy.run_path(str(HERE / "export_validity.py"))["export_validity"]
FIELDS = {
    "w00": ("768_w00", (113, 29, 30)),
    "w060": ("768_w060", (92, 24, 34)),
    "0800": ("512_0800", (93, 45, 24)),
}


def prepare(tag, root, target):
    name, key = FIELDS[tag]
    spec = STAGE["FIELDS"][name]
    y, x, _ = spec["window"]
    scan = root / spec["scan"]
    surface = root / spec["surface"]
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a destination outside the input collection")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp)
        subset = tmp / "scan"
        STAGE["stage"](name, scan, subset)
        dest = tmp / "views"
        dest.mkdir()

        def extract(state, storage, *options):
            params = [
                "extract", "--ct", subset, "--surface", surface, "--storage", storage,
                "--window", y, x, 512, 512, "--reader-layers", spec["reader_layers"],
                "--tile", 128, "--out", dest / state, *options,
            ]
            return RENDER["extract"](RENDER["parser"]().parse_args(list(map(str, params))))

        chunk = subset.joinpath(*map(str, key))
        held = tmp / "hold"
        chunk.rename(held)
        extract("gap", "mirror")
        extract("partial", "sparse")
        with (dest / "gap/repair.csv").open(newline="") as stream:
            predicted, = [
                int(row["alone"]) for row in csv.DictReader(stream)
                if tuple(int(row[c]) for c in ("cz", "cy", "cx")) == key
            ]
        held.rename(chunk)
        update = extract("restored", "mirror", "--refresh", dest / "gap")
        extract("reference", "mirror")
        groups = {s: zarr.open_group(str(dest / s), mode="r")
                  for s in ("gap", "partial", "restored", "reference")}
        for field in ("0", "complete", "reason", "support"):
            np.testing.assert_array_equal(groups["restored"][field][:], groups["reference"][field][:])
        for table in ("joint.csv", "repair.csv"):
            if (dest / "restored" / table).read_bytes() != (dest / "reference" / table).read_bytes():
                raise ValueError(f"{table} differs from a fresh extraction")
        counts = {}
        for state in ("gap", "restored"):
            counts[state] = export_validity(dest / state, dest / (state + ".valid"))
            complete = groups[state]["complete"][:]
            tifffile.imwrite(dest / (state + ".tif"), complete * np.uint8(255))
        values = groups["gap"]["0"][:]
        supported = groups["gap"]["reason"][:] == 0
        partial = groups["partial"]["0"][:]
        np.testing.assert_array_equal(values[supported], partial[supported])
        sentinel = zarr.open_array(str(dest / "sentinel"), mode="w-", shape=values.shape,
                                   chunks=(17, 128, 128), dtype="f4", compressor=None)
        sentinel[:] = np.where(supported, values, 255)
        before = supported.all(0)
        after = groups["restored"]["complete"][:].astype(bool)
        recovered = int((after & ~before).sum())
        if (before & ~after).any() or recovered != predicted:
            raise ValueError("Repair prediction failed")
        result = dict(tag=tag, yx=[y, x], key=key, counts=counts, predicted=predicted,
                      recovered=recovered, tiles=update["tiles_sampled"], refresh_matches=True)
        (dest / "record.json").write_text(json.dumps(result, indent=2) + "\n")
        dest.rename(target)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", choices=FIELDS)
    parser.add_argument("root", type=Path, help="Local authorized collection")
    parser.add_argument("output", type=Path, help="New directory for this field")
    args = parser.parse_args()
    print(json.dumps(prepare(args.field, args.root, args.output), indent=2))
