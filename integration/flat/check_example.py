"""Check the mask against a trusted CT Profiles checkout on its example plane."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import numpy as np
import zarr

HERE = Path(__file__).resolve().parent
export_validity = runpy.run_path(str(HERE / "export_validity.py"))["export_validity"]


def check(repo, folder):
    def run(script, *args):
        return subprocess.run(
            [sys.executable, "-I", "-B", repo / script, *args], cwd=folder,
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout

    run("demo/make_example.py", "input")
    for policy, extra, complete in (
        ("mirror", [], 63), ("sparse", [], 170),
        ("inventory", ["--missing", "input/missing.json"], 87),
    ):
        src = folder / f"{policy}.zarr"
        dst = folder / f"{policy}-validity.zarr"
        info = json.loads(run(
            "tool/render.py", "extract", "--ct", "input/scan.zarr",
            "--surface", "input/plane.tifxyz", "--window", "0", "0", "10", "17",
            "--tile", "6", "--storage", policy, "--out", src, *extra,
        ))
        stats = export_validity(src, dst)
        group = zarr.open_group(str(src), mode="r")
        mask = zarr.open_array(str(dst), mode="r")[:]
        np.testing.assert_array_equal(mask.all(axis=0), group["complete"][:])
        np.testing.assert_array_equal(mask, group["reason"][:] == 0)
        if stats["complete_profiles"] != complete:
            raise AssertionError(f"Unexpected complete count for {policy}")
        if stats["observed_samples"] != info["counts"]["observed_samples"]:
            raise AssertionError(f"Unexpected observation count for {policy}")
        if mask[8, 0, 0] != 1 or group["0"][8, 0, 0] != 0:
            raise AssertionError("Expected a measured zero")
        print(json.dumps({"policy": policy, **stats}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="trusted CT Profiles v2.1.0 checkout")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        check(args.repo.resolve(strict=True), Path(tmp))
