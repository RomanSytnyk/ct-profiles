"""Exercise the public CLI with a fresh disposable scan. No archive or network."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import zarr


HERE = Path(__file__).resolve().parent
RENDER = HERE.parent / "tool" / "render.py"
MAKE = HERE / "make_example.py"


def call(folder, script, *args, fail=False):
    p = subprocess.run([sys.executable, "-I", "-B", str(script), *args],
                       cwd=folder, text=True, capture_output=True, timeout=10)
    if fail:
        if p.returncode == 0:
            raise AssertionError("existing files were accepted")
    elif p.returncode:
        raise RuntimeError(p.stderr)
    return p.stdout


def snapshot(folder):
    return {p.relative_to(folder): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


class TestExample(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.exercise(Path(tmp), "python")

    @unittest.skipUnless((RENDER.parent / "native_build.json").is_file(), "optional local build")
    def test_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.exercise(Path(tmp), "native")

    def exercise(self, folder, engine):
        call(folder, MAKE, "input")
        scan = folder / "input" / "scan.zarr"
        keys = {"0.0.1", "1.0.1", "1.1.0", "1.1.2", "2.1.1"}
        self.assertTrue(all(not (scan / k).exists() for k in keys))
        self.assertTrue((scan / "1.0.0").is_file())
        common = ("extract", "--engine", engine, "--ct", "input/scan.zarr", "--surface", "input/plane.tifxyz",
                  "--window", "0", "0", "10", "17", "--tile", "6")

        # Independent expected values from the analytic plane and integer offsets.
        d, row, col = np.indices((17, 10, 17))
        z, y, x = 20-d, 1+row, 1+col
        src = 5 + 2*z + 3*y + x
        src[(z == 12) & (x == 1) & (y == 1)] = 0
        pair = (x >= 8) & (x < 16) & (y < 8) & (z < 16)
        other = ((x < 8) | (x >= 16)) & (y >= 8) & (z >= 8) & (z < 16)
        fill = (x >= 8) & (x < 16) & (y >= 8) & (z >= 16)

        def extract(name, policy, count, restored=False, refresh=False):
            args = [*common, "--storage", policy, "--out", name]
            if policy == "inventory":
                args.extend(["--missing", "input/after.json" if restored else "input/missing.json"])
            if refresh:
                args.extend(["--refresh", "mirror.zarr"])
            info = json.loads(call(folder, RENDER, *args))
            self.assertEqual(info, json.loads((folder / name / "summary.json").read_text()))
            omitted = other | (pair & (not restored))
            invalid = {"sparse": np.zeros_like(omitted), "mirror": omitted | fill,
                       "inventory": omitted}[policy]
            self.assertEqual(info["counts"]["complete_profiles"], count)
            self.assertEqual(info["counts"]["observed_samples"], int((~invalid).sum()))
            g = zarr.open_group(str(folder / name), mode="r")
            np.testing.assert_array_equal(g["0"][:], np.where(omitted | fill, 0, src))
            np.testing.assert_array_equal(g["reason"][:], 4 * invalid)
            np.testing.assert_array_equal(g["support"][:], ~invalid)
            np.testing.assert_array_equal(g["complete"][:], ~invalid.any(axis=0))
            return info

        first = extract("mirror.zarr", "mirror", 63)
        self.assertEqual(first["engine"],engine)
        command = RENDER.parent / "plan.py"
        selected = json.loads(call(folder,command,"mirror.zarr","--available","input/missing.json"))
        self.assertEqual(selected["best_pair"],first["best_pair"])
        self.assertEqual(selected["best_pair"]["alone_plus_joint"],56)
        (folder/"only.json").write_text("[[0,0,1]]")
        one = json.loads(call(folder,command,"mirror.zarr","--available","only.json"))
        self.assertEqual(one["eligible"],1)
        self.assertIsNone(one["best_pair"])
        blank = extract("sparse.zarr", "sparse", 170)
        known = extract("inventory.zarr", "inventory", 87)
        self.assertIsNone(blank["best_pair"])
        for info in (first, known):
            self.assertEqual(info["best_pair"], {"keys": [[0, 0, 1], [1, 0, 1]],
                                                 "alone_plus_joint": 56, "joint": 56})
        with (folder / "mirror.zarr" / "repair.csv").open(newline="") as f:
            alone = sorted(int(r["alone"]) for r in csv.DictReader(f))
            self.assertEqual(alone, [0, 0, 6, 21, 24])
        call(folder, RENDER, "features", "--profiles", "inventory.zarr", "--window",
             "0", "0", "10", "17", "--policy", "depth", "--out", "features.npz")
        with np.load(folder / "features.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["observed"], ~(pair | other))
            np.testing.assert_array_equal(data["complete"], ~(pair | other).any(axis=0))
            np.testing.assert_array_equal(data["features"][pair | other], 0)
            self.assertTrue(np.isfinite(data["features"]).all())

        before = snapshot(folder)
        call(folder, RENDER, *common, "--storage", "mirror", "--out", "mirror.zarr", fail=True)
        call(folder, MAKE, "input", "--add-pair")
        call(folder, MAKE, "input", "--add-pair", fail=True)
        after = snapshot(folder)
        self.assertEqual(set(after) - set(before), {Path("input/scan.zarr") / k
                                                    for k in ("0.0.1", "1.0.1")})
        self.assertTrue(all(after[k] == v for k, v in before.items()))
        updated = extract("updated.zarr", "mirror", 119, restored=True, refresh=True)
        full = extract("full.zarr", "mirror", 119, restored=True)
        self.assertEqual(updated["counts"], full["counts"])
        self.assertEqual((updated["tiles_reused"], updated["tiles_sampled"]), (2, 4))
        for name in ("joint.csv", "repair.csv"):
            self.assertEqual((folder / "updated.zarr" / name).read_bytes(),
                             (folder / "full.zarr" / name).read_bytes())
        extract("inventory_after.zarr", "inventory", 143, restored=True)
        self.assertTrue(all(snapshot_entry == (folder / key).read_bytes()
                            for key, (snapshot_entry, _) in before.items()))
        print("PASS  mirror 63 -> 119   inventory 87 -> 143   sparse 170   pair +56")
        print("PASS  refresh 2 reused, 4 recomputed   values and masks match fresh extraction")


if __name__ == "__main__":
    unittest.main(verbosity=2)


