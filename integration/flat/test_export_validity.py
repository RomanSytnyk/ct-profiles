"""Small local Zarr tests. Run with python -I -B test_export_validity.py."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import zarr

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "export_validity.py"
export_validity = runpy.run_path(str(SCRIPT))["export_validity"]


def snapshot(folder):
    return {p.relative_to(folder): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


class TestValidity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.dest = self.folder / "validity.zarr"
        self.src = self.folder / "profiles.zarr"

    def inputs(self, full=True):
        group = zarr.open_group(str(self.src), mode="w-")
        group.attrs["schema"] = "ct-profiles/1"
        for name, dtype, fill in (("0", "f4", 0), ("reason", "u1", 255)):
            array = group.create_dataset(name, shape=(3, 4, 5), chunks=(3, 3, 3),
                                         dtype=dtype, fill_value=fill)
            array.attrs["_ARRAY_DIMENSIONS"] = ["depth", "y", "x"]
            if full or name == "reason":
                array[:] = 0
        return group

    def test_cli_measured_zero_partial_empty_nonfinite(self):
        group = self.inputs()
        # Real zero at 0,0. A missing measurement can also have a nonzero payload.
        group["0"][0, 0, 1] = 100
        group["reason"][0, 0, 1] = 4
        group["reason"][:, 0, 2] = 1
        group["0"][2, 0, 3] = np.nan
        group["0"][2, 0, 4] = np.inf
        group["reason"][1, 3, 3] = 2 | 8
        group["reason"][2, 3, 4] = 16
        before = snapshot(self.src)
        result = subprocess.run(
            [sys.executable, "-I", "-B", SCRIPT, self.src, self.dest],
            capture_output=True, check=True, text=True, timeout=15,
        )
        self.assertEqual(snapshot(self.src), before)
        self.assertEqual(json.loads(result.stdout), {
            "shape_zyx": [3, 4, 5], "observed_samples": 52, "complete_profiles": 14,
            "partial_profiles": 5, "empty_profiles": 1, "unflagged_nonfinite": 2,
        })
        mask = zarr.open_array(str(self.dest), mode="r")
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.fill_value, 0)
        self.assertEqual(mask.chunks, (3, 3, 3))
        self.assertEqual(mask.attrs["_ARRAY_DIMENSIONS"], ["depth", "y", "x"])
        expected = np.ones((3, 4, 5), np.uint8)
        expected[0, 0, 1] = 0
        expected[:, 0, 2] = 0
        expected[2, 0, 3:5] = 0
        expected[1, 3, 3] = 0
        expected[2, 3, 4] = 0
        np.testing.assert_array_equal(mask[:], expected)

    def test_all_measured_zeros(self):
        self.inputs()
        self.assertEqual(export_validity(self.src, self.dest)["complete_profiles"], 20)
        self.assertTrue(zarr.open_array(str(self.dest), mode="r")[:].all())

    def test_never_overwrite(self):
        self.inputs()
        self.dest.mkdir()
        (self.dest / "keep").write_text("unchanged")
        alias = self.folder / "alias"
        alias.symlink_to(self.src)
        before = snapshot(self.folder)
        for path in (self.src, self.dest, self.dest / "keep", self.src / "0",
                     self.src / "new", alias / "new" / "mask"):
            with self.assertRaises((FileExistsError, ValueError)):
                export_validity(self.src, path)
        self.assertEqual(snapshot(self.folder), before)

    def test_reject_incomplete_extraction(self):
        self.inputs(full=False)
        with self.assertRaisesRegex(ValueError, "missing chunks"):
            export_validity(self.src, self.dest)
        self.assertFalse(self.dest.exists())

    def test_reject_swapped_axes(self):
        self.inputs()["reason"].attrs["_ARRAY_DIMENSIONS"] = ["y", "x", "depth"]
        with self.assertRaisesRegex(ValueError, "axis order"):
            export_validity(self.src, self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
