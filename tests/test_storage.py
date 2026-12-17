"""Tiny storage and support regression cases. No Zarr or data files required."""
from pathlib import Path
import runpy
import unittest

import numpy as np


api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tool" / "profiles.py"))
Volume, sample = api["Volume"], api["sample"]


class Array:
    """A missing chunk returns its fill value to ordinary array indexing."""

    shape = (1, 1, 5)
    chunks = (1, 1, 2)
    chunk_store = {"0.0.0", "0.0.2"}

    @staticmethod
    def _chunk_key(k):
        return ".".join(map(str, k))

    def __getitem__(self, selection):
        return np.array([[[0, 7, 0, 0, 3]]], dtype=np.uint8)[selection]


class TestStorage(unittest.TestCase):
    def test_fill_value_vs_missing_object(self):
        points = np.zeros((1, 6, 3))
        points[..., 0] = [0, 1, 1.5, 2, 4, 4.5]
        n = np.zeros_like(points)
        n[..., 2] = 1
        a = Array()
        full = sample(Volume.from_array(a), points, n, [0])
        mirror = sample(Volume.from_array(a, mirror=True), points, n, [0])
        np.testing.assert_array_equal(full["reason"], [[[0, 0, 0, 0, 0, 2]]])
        np.testing.assert_allclose(full["ct"], [[[0, 7, 3.5, 0, 3, np.nan]]])
        np.testing.assert_array_equal(mirror["reason"], [[[0, 0, 4, 4, 0, 2]]])
        np.testing.assert_allclose(mirror["ct"], [[[0, 7, np.nan, np.nan, 3, np.nan]]])
        np.testing.assert_array_equal(mirror["support"], [[[1, 1, .5, 0, 1, .5]]])
        self.assertEqual(mirror["repair"], {(0, 0, 1): dict(samples=2, profiles=2, alone=2)})
        with self.assertRaises(ValueError):
            Volume.from_array(a, chunks=(1, 1, 1), mirror=True)

    def test_tiny_fraction_mixed_reasons(self):
        v = np.ones((2, 2, 2), dtype="f")
        v[0, 0, 1] = 0
        v[0, 1, 0] = np.nan
        v[0, 1, 1] = np.inf
        vol = Volume.from_array(v, (1, 1, 1), unavailable={(1, 1, 1)}, zero_missing=True)
        a = 2.**-60
        p = np.array([[[a, a, a], [0, 0, 0], [-a, 0, 0], [-.5, .5, 0]]])
        n = np.zeros_like(p)
        n[..., 2] = 1
        y = sample(vol, p, n, [0])
        np.testing.assert_array_equal(y["reason"], [[[4|8|16, 0, 2, 2|8]]])
        np.testing.assert_array_equal(y["support"], [[[1, 1, 1, .25]]])
        self.assertEqual(y["repair"], {(1, 1, 1): dict(samples=1, profiles=1, alone=0)})


if __name__ == "__main__":
    unittest.main(verbosity=2)

