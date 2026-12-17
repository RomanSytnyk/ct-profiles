"""Offline regression tests. Run python -I -B tests/test_profiles.py from the package."""
import itertools
from pathlib import Path
import runpy
import unittest

import numpy as np


TOOL = Path(__file__).resolve().parents[1] / "tool"
profiles = runpy.run_path(str(TOOL / "profiles.py"))
features = runpy.run_path(str(TOOL / "features.py"))
Volume, sample = profiles["Volume"], profiles["sample"]
GEOMETRY, OUTSIDE, ABSENT, BAD_VALUE, MASKED_ZERO = 1, 2, 4, 8, 16


def explicit(a, chunk, holes, xyz, normals, offsets, zero_missing):
    """Scalar oracle. Never interpolate flag images or use a bounding box."""
    dims = (len(offsets),) + xyz.shape[:2]
    reasons = np.zeros(dims, np.uint8)
    result = np.full(dims, np.nan)
    weight = np.zeros(dims)
    need = {}
    for d, y, x in np.ndindex(*dims):
        p = np.asarray(xyz[y, x], float)
        n = np.asarray(normals[y, x], float)
        if not (np.isfinite(p).all() and np.isfinite(n).all() and np.any(n)):
            reasons[d, y, x] = GEOMETRY
            continue
        q = (p + float(offsets[d]) * n)[::-1]
        lower = np.floor(q).astype(int)
        delta = q - lower
        value = 0.0
        for changes in itertools.product((0, 1), repeat=3):
            coeff = [v if i else 1 - v for v, i in zip(delta, changes)]
            if min(coeff) == 0:
                continue
            index = lower + changes
            if np.any(index < 0) or np.any(index >= a.shape):
                reasons[d, y, x] |= OUTSIDE
                continue
            key = tuple(int(k) for k in index // chunk)
            if key in holes:
                reasons[d, y, x] |= ABSENT
                need.setdefault(key, set()).add((d, y, x))
                continue
            z = float(a[tuple(index)])
            if not np.isfinite(z):
                reasons[d, y, x] |= BAD_VALUE
            elif zero_missing and z == 0:
                reasons[d, y, x] |= MASKED_ZERO
            else:
                w = coeff[0] * coeff[1] * coeff[2]
                weight[d, y, x] += w
                value += z * w
        if not reasons[d, y, x]:
            result[d, y, x] = value

    rays = {k: {(y, x) for _, y, x in occ} for k, occ in need.items()}
    ledger = {}
    for k, s in rays.items():
        alone = sum(
            all(mark in (0, ABSENT) for mark in reasons[:, y, x])
            and not any((y, x) in rays[h] for h in rays if h != k)
            for y, x in s
        )
        ledger[k] = dict(samples=len(need[k]), profiles=len(s), alone=alone)
    return dict(ct=result, reason=reasons, support=weight, repair=ledger)


def vertical(p):
    normal = np.zeros_like(p, dtype=float)
    normal[..., 2] = 1
    return normal


class TestProfiles(unittest.TestCase):
    def compare(self, a, chunk, holes, xyz, normals, offsets, masked=False):
        expected = explicit(a, chunk, holes, xyz, normals, offsets, masked)
        for limit, cache in ((8, 0), (23, 0.001), (65536, 1)):
            vol = Volume.from_array(a, chunk, unavailable=holes,
                                    zero_missing=masked, cache_mib=cache)
            actual = sample(vol, xyz, normals, offsets, max_box=limit)
            self.assertLessEqual(vol.nbytes, vol.limit)
            np.testing.assert_array_equal(actual["reason"], expected["reason"])
            np.testing.assert_array_equal(np.isnan(actual["ct"]), expected["reason"] != 0)
            np.testing.assert_allclose(actual["ct"], expected["ct"], rtol=0,
                                       atol=2e-5, equal_nan=True)
            np.testing.assert_allclose(actual["support"], expected["support"],
                                       atol=1e-7, rtol=0)
            self.assertEqual(actual["repair"], expected["repair"])
        return actual

    def test_fragmented_and_mixed(self):
        rng = np.random.default_rng(20261217)
        a = rng.integers(1, 101, (9, 8, 11)).astype("f")
        a[1, 1, 1] = 0
        a[1, 2, 1] = np.nan
        a[1, 1, 2] = np.inf
        chunk = (2, 3, 3)
        holes = {(1, 0, 0), (1, 1, 0), (2, 1, 2), (3, 2, 1)}
        xyz = rng.uniform((-1, -1, -1), (11, 8, 9), (5, 6, 3))
        xyz[0] = [(1.5, 1.5, 1.5), (10, 7, 8), (0, 0, 0),
                  (-.25, 1, 1.5), (11, 7, 8), (8.5, 1, 1)]
        xyz[1, 0] = np.nan
        normals = rng.normal(size=xyz.shape)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        normals[1, 1] = 0
        normals[1, 2] = np.nan
        for masked in (False, True):
            r = self.compare(a, chunk, holes, xyz, normals, [-2, 0, .5, 2], masked)
            self.assertEqual(int(r["reason"][1, 0, 0]),
                             ABSENT | BAD_VALUE | (MASKED_ZERO if masked else 0))
            np.testing.assert_array_equal(r["reason"][:, 1, :3], GEOMETRY)
            self.assertEqual(r["support"][1, 0, 1], 1)
            self.assertEqual(r["reason"][1, 0, 4], OUTSIDE)

    def test_real_zero_exact_centres_and_17_levels(self):
        a = np.zeros((17, 1, 4), dtype=np.uint8)
        a[:, 0, 0] = np.arange(17)
        p = np.array([[[0, 0, 8], [1, 0, 8], [2, 0, 8], [3, 0, 8]]])
        chunk = (6, 1, 2)
        off = np.arange(-8, 9)
        r = self.compare(a, chunk, {(0, 0, 1)}, p, vertical(p), off)
        np.testing.assert_array_equal(r["ct"][:, 0, 0], np.arange(17))
        np.testing.assert_array_equal(r["ct"][:, 0, 1], 0)
        np.testing.assert_array_equal(r["reason"][:6, 0, 2:], ABSENT)
        r = self.compare(a, chunk, set(), p, vertical(p), off, True)
        np.testing.assert_array_equal(r["reason"][:, 0, 1:], MASKED_ZERO)

    def test_small_positive_weight(self):
        a = np.ones((3, 3, 3), dtype="f")
        p = np.array([[[1 + 2**-10]*3, [1, 1, 1]]])
        r = self.compare(a, (2, 2, 2), {(1, 1, 1)}, p, vertical(p), [0])
        np.testing.assert_array_equal(r["support"], 1.)
        np.testing.assert_array_equal(r["reason"], [[[ABSENT, 0]]])

    def test_fraction_below_ulp_near_origin(self):
        a = np.ones((1, 1, 2), dtype="f")
        p = np.array([[[2**-60, 0, 0], [0, 0, 0]]])
        self.compare(a, (1, 1, 1), {(0, 0, 1)}, p, vertical(p), [0])

    def test_ledger_by_actual_reloading(self):
        a = np.arange(7*3*4, dtype="f").reshape(7, 3, 4)
        p = np.array([[[0, 1, 2], [1, 1, 2], [1.5, 1, 2],
                       [2, 1, 2], [2, 1, 0], [3, 1, 5]]])
        holes = {(1, 0, 0), (1, 0, 1), (2, 0, 1)}
        def sample_with(missing):
            vol = Volume.from_array(a, chunks=(2, 3, 2), unavailable=missing)
            return sample(vol, p, vertical(p), [-1, 0, 1], max_box=8)
        r = sample_with(holes)
        missing_ray = (r["reason"] != 0).any(0)
        self.assertEqual(set(r["repair"]), holes)
        for k, record in r["repair"].items():
            rr = sample_with(holes - {k})
            added = missing_ray & (rr["reason"] == 0).all(0)
            self.assertEqual(record["alone"], int(added.sum()))
        self.assertGreater(sum(x["alone"] for x in r["repair"].values()), 0)

    def test_planar_mesh_and_holes(self):
        y, x = np.indices((8, 9), dtype=float)
        plane = np.stack((x, y, 3 + x + 2*y), -1)
        p, n = profiles["surface"](plane, (2, 2), (3, 4), (1, 1))
        yy, xx = np.indices((3, 4), dtype=float) + 2.5
        np.testing.assert_allclose(p, np.stack((xx, yy, 3 + xx + 2*yy), -1))
        np.testing.assert_allclose(n, np.broadcast_to(np.array([-1, -2, 1])/np.sqrt(6), p.shape))
        plane[2, 2] = -1
        p, n = profiles["surface"](plane, (2, 2), (3, 4), (1, 1))
        self.assertTrue(np.isnan(p[0, 0]).all() and np.isnan(n[0, 0]).all())
        self.assertTrue(np.isfinite(p[-1, -1]).all() and np.isfinite(n[-1, -1]).all())

    def test_reject_bad_inputs(self):
        a = np.ones((3, 3, 3))
        p = np.ones((2, 1, 3))
        vol = Volume.from_array(a)
        with self.assertRaises(ValueError):
            sample(vol, p, p, [0])
        with self.assertRaises(ValueError):
            sample(vol, p, vertical(p), [np.nan])
        with self.assertRaises(ValueError):
            Volume.from_array(a, chunks=(1, 1, 1), unavailable={(4, 0, 1)})
        with self.assertRaises(ValueError):
            Volume(a.shape, (2, 2, 2), lambda key: np.ones((2, 3))).get((0, 0, 0))


class TestFeatures(unittest.TestCase):
    def test_mask_and_normalization(self):
        x = np.arange(36, dtype="f").reshape(3, 3, 4)
        x[0, 1, 1] = np.nan
        x[1, 2, 1] = np.inf
        m = np.ones_like(x, bool)
        m[2, 0, 0] = False
        m[0, 0, 1] = False
        finite = m & np.isfinite(x)
        valid = finite.all(axis=0)
        copy = x.copy()
        for policy in ("depth", "ray"):
            y, ok = features["robust"](x, m, policy)
            keep = finite if policy == "depth" else np.broadcast_to(valid, x.shape)
            selected = x[keep].astype(float)
            z = np.clip(selected, *np.quantile(selected, [.01, .99]))
            z -= np.median(z)
            z /= 1.4826 * np.median(np.abs(z))
            np.testing.assert_allclose(y[keep], z, rtol=0, atol=2e-6)
            np.testing.assert_array_equal(y[~keep], 0)
            np.testing.assert_array_equal(ok, valid)
            modified = np.where(m, x, -1e20)
            np.testing.assert_array_equal(features["robust"](modified, m, policy)[0], y)
            def model(tile):
                np.testing.assert_array_equal(tile, y)
                self.assertTrue(np.isfinite(tile).all())
                return np.ones(tile.shape[1:], dtype="f")
            scores = features["predict"](x, m, model, policy)
            np.testing.assert_array_equal(np.isnan(scores), ~valid)
            np.testing.assert_array_equal(scores[valid], 1)
        np.testing.assert_array_equal(x, copy)

    def test_empty_flat_and_bad_model(self):
        x = np.ones((2, 3, 4), "f")
        ok = x > 0
        np.testing.assert_array_equal(features["robust"](x, ok)[0], 0)
        def fail(_):
            self.fail("model invoked without a complete profile")
        partial = ok.copy()
        partial[1] = False
        self.assertTrue(np.isnan(features["predict"](x, partial, fail)).all())
        for model in (lambda tile: tile, lambda tile: tile[0]*np.nan):
            with self.assertRaises(ValueError):
                features["predict"](x, ok, model)
        with self.assertRaises(ValueError):
            features["robust"](x, ok, "unknown")


if __name__ == "__main__":
    unittest.main(verbosity=2)

