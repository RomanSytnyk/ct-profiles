"""Run a local CPU check of the CT Profiles to Villa Reader-v3 handoff."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLOSC_NTHREADS"):
    os.environ[variable] = "1"
for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[variable] = "1"

import numpy as np
import zarr
from numcodecs import blosc

blosc.set_nthreads(1)
TOOL = Path(__file__).resolve().parents[1] / "tool"
SCORE = runpy.run_path(str(TOOL / "score.py"))
SIDE = 384


def command(tool, *args):
    """Call a public CLI in a clean Python interpreter, without installing anything."""
    return subprocess.run([sys.executable, "-I", "-B", str(TOOL / tool), *map(str, args)],
                          check=True, stdout=subprocess.PIPE, text=True, timeout=180).stdout


def compare(profiles, villa, weights, backend, policy="depth"):
    """Read the top-left 384² region of a trusted local CT Profiles output."""
    from koine_machines.inference import infer

    forward, normalize = backend
    group = zarr.open_group(str(profiles.resolve(strict=True)), mode="r")
    d, height, width = group["0"].shape
    if d != 17 or min(height, width) < SIDE:
        raise ValueError("need a 17-layer group of at least 384 by 384")
    sl = np.s_[:, :SIDE, :SIDE]
    observed = group["reason"][sl] == 0
    complete = observed.all(0)
    if not complete.any():
        raise ValueError("select a test region containing some complete profiles")
    np.testing.assert_array_equal(group["complete"][:SIDE, :SIDE], complete)
    reader = infer.OmeZarrPatchReader(
        input_path=str(profiles.resolve()), resolution="0", depth_axis_first=True,
        height=height, width=width, layer_indices=np.arange(17), preprocessing="tifxyz_robust")
    raw = np.moveaxis(reader.read(0, 0, SIDE, SIDE), -1, 0)
    np.testing.assert_array_equal(raw, group["0"][sl])
    context = observed if policy == "depth" else np.broadcast_to(complete, observed.shape)
    if complete.all():
        # Villa's dataset can read a complete CT Profiles Zarr group directly.
        dataset = infer.OmeZarrBlockDataset(
            reader=reader, blocks=[infer.Block(0, 0, SIDE, SIDE)],
            patch_size=SIDE, preprocessing="tifxyz_robust")
        image, _ = dataset[0]
        expected = image[0].cpu().numpy()
        reference = "OmeZarrBlockDataset"
    else:
        # The stock dataset does not honor the extra 'reason' array.
        expected = normalize(raw.copy(), mask=context.copy(), use_mask=True)
        expected[~context] = 0
        reference = "normalize_robust + explicit mask"

    with tempfile.TemporaryDirectory() as work:
        tile, score = Path(work) / "tile.npz", Path(work) / "score.npz"
        command("render.py", "features", "--profiles", profiles, "--window", 0, 0,
                SIDE, SIDE, "--policy", policy, "--out", tile)
        with np.load(tile, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["observed"], observed)
            np.testing.assert_array_equal(data["complete"], complete)
            np.testing.assert_array_equal(data["features"][~context], 0)
            np.testing.assert_allclose(data["features"], expected, atol=1e-5, rtol=0)
            feature_error = float(np.max(np.abs(data["features"] - expected)))
        # Use another process to exercise the exact CLI, including weights validation.
        command("score.py", "--tile", tile, "--out", score, "--villa", villa, "--weights", weights)
        with np.load(score, allow_pickle=False) as result:
            np.testing.assert_array_equal(result["window_yxhw"], [0, 0, SIDE, SIDE])
            np.testing.assert_array_equal(result["offsets"], group.attrs["offsets"])
            np.testing.assert_array_equal(result["complete"], complete)
            np.testing.assert_array_equal(result["policy"], policy)
            np.testing.assert_array_equal(result["weights_sha256"], SCORE["MODEL_SHA"])
            probabilities = result["probability"]
        np.testing.assert_array_equal(np.isnan(probabilities), ~complete)
        p = probabilities[complete]
        if not ((p >= 0) & (p <= 1)).all():
            raise ArithmeticError("invalid probability")
        direct = forward(expected.copy())[complete]
        np.testing.assert_allclose(p, direct, atol=1e-6, rtol=0)
        return dict(policy=policy, reference=reference,
                    complete=int(complete.sum()), abstained=int((~complete).sum()),
                    observed=int(observed.sum()), partial=int((observed.any(0) & ~complete).sum()),
                    max_feature_error=feature_error, max_probability_error=float(np.max(np.abs(p - direct))))


def synthetic(villa, weights, backend, engine):
    """Remove eight depths under one 128² square, then restore and refresh."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        scan, surface = root / "ct.zarr", root / "plane.npz"
        arr = zarr.open_array(str(scan), mode="w-", shape=(17, SIDE, SIDE),
                              chunks=(9, 128, 128), dtype="u1", fill_value=0, compressor=None)
        rng = np.random.default_rng(77)
        volume = rng.integers(1, 256, size=arr.shape, dtype=np.uint8)
        volume[:, 0, 0] = 0
        arr[:] = volume
        y, x = np.indices((SIDE, SIDE), dtype=np.float64)
        points = np.stack((x, y, np.full_like(x, 8)), -1)
        normal = np.zeros_like(points)
        normal[..., 2] = 1
        np.savez(surface, xyz=points, normal=normal)
        key = scan / arr._chunk_key((1, 1, 1))
        key.rename(root / "held")
        base = ("extract", "--ct", scan, "--surface", surface, "--storage", "mirror", "--tile", 128,
                "--engine", engine, "--window", 0, 0, SIDE, SIDE, "--reader-layers", 17)
        old, fresh = root / "partial.zarr", root / "updated.zarr"
        command("render.py", *base, "--out", old)
        (root / "held").rename(key)
        command("render.py", *base, "--refresh", old, "--out", fresh)
        expected = np.zeros(arr.shape, np.uint8)
        expected[:8, 128:256, 128:256] = 4
        before = zarr.open_group(str(old), mode="r")
        after = zarr.open_group(str(fresh), mode="r")
        np.testing.assert_array_equal(before["reason"][:], expected)
        np.testing.assert_array_equal(before["0"][:], np.where(expected, 0, volume[::-1]))
        np.testing.assert_array_equal(after["reason"][:], 0)
        np.testing.assert_array_equal(after["0"][:], volume[::-1])
        result = [compare(old, villa, weights, backend, policy) for policy in ("depth", "ray")]
        result.append(compare(fresh, villa, weights, backend))
        np.testing.assert_array_equal([r["complete"] for r in result], [131072, 131072, 147456])
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--villa", type=Path, required=True, help="Trusted local pinned Villa tree")
    parser.add_argument("--weights", type=Path, required=True, help="Verified local Reader-v3 checkpoint")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--engine", choices=("native", "python"), default="native",
                       help="Engine for the synthetic example")
    group.add_argument("--profiles", type=Path, help="Existing local output instead of the synthetic test")
    args = parser.parse_args()
    backend = SCORE["backend"](args.villa, args.weights)
    if args.profiles is not None:
        checks = [compare(args.profiles, args.villa, args.weights, backend)]
    else:
        checks = synthetic(args.villa, args.weights, backend, args.engine)
    print(json.dumps({"checks": checks, "status": "PASS"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
