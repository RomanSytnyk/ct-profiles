"""Run the 2-D and depth-mask comparison with the same Reader V3 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import tifffile

WEIGHTS = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"


def compare(villa, checkpoint, inputs, output):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Expected the pinned Reader V3 weights")
    src = (villa / "vesuvius/src").resolve(strict=True)
    sys.path.insert(0, str(src))
    import torch
    from vesuvius.ink_detection.inference import infer
    if not Path(infer.__file__).resolve().is_relative_to(src):
        raise ImportError("A different Villa installation was imported")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    mask = inputs / "gap.tif"
    complete = tifffile.imread(mask) != 0
    report = {"complete": int(complete.sum())}
    for mode in ("stock", "masked"):
        images = []
        for view in ("gap", "partial"):
            path = output / f"{mode}_{view}.tif"
            args = [
                inputs / view / "0", checkpoint, path, "--device", "cpu",
                "--no-compile", "--batch-size", 1, "--num-workers", 0,
                "--loader-threads", 0, "--direction", "forward",
                "--overlap", "0.5", "--blend-mode", "hann",
            ]
            if mode == "masked":
                support = path.with_suffix(".valid.tif")
                args.extend(["--validity-zarr", inputs / "gap.valid", "--coverage-tiff", support])
            else:
                args.extend(["--mask-path", mask])
            if infer.main(list(map(str, args))) != 0:
                raise RuntimeError(f"Inference failed for {path.name}")
            if mode == "masked":
                np.testing.assert_array_equal(tifffile.imread(support) != 0, complete)
            image = tifffile.imread(path)
            if image[~complete].any():
                raise ValueError("A pixel without complete support has a nonzero score")
            images.append(image)
        report[mode] = int(np.count_nonzero((images[0] != images[1]) & complete))
    (output / "changed.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["masked"]:
        raise ValueError("The mask did not suppress the effect of partial values")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("villa", type=Path, help="Local trusted Villa checkout with the patch")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inputs", type=Path, help="Directory produced by prepare.py")
    parser.add_argument("output", type=Path, help="New directory for TIFFs and counts")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
