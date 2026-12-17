#!/usr/bin/env python3
"""Write a per-depth Zarr v2 validity mask from a local CT Profiles extraction."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import zarr


def _inputs(source):
    if not (source / ".zgroup").is_file():
        raise ValueError("expected a local CT Profiles Zarr v2 group")
    group = zarr.open_group(str(source), mode="r")
    if group.attrs.get("schema") != "ct-profiles/1":
        raise ValueError("expected ct-profiles/1")
    ct, reason = group["0"], group["reason"]
    if ct.ndim != 3 or min(ct.shape) < 1 or ct.shape != reason.shape:
        raise ValueError("expected matching nonempty depth, y, x arrays")
    if ct.dtype != np.float32 or reason.dtype != np.uint8:
        raise ValueError("expected float32 intensities and uint8 reason bits")
    for array in (ct, reason):
        if array.attrs.get("_ARRAY_DIMENSIONS") != ["depth", "y", "x"]:
            raise ValueError("expected depth, y, x axis order")
        # CT Profiles writes every output chunk, including all-zero tiles.
        # A hole in the extraction would otherwise look like a measured zero.
        if array.nchunks_initialized != array.nchunks:
            raise ValueError(f"{array.name} has missing chunks, repeat the extraction")
    return ct, reason


def export_validity(profiles, output):
    """Keep the original intensities and write a separate 0/1 array."""
    source = Path(profiles).resolve(strict=True)
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest = dest.resolve()
    if any(p.exists() and p.samefile(source) for p in dest.parents):
        raise ValueError("choose a destination outside the source group")

    ct, reason = _inputs(source)
    depth, height, width = ct.shape
    _, rows, cols = ct.chunks
    observed = complete = empty = nonfinite = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".validity-") as tmp:
        stage = Path(tmp) / "mask"
        mask = zarr.open_array(
            str(stage), mode="w-", shape=ct.shape, chunks=ct.chunks,
            dtype="u1", fill_value=0, zarr_version=2,
        )
        mask.attrs["_ARRAY_DIMENSIONS"] = ["depth", "y", "x"]
        for y in range(0, height, rows):
            for x in range(0, width, cols):
                tile = np.s_[:, y:y + rows, x:x + cols]
                measured = reason[tile] == 0
                finite = np.isfinite(ct[tile])
                valid = measured & finite
                mask[tile] = valid.astype("u1")
                observed += int(valid.sum())
                complete += int(valid.all(axis=0).sum())
                empty += int((~valid.any(axis=0)).sum())
                nonfinite += int((measured & ~finite).sum())
        stats = dict(
            shape_zyx=[depth, height, width], observed_samples=observed,
            complete_profiles=complete, partial_profiles=height * width - complete - empty,
            empty_profiles=empty, unflagged_nonfinite=nonfinite,
        )
        # POSIX rename can replace an empty directory. Reserve the name first.
        if os.name == "posix":
            dest.mkdir()
        stage.rename(dest)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path, help="CT Profiles group containing 0 and reason")
    parser.add_argument("output", type=Path, help="new path for --validity-zarr")
    args = parser.parse_args()
    print(json.dumps(export_validity(args.profiles, args.output), indent=2))


if __name__ == "__main__":
    main()
