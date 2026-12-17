"""Create a tiny, entirely synthetic local Zarr v2 array and a planar tifxyz."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import tifffile
import zarr


PAIR = ((0, 0, 1), (1, 0, 1))
OTHER = ((1, 1, 0), (1, 1, 2))
FILL = (2, 1, 1)
CHUNKS = (8, 8, 8)
SHAPE = (24, 16, 24)
TAG = "synthetic-ct-profiles-v1"


def voxels():
    z, y, x = np.indices(SHAPE)
    a = (5 + 2*z + 3*y + x).astype(np.uint8)
    a[12, 1, 1] = 0  # A measured zero in a present block.
    a[region(FILL)] = 0  # This entire block is a known sparse fill.
    return a


def region(key):
    return tuple(slice(i*c, (i+1)*c) for i, c in zip(key, CHUNKS))


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def make(root):
    root.mkdir(parents=True, exist_ok=False)
    ct = zarr.open_array(str(root / "scan.zarr"), mode="w-", shape=SHAPE,
                         chunks=CHUNKS, dtype="u1", fill_value=0,
                         compressor=None, dimension_separator=".", order="C")
    ct.attrs.update({"example": TAG, "_ARRAY_DIMENSIONS": ["z", "y", "x"]})
    a = voxels()
    for key in product(range(3), range(2), range(3)):
        if key not in PAIR + OTHER + (FILL,):
            ct[region(key)] = a[region(key)]
    save_json(root / "missing.json", PAIR + OTHER)
    save_json(root / "after.json", OTHER)

    surface = root / "plane.tifxyz"
    surface.mkdir()
    y, x = np.indices((12, 19), dtype="f")
    # Pixel centres are half a mesh step beyond the stored nodes.
    for name, grid in (("x", x+.5), ("y", y+.5), ("z", np.full_like(x, 12))):
        tifffile.imwrite(surface / (name + ".tif"), grid, photometric="minisblack")
    save_json(surface / "meta.json",
              {"type": "seg", "format": "tifxyz", "scale": [1.0, 1.0], "uuid": TAG})
    print("Created synthetic scan.zarr, plane.tifxyz and two inventories in", root)


def add_pair(root):
    """Supply only the two withheld chunks. Do not write to existing keys."""
    path = root / "scan.zarr"
    if root.is_symlink() or path.is_symlink():
        raise ValueError("use the original example directory")
    ct = zarr.open_array(str(path), mode="r")
    if (ct.attrs.get("example") != TAG or ct.shape != SHAPE or ct.chunks != CHUNKS
            or ct.dtype != np.uint8 or ct.compressor is not None or ct.filters
            or ct.order != "C" or ct.fill_value != 0
            or any(ct._chunk_key(k) != ".".join(map(str, k)) for k in PAIR)):
        raise ValueError("only the unmodified synthetic v2 layout is supported")
    targets = [path / ct._chunk_key(k) for k in PAIR]
    if any(p.exists() or p.is_symlink() for p in targets):
        raise FileExistsError("a requested object already exists")
    a = voxels()
    for key, target in zip(PAIR, targets):
        # The example uses full, uncompressed uint8 chunks in C order.
        with target.open("xb") as f:
            f.write(a[region(key)].tobytes(order="C"))
    print("Added 0.0.1 and 1.0.1. For inventory mode use after.json.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--add-pair", action="store_true",
                     help="Add the two withheld blocks to an existing synthetic example")
    args = cli.parse_args()
    (add_pair if args.add_pair else make)(args.folder)

