"""Measure the local vc_reader Points sampler. All CLI paths are local."""
import ctypes as C
import json
import os
from pathlib import Path
import sys
import time
import numpy as np


def load(path):
    a = np.load(path, allow_pickle=False)
    if a.dtype.kind not in "iuf":
        raise TypeError(f"real coordinates expected in {path}")
    return np.ascontiguousarray(a, dtype=np.float32)


def main(args):
    if len(args) not in (6, 7):
        raise SystemExit("use reader.py array_dir xyz.npy normal.npy offsets.npy out.npy report.json [repeats]")
    src, xyzpath, npath, dpath, out, report = map(Path, args[:6])
    src = src.resolve(strict=True)
    metadata = json.loads((src / ".zarray").read_bytes())
    if metadata["zarr_format"] != 2 or len(metadata["shape"]) != 3:
        raise ValueError("need a local ZYX Zarr v2 array")
    repeats = int(args[6]) if len(args) == 7 else 1
    mib = int(os.environ.get("VCR_CACHE_MIB", "64"))
    if not (1 <= repeats <= 100 and 1 <= mib <= 4096):
        raise ValueError("bound repeats to 1..100 and VCR_CACHE_MIB to 1..4096")
    paths = [out, Path(str(out)+".inside.npy"), Path(str(out)+".level.npy"), report]
    if len({p.resolve() for p in paths}) < len(paths) or any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("use fresh distinct output paths")
    if any(p.resolve().is_relative_to(src) for p in paths):
        raise ValueError("write outside the input Zarr array")
    xyz, normal, offsets = map(load, (xyzpath, npath, dpath))
    if (xyz.ndim != 3 or normal.shape != xyz.shape or xyz.shape[2] != 3 or
            offsets.ndim != 1 or not np.isfinite(offsets).all()):
        raise ValueError("need H,W,3 XYZ positions and normals, D finite offsets")
    h, w, _ = xyz.shape
    d = offsets.size
    if min(h, w, d) < 1 or h*w*d > 2**27:
        raise ValueError("empty or oversized benchmark")
    valid = (np.isfinite(xyz).all(axis=2) & np.isfinite(normal).all(axis=2)).astype(np.uint8)
    values = np.empty((d, h, w), np.float32)
    inside = np.empty((h, w), np.uint8)
    level = np.empty((h, w), np.int8)
    times = np.empty(repeats, np.float64)
    opened = C.c_double()
    error = C.create_string_buffer(1024)
    call = C.CDLL(str(Path(os.environ["CT_ADAPTER"]).resolve(strict=True))).vcr_measure
    P, I = C.c_void_p, C.c_int
    call.argtypes = [C.c_char_p, P, P, P, I, I, P, I, I, I, P, P, P, P, P, P, I]
    call.restype = I
    t0 = time.monotonic()
    status = call(os.fsencode(src), xyz.ctypes.data, normal.ctypes.data, valid.ctypes.data,
                  h, w, offsets.ctypes.data, d, repeats, mib, values.ctypes.data, inside.ctypes.data,
                  level.ctypes.data, C.byref(opened), times.ctypes.data, error, len(error))
    total = time.monotonic()-t0
    if status:
        raise RuntimeError(error.value.decode(errors="replace"))
    data = dict(backend="vc_reader vcr::grid::sample(Points,Request) CPU",
                threads=1, extra_workers=0, caller_thread_only=True, cache_mib=mib, cache_shards=1, order=1, report_inside=True, read_mode="mmap",
                shape=list(values.shape), coordinate_dtype="float32", offsets=offsets.tolist(),
                valid_pixels=int(valid.sum()), inside_pixels=int(inside.sum()), array_shape=metadata["shape"],
                chunks=metadata["chunks"], seconds=times.tolist(), open_seconds=opened.value,
                native_total_seconds=total, bit_identical_repeats=True if repeats > 1 else None)
    for path, a in zip(paths, (values, inside, level)):
        with path.open("xb") as f:
            np.save(f, a, allow_pickle=False)
    with report.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])


