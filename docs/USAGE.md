# From a CT scan to a masked prediction

Run the examples from the [repository root](../README.md) after installing the core dependencies. The Python sampler is the default. For the native examples, run `python -I -B tool/build_native.py` first. The loader checks the source and library against a local build record. Rebuild when you change machines. This check catches stale builds. Load only libraries you trust.

## Extract a window

Point the command at a single resolution level in your Zarr array. The surface must use the same voxel indices and origin. This example assumes that missing chunks are gaps in a local copy.

```sh
python -I -B tool/render.py extract \
  --ct scan.zarr/0 --surface scroll.tifxyz \
  --engine native --tile 128 --storage mirror --window 1872 2736 768 768 \
  --reader-layers 28 --pitch-um 9.366 --out first.zarr
```

Omit `--engine native` to use Python. Pass the top left row and column, then the height and width in surface pixels. Choose a new output path. The program writes temporary files alongside it.

| Policy | Meaning of a missing storage key |
|---|---|
| `mirror` | The local copy lacks this block. Treat it as unknown even if the array declares a fill value. |
| `sparse` | An absent key has the declared Zarr fill value. Use this mode for dense local NPY arrays too, with NaN for unknown voxels. |
| `inventory --missing gaps.json` | Each entry in the JSON list names an unavailable block by its zero-based Z, Y, X chunk indices. Other absent keys use the declared fill. |

A stored zero normally counts as a measurement. Set `--zero-missing` only if zero denotes missing data in your volume. Extraction stops on decoder errors or unexpected chunk shapes, but these checks can miss corruption. Finish copying the blocks and verify any available hashes before you start. Keep the source unchanged until the command finishes.

* **CT layout.** Use a local three-dimensional numeric Zarr v2 array in Z,Y,X order, or a numeric NPY with the same axes. For an OME-Zarr v2 group, select a single level. The tool does not read multiscale transformations or rescale physical coordinates. It assumes isotropic CT voxels. Zarr v3, remote stores, pyramidal fallback and 4D time series are unsupported.
* **Geometry.** Supply a directory containing x.tif, y.tif, z.tif and meta.json with an isotropic two-element scale. Negative coordinates and non-finite nodes are invalid. An optional mask.tif must match the node grid or be an integer multiple along each axis. A masked subpixel excludes the node. Alternatively, supply a numeric NPZ containing xyz and normal of shape H,W,3 in X,Y,Z order. Use unit normals in voxel coordinates. Mark invalid nodes with NaN. Only use trusted local inputs.
* **Sampling.** Canvas pixel centres map to (index + 0.5) × scale. Bilinear positions and centred tangents at ±1 stored node determine the direction du × dv. Near the outer edge, the tangent centre is clamped to [1, dimension−3]. Positions past the last node are rejected. Normals and signs must match the source scan. Default offsets run from +8 to −8 inclusive. For the 28- and 31-layer conventions tested here, `--reader-layers 28` selects +7.5 through −8.5 and `--reader-layers 31` selects +8 through −8. Override using `--offsets` or `--flip` when warranted by calibration.
* **Resource bounds.** Output tiles default to 64 × 64. Use `--cache-mib` to adjust the decoded chunk cache. It limits that cache alone. The full surface grid, manifest, current tile, selected chunks and temporary interpolation buffers also consume memory. The native path keeps input blocks alive during a tile even if the LRU evicts them. Tiles spanning over 256 blocks or 64 Mi voxels of block storage use the reference sampler. For float32, 64 Mi voxels alone take 256 MiB. Lower the tile size on folded or discontinuous surfaces. Each refresh writes a separate output directory.

## Interpret the result

The result is a local Zarr v2 group. Its surface coordinates start at the requested window origin. Some viewers require additional OME metadata.

| Path | Contents |
|---|---|
| `0` | CT intensities in a float32 array with axes D, H, W. Read `reason` alongside it because the program writes a zero for unavailable entries. |
| `reason` | A uint8 array with the same shape. Zero marks an observed sample. Additive flags are 1 for missing geometry, 2 for a point outside the grid, 4 for an unavailable block, 8 for non-finite input and 16 for a zero explicitly treated as missing. Several flags may apply. |
| `support` | Fraction of the trilinear weight with usable inputs. Rounded weights can equal 1 near a missing voxel. Use the exact reason bits for validity. |
| `complete` | H,W binary mask requiring every depth to be observed. |
| `repair.csv` | For each Z, Y, X chunk, the number of profiles it can complete on its own and the number of profiles and samples it affects in this window. |
| `joint.csv` | Counts of additional profiles requiring exactly two named chunks together. |
| `summary.json` | Geometry, offsets, counts, cache statistics and best equal-cost pair. |
| `index.json` | Mirror-only dependency index and tile hashes. Retain with the result for refresh. |

To score a pair, add the two individual gains and the number of profiles that need exactly those two blocks. In the [synthetic example](../demo/README.md), each individual gain is zero and 56 profiles need both blocks. The planner need only compare the two largest individual gains with pairs that have a positive joint count.

The estimate assumes that the returning voxels are usable and that each block costs the same to retrieve. It does not optimize a budget for more than two blocks or for blocks with different costs. The command never downloads data.

## Choose blocks to retrieve

```sh
python -I -B tool/plan.py first.zarr
python -I -B tool/plan.py first.zarr --available retrievable.json
```

The first command considers every missing block. To limit the choice, list the Z, Y, X chunk indices you can retrieve in `retrievable.json`, for example `[[113,27,31],[114,27,30]]`. The second command ranks that subset while accounting for other gaps. Both `one_gain` and `alone_plus_joint` count additional complete profiles. A zero gain can still mean that individual depths become available. With fewer than two relevant keys, `best_pair` is null.

## Read a window in Python

Use the per-depth flags to mask the placeholders before you calculate the complete-profile mask.

```python
import numpy as np
import zarr

g = zarr.open_group("first.zarr", mode="r")
sl = np.s_[:, :128, :128]
ct = np.where(g["reason"][sl] == 0, g["0"][sl], np.nan)
usable = np.isfinite(ct).all(axis=0)
y0, x0, _, _ = g.attrs["window_yxhw"]
# Output (d, i, j) uses the surface pixel (y0 + i, x0 + j)
# at the signed distance g.attrs["offsets"][d] in voxel units.
```

## Refresh an append-only mirror

Once you have copied the new blocks, repeat the extraction with the same settings and a new destination.

```sh
python -I -B tool/render.py extract \
  --ct scan.zarr/0 --surface scroll.tifxyz \
  --engine native --tile 128 --storage mirror --window 1872 2736 768 768 \
  --reader-layers 28 --pitch-um 9.366 \
  --refresh first.zarr --out updated.zarr
```

Refresh works only with a trusted, append-only local mirror. Keep the same engine, build and source paths. Start a fresh extraction if the cache comes from an older version or if an existing block might have changed.

The program checks the digest of each tile it reuses and hashes the geometry files and Zarr metadata. For previously read CT chunks it checks the file size and modification time at the original path. It cannot detect an edit that preserves both. Rerun downstream inference after updating the CT.

## Optional Reader-v3 adapter

Follow the [integration walkthrough](../integration/README.md) to check a synthetic tile with a trusted local Villa checkout and matching weights. The unmodified dataset reader can consume a complete 17-layer tile. If any inputs are missing, use the supplied mask-aware path. A standard reader of the intensity array alone cannot distinguish placeholders from measured zeros.

```sh
python -I -B tool/render.py features --profiles updated.zarr \
  --window 0 0 384 384 --policy depth --out tile.npz
python -I -B tool/score.py --tile tile.npz --out score.npz \
  --villa /path/to/verified/villa --weights /path/to/reader-v3.pth
```

Feature coordinates are relative to the extracted window. The `depth` policy retains observed depths in partial profiles as context. The `ray` policy excludes those profiles entirely. Both estimate location and scale from the retained values and set excluded features to zero after normalization. The scoring adapter returns NaN for incomplete profiles.

Use one tile at a time with 17 layers. Each side must be a multiple of 32 between 64 and 384. Reader V3 normally uses 384. Tests with actual missing chunks gave mixed results for this optional preprocessing. Check it on your target volume.

For local CPU inference the adapter verifies [Villa 47a9c37](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0) and [Reader-v3 aee1d64](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) by SHA-256. It expects exactly the tested Python source subsets under ink-detection/koine_machines and vesuvius/src. Additional or changed source files can fail the check. Run it in an isolated process with the trusted pinned dependencies. For another compatible network use the callable interface in [features.py](../tool/features.py).
