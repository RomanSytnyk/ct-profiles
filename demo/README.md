# When should a missing chunk count as zero?

This small example uses a flat tifxyz surface and a synthetic 24 × 16 × 24 Zarr v2 array. Each of the 170 profiles crosses 17 voxel centers. Five blocks are absent. One represents a known region of zeros, and the other four are missing from the copy. One of the blocks on disk contains a measured zero.

Run the commands from the repository root with [the core dependencies](../requirements.txt) in a Python 3.11 environment. Use new output paths. The example runs on CPU without scans or weights.

## Run the automatic check

```sh
python -I -B demo/test_demo.py
```

The test creates a temporary volume, runs the CLI and checks every sample against the known plane. It then compares a refresh with a full extraction.

## Inspect the three storage policies

```sh
python -I -B demo/make_example.py example

python -I -B tool/render.py extract --ct example/scan.zarr --surface example/plane.tifxyz \
  --window 0 0 10 17 --tile 6 --storage mirror --out mirror.zarr

python -I -B tool/render.py extract --ct example/scan.zarr --surface example/plane.tifxyz \
  --window 0 0 10 17 --tile 6 --storage sparse --out sparse.zarr

python -I -B tool/render.py extract --ct example/scan.zarr --surface example/plane.tifxyz \
  --window 0 0 10 17 --tile 6 --storage inventory --missing example/missing.json --out inventory.zarr
```

| Mode | How the reader treats an absent block | Complete profiles | Samples accepted |
|---|---|---:|---:|
| mirror | All five absent blocks are unknown | 63 | 1,882 |
| sparse | The array fill value applies to all five | 170 | 2,890 |
| inventory | Only the four listed blocks are unknown | 87 | 2,002 |

For this example, the inventory gives the correct count. Sparse mode accepts fill values in the four unavailable blocks and overcounts by 83 profiles. Mirror mode excludes 24 profiles that cross the known block of zeros. The stored zero at CT index `[12,1,1]` is valid in all three modes. Leave `--zero-missing` off.

The surface lies at Z = 12. X and Y start at 1. Sampling offsets run from +8 through −8. Each output stores a depth-first intensity array named `0`. A zero can be a measurement or a placeholder. Use `reason == 0` to select measured samples.

## Prepare a reader tile

```sh
python -I -B tool/render.py features --profiles inventory.zarr --window 0 0 10 17 \
  --policy depth --out features.npz
```

The output archive contains normalized features, a per-depth mask, the complete-profile mask, offsets and settings. The depth policy keeps measured samples from partial profiles during normalization. Only complete profiles qualify for scoring. This step stops before model inference.

## Add two blocks and refresh

Look at `mirror.zarr/repair.csv`, `joint.csv` and `summary.json`. The two highest individual gains are 24 and 21. The planner finds a better pair. Its two blocks cover the same 8 × 7 patch at different depths. Each would complete zero profiles alone. Together they complete all 56. This calculation assumes equal retrieval cost and usable incoming voxels.

```sh
python -I -B tool/plan.py mirror.zarr
```

```sh
python -I -B demo/make_example.py example --add-pair

python -I -B tool/render.py extract --ct example/scan.zarr --surface example/plane.tifxyz \
  --window 0 0 10 17 --tile 6 --storage mirror --refresh mirror.zarr --out updated.zarr

python -I -B tool/render.py extract --ct example/scan.zarr --surface example/plane.tifxyz \
  --window 0 0 10 17 --tile 6 --storage inventory --missing example/after.json --out inventory_after.zarr
```

The generator adds `0.0.1` and `1.0.1` to the original synthetic scan. It refuses to overwrite either object. In mirror mode the refresh reuses two tiles and recomputes four, bringing the count to 119. A fresh extraction with the updated inventory gives 143. Both counts rose by 56. Only an append-only mirror supports refresh, and it must retain the original path and sampling settings.

[Generator](make_example.py) · [Automatic check](test_demo.py) · [CLI](../tool/render.py)
