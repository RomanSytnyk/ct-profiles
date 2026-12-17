# Run Villa Reader V3 on a CT Profiles window

This adapter targets Villa 47a9c37. For flat inference with the optional mask in the Villa fork, use the [depth mask exporter](flat/README.md).

Villa’s `OmeZarrPatchReader` can read array `0` in the local Zarr v2 output as 17 float32 layers in depth, Y, X order. If a profile is incomplete, the standard dataset includes placeholder zeros in normalization. The adapter below reads the availability mask as well.

[CPU check](check_reader.py) · [Scoring adapter](../tool/score.py) · [Feature normalization](../tool/features.py) · [Data credit](../docs/DATA_EN.md)

To [repeat the two scroll tests](REPLAY.md), run one command per scroll. Coverage checks work without Villa. Supply the pinned model to check the scores too.

## Local prerequisites

Install the [core dependencies](../requirements.txt) and the packages needed by the pinned Villa inference code in a trusted, isolated environment. The check expects two local paths.

* `VILLA` points to the root of [Villa 47a9c37](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0). The adapter verifies the Python files in `ink-detection/koine_machines` and `vesuvius/src`. The tested tree contained 453 Python files. Extra files with a .py extension in either directory can invalidate the digest.
* `WEIGHTS` points to `reader-v3.pth` from [domenicor046/reader-v3 aee1d64](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46). The expected SHA-256 is `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`. The loader uses `weights_only=True` and CPU memory.

Run the commands from the repository root with your own paths. The test uses only local resources. Supply the source tree, scans and weights separately.

```sh
VILLA=/path/to/villa
WEIGHTS=/path/to/reader-v3.pth
python -I -B tool/build_native.py
python -I -B integration/check_reader.py --villa "$VILLA" --weights "$WEIGHTS"
```

The test creates a temporary 384 × 384 plane with 17 known depth layers, including a stored zero. It removes eight depths under a 128 × 128 square and checks both policies for partial profiles. At this point 131,072 profiles should be complete and 16,384 should have no score. After the test returns the block and refreshes the output, all 147,456 profiles should have scores.

Look for a JSON report with status `PASS` after the Villa diagnostics. To try the reference sampler, omit the build step and add `--engine python` to the check.

## Check a real input

To check an existing group, add `--profiles /path/to/profiles.zarr` to the command. The script reads the top left 384 × 384 tile without changing the group. That tile must have 17 layers and at least one complete profile.

To reproduce the restored PHerc1447 example, use the original local level-0 volume and matching tifxyz named in [the field manifest](../benchmark/fields.json). See [staging requirements](../benchmark/README.md). Use fresh output directories.

```sh
python -I -B benchmark/stage.py 768_w060 \
  --source /path/to/scan.zarr/0 --out subset.zarr/0
python -I -B tool/render.py extract --ct subset.zarr/0 --storage mirror \
  --surface /path/to/w060.tifxyz --reader-layers 31 --window 1424 3424 384 384 \
  --engine native --tile 128 --out profiles.zarr
python -I -B integration/check_reader.py --profiles profiles.zarr \
  --villa "$VILLA" --weights "$WEIGHTS"
```

## Save a masked prediction

The check removes its temporary files. Use the two commands below to keep the features and probability map. Coordinates are relative to the extracted window.

```sh
python -I -B tool/render.py features --profiles profiles.zarr \
  --window 0 0 384 384 --policy depth --out tile.npz
python -I -B tool/score.py --tile tile.npz --out score.npz \
  --villa "$VILLA" --weights "$WEIGHTS"
```

The `depth` policy retains observed depths in partial profiles as context. The `ray` policy excludes those profiles entirely. Both set excluded features to zero after normalization. The output `probability` is finite only where `complete` is true. Preserve this mask in later processing. Regenerate features and predictions after a refresh because both the normalization and the surrounding context can change.

## What was verified

I ran the native sampler and `render.py features` on one CPU thread on macOS ARM64, then ran `score.py` in a separate process with the verified checkpoint. The seven cases covered three synthetic inputs and two real windows before and after the return of a 128³ block. For each window I withheld the block from a temporary copy and restored the original bytes. The table counts complete profiles with a finite probability.

| Field | Surface Y, X | Block Z, Y, X | Before | After | Predicted and observed gain |
|---|---|---|---:|---:|---:|
| PHerc0841 w00 | 1872, 2736 | 113, 29, 30 | 119,604 | 146,627 | 27,023 |
| PHerc1447 w060 | 1424, 3424 | 92, 24, 34 | 128,435 | 147,456 | 19,021 |
| Both | | | 248,039 | 294,083 | 46,044 |

All four real cases used `depth`. On PHerc0841, 829 profiles still lacked at least one depth after the block returned. Their probabilities remained NaN. Both windows overlap earlier benchmark regions.

* Villa's [OmeZarrPatchReader](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/ink-detection/koine_machines/inference/infer.py) read the same values and depth order as the exported array. For the two fully observed cases, the features matched Villa's `OmeZarrBlockDataset`.
* For the other five cases, I called Villa's [normalize_robust](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/vesuvius/src/vesuvius/image_proc/intensity/normalization.py) with the explicit context mask, then set excluded features to zero. The standard dataset skips this masking step.
* I ran the same model on the reference features and compared the results with the scoring command. Absolute tolerances were 0.00001 for features and 0.000001 for probabilities on complete profiles. Both maximum errors were zero across all seven checks. Every incomplete profile returned NaN. This checks preprocessing and data transfer. It does not measure ink detection accuracy.

## Scope of compatibility

The adapter exposes the verified Vesuvius source directory as a Python namespace and loads Villa’s model builder and probability conversion directly. I tested one tile at a time on the pinned version. The tests exclude full application installation, the batch inference CLI, automatic depth selection, stitching, GPU execution, display in a full OME-Zarr viewer and later versions of Villa.

The test used Python 3.11.18, PyTorch 2.15.0, NumPy 2.4.6, SciPy 1.17.1, Zarr 2.18.7, numcodecs 0.15.2, tifffile 2024.9.20 and tqdm 4.70.1. These are recorded versions from the local adapter run. They differ from some of the full [Villa project pins](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/ink-detection/pyproject.toml), including PyTorch and NumPy. Keep experimental environments separate.
