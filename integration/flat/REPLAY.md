# A missing CT block at a tile boundary

One missing block can leave a partly measured depth profile on the papyrus surface. The other depths can still help a model interpret nearby pixels. The experiment asks whether a value stored in an unsupported position can change an ink score somewhere else.

![Reader V3 predictions changed with a 2D mask and stayed fixed with a depth mask.](coverage.png)

## Two ways of treating the same gap

I set aside one 128³ block in a temporary subset of each scan. At a depth whose interpolation needs that block, mirror mode marks the measurement missing and stores zero. Sparse mode uses the array's zero fill for the missing voxels before interpolation. Near an edge it can produce a nonzero number. Both treatments used exactly the same geometry. I checked that every supported measurement was identical.

For each pair I ran Reader V3 twice with the same 2D mask of complete profiles. Then I repeated the pair with the fork’s `--validity-zarr` option, using the same per-depth mask from mirror mode for both inputs. In each field both methods scored the same pixels. The new path ignores unsupported depths when computing the patch statistics, sets the corresponding features to zero and omits incomplete profiles from the blend. It still uses measured neighbours as context.

| Scroll | Complete pixels | Changed input samples | Changed TIFF pixels with 2D mask | With depth mask | Mean absolute probability change with 2D mask |
|---|---:|---:|---:|---:|---:|
| PHerc0841 | 234,292 | 15,453 | 201,533 | 0 | 0.01081 |
| PHerc1447 | 243,123 | 9,917 | 166,564 | 0 | 0.00750 |
| PHerc0800 | 243,561 | 10,823 | 148,999 | 0 | 0.00274 |

A one-level change counts in an 8-bit TIFF. Of 720,976 complete pixels, 517,096 changed with the 2D mask. The mean absolute change before encoding was 0.00697. In a further breakdown, 139,882 changes exceeded 0.01 and 6,484 exceeded 0.05. No floating-point score changed with the depth mask. [Pair results](partial.json) and [change sizes](magnitude.json).

This comparison followed a stress test in which I replaced the unsupported depths with 255. In that test 663,917 TIFF pixels changed with the 2D mask and none with the depth mask. The two tests use the same fields. For both tests, replacing all missing values with zero before passing either input to the standard reader also makes the inputs identical. That simple approach includes the zeros in normalization. The depth mask lets users keep the input data as stored and exclude missing values from those statistics. Use it only when the status of each measurement is known. A sparse array can have legitimate fill values.

## What happens when the block returns?

| Field | Upper left Y, X | Block Z, Y, X | Complete before | Complete after | Predicted and recovered |
|---|---|---|---:|---:|---:|
| PHerc0841 w00 | 1872, 2736 | 113, 29, 30 | 234,292 | 261,315 | 27,023 |
| PHerc1447 w060 | 1424, 3424 | 92, 24, 34 | 243,123 | 262,144 | 19,021 |
| PHerc0800 | 1024, 512 | 93, 45, 24 | 243,561 | 262,144 | 18,583 |

CT Profiles resampled 13 of 48 tiles of size 128 × 128. The refreshed values, support, reason flags, complete masks and both repair tables matched a fresh extraction. All three predictions were exact. The 829 remaining gaps on PHerc0841 were already present. The first two fields overlap the [earlier replay](../REPLAY.md). These counts measure the effects of three chosen outages. They cannot estimate how often blocks are missing. Recompute the ink predictions after a repair because the context and patch statistics can change.

## Agreement with ink labels

Before returning the blocks, I compared ordinary zero-filled profiles plus a 2D mask with depth-aware normalization. I kept the original sampling points with all four neighbours available and interpolated probabilities before TIFF encoding. The labels come from previous analyses on these same surfaces, and the [label points](labels/README.md) with their probabilities are published in this directory. The counts are small and spatially clustered. A higher ROC AUC indicates better ranking. A lower Brier score means smaller squared errors on this sample.

| Scroll | Ink / background | AUC, 2D | AUC, depth | Brier, 2D | Brier, depth |
|---|---:|---:|---:|---:|---:|
| PHerc0841 | 96 / 130 | 0.8979 | 0.8880 | 0.1652 | 0.1788 |
| PHerc1447 | 62 / 66 | 0.7542 | 0.7918 | 0.2168 | 0.2220 |

The AUC moved in opposite directions and both Brier scores worsened. Mean absolute differences from the restored stock prediction also increased on PHerc0841 (0.02679 to 0.03523) and PHerc1447 (0.03353 to 0.05120). On PHerc0800 the difference fell from 0.00625 to 0.00598. I had no matching ink labels on that field. This evidence supports consistent handling of gaps. It gives no general accuracy or legibility gain. [Full measurements](results.json).

## Repeat the TIFF comparison

Use a local collection with the paths and original, uncompressed blocks listed in [the main manifest](../../benchmark/fields.json) for `768_w00` and `768_w060`, and [the third manifest](field_0800.json) for `512_0800`. Keep the original .zarray metadata and the matching tifxyz meshes. The three subsets require 91, 85 and 42 blocks respectively. The first two use the upper left 512 × 512 pixels of each manifest window. The script checks block digests, modifies only temporary copies and refuses an existing output directory.

Run from `integration/flat`. Choose the Python 3.11 interpreter used by CT Profiles and a separate Python 3.14 environment for Villa with its dependencies. Point `VILLA` to a local checkout of [RomanSytnyk/villa at ad6b34d](https://github.com/RomanSytnyk/villa/commit/ad6b34d366ffcba0d0a6d2cd170a768ee1341807), based on [eab5a55](https://github.com/ScrollPrize/villa/tree/eab5a553b3ca6b860531db7f4983b013dd92305b). The `vesuvius` directory in that base matches the one in 3f7e0de used for the original comparison. The command checks the SHA-256 of [Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and runs on CPU.

```sh
set -eu
CT_PYTHON=/path/to/ct-environment/bin/python
VILLA_PYTHON=/path/to/villa-environment/bin/python
VILLA=/path/to/patched/villa
WEIGHTS=/path/to/reader-v3.pth
DATA=/path/to/collection
OUT=/path/to/new-results
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1
for field in w00 w060 0800; do
  "$CT_PYTHON" -I -B prepare.py "$field" "$DATA" "$OUT/$field"
  "$VILLA_PYTHON" -I -B compare.py "$VILLA" "$WEIGHTS" "$OUT/$field" "$OUT/$field-tiffs"
done
```

Look for `changed.json` in each TIFF directory. This replay uses the ordinary path of the patched checkout as its 2D comparator. I separately checked nine no-flag cases against the unchanged source. All nine TIFFs matched byte for byte, and the two fully observed restored fields matched with the option enabled. The replay covers the two interpolation conventions. The [label points](labels/README.md) and a script that recalculates the label scores are in this directory. The float capture and the 0/255 stress run are separate local checks, and the summary files include only their aggregate results.

I ran the original comparison on [Villa 3f7e0de](https://github.com/ScrollPrize/villa/tree/3f7e0de539003b2391d99851cb9a84391cb2dbb9) on macOS ARM64 with the existing native vc_reader build from [c7de81c](https://github.com/ScrollPrize/villa/tree/c7de81c8636873ab51e2d16b2b1bedc640914077). The ink-detection Python sources and tests at those revisions were identical before the patch. The native writer has since changed. The field checks used RAM accumulation. Python 3.14.10, PyTorch 2.15.0, NumPy 2.4.6, four CPU threads, no compilation, forward direction, batch 1, 17 depths, four 384 × 384 patches on a 512 × 512 grid, overlap setting 0.5 and Hann blending. The last patches align to the field boundary. Counts near a quantization threshold can vary across platforms.

## Data credit

Vesuvius Challenge, [CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite), ESRF, Grenoble. The scrolls are held by the Officina dei Papiri Ercolanesi, Biblioteca Nazionale di Napoli “Vittorio Emanuele III”. See the [scan credits and reuse conditions](../../docs/DATA_EN.md) for [PHerc0841](https://scrollprize.org/data_browser/PHerc0841) and [PHerc1447](https://scrollprize.org/data_browser/PHerc1447). [PHerc0800](https://scrollprize.org/data_browser/PHerc0800) uses acquisition 20250510225703, volume 20250521135224 at 8.640 µm, segment 20251028222030-auto_grown_20251028222030940. I extracted profiles from the reconstructed volumes and surfaces and simulated the gaps locally.

The registered labels on PHerc0841 came from the Vesuvius Challenge 20260918 ink, supervision and validation layers. [Youssef Nader's PHerc1447 labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) include model-assisted refinement. The annotations were mapped to the native meshes and have registration uncertainty. The original data remain subject to the [source terms](https://scrollprize.org/data#licenses) and applicable [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) notices. No volumes, label images, model weights or ink images are distributed here. The 354 label positions and classes in [labels](labels/README.md) are shared under CC BY-NC 4.0.
