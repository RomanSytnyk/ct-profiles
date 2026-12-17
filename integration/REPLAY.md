# Replay a missing CT block on two scrolls

For these tests a profile needs 17 depths. If a CT block is missing, interpolation can still give a nonzero intensity even when a sample lacks some of its input voxels. I counted 65,574 such depth samples under zero fill in [three other windows](../docs/holdout.csv), counting each window once. For an intentionally sparse array, the declared Zarr fill may be correct.

The [replay script](replay_blocks.py) makes a temporary subset of your local scan, withholds one 128³ block and reads the predicted gain from `repair.csv`. It then puts the original bytes back, updates the affected tiles and compares every profile with a full rebuild. Both input directories stay unchanged.

## Run the coverage check

For a check without a scan, start with the [synthetic example](../demo/README.md). For real data, install the [core dependencies](../requirements.txt) in a Python 3.11 environment and run the commands from the repository root. Set `DATA` to the directory containing the original PHerc0841 or PHerc1447 tree. The script reads local data only. Use scans you have permission to access.

```sh
DATA=/path/to/collection
python -I -B integration/replay_blocks.py w00 --root "$DATA"
python -I -B integration/replay_blocks.py w060 --root "$DATA"
```

You can run either command on its own. [fields.json](../benchmark/fields.json) lists paths, chunk keys and SHA-256 digests under `768_w00` and `768_w060`. Each replay uses the top left 384 × 384 pixels of its field.

For w00, supply 91 original uncompressed blocks. For w060, supply 85. Include the array’s `.zarray` file and the matching tifxyz directory with x.tif, y.tif, z.tif and meta.json. The script rejects missing or changed blocks and ignores extra blocks outside the manifest. This reproduces the specific gaps in the [test data](../docs/DATA_EN.md).

## Check the scores too

Set `VILLA` and `WEIGHTS` to the [pinned code and checkpoint](README.md) on your machine, then run the native sampler and Reader V3 adapter.

```sh
python -I -B tool/build_native.py
python -I -B integration/replay_blocks.py w00 --root "$DATA" --engine native --villa "$VILLA" --weights "$WEIGHTS"
python -I -B integration/replay_blocks.py w060 --root "$DATA" --engine native --villa "$VILLA" --weights "$WEIGHTS"
```

## Expected results

| Scroll | Window origin Y, X | Held block Z, Y, X | Complete before | Predicted gain | Observed gain | Complete after | Still incomplete |
|---|---|---|---:|---:|---:|---:|---:|
| PHerc0841 w00 | 1872, 2736 | 113, 29, 30 | 119,604 | 27,023 | 27,023 | 146,627 | 829 |
| PHerc1447 w060 | 1424, 3424 | 92, 24, 34 | 128,435 | 19,021 | 19,021 | 147,456 | 0 |

The [recorded output](replay.json) contains two runs per window on macOS ARM64. Count each window once. Both engines gave the same coverage. For each engine the refreshed CT values, failure flags, interpolation support, complete-profile mask and both recovery tables matched a fresh extraction.

The script stops on a mismatch. A successful run prints JSON with `status` set to `PASS`. Check `model_checked` as well. A value of `true` means the script ran the model.

For each state of a window I compared the adapter with a reference calculation using the same weights and context. Incomplete profiles received NaN. A complete profile can have incomplete neighbors. Run inference again after a block returns because both the surrounding context and normalization can change.

I chose blocks that covered much of each test window. Restoring those blocks made 46,044 more profiles complete. These counts cannot tell us how often gaps occur, how many new letters become legible or whether ink classification improves. The original scan stays unchanged.

## Relation to other tools

The [earlier CPU and Metal work](https://github.com/RomanSytnyk/vesuvius-reader-cpu) and [Villa PR #3016](https://github.com/ScrollPrize/villa/pull/3016) addressed inference on prepared surface volumes. This tool starts from a CT array and surface coordinates. The tests reuse both scrolls and some previously studied regions. They run independently of the compact convolution path and the Metal kernel. The [larger extraction windows](../docs/MEASUREMENTS_EN.md) overlap these examples, so their profile counts cannot be added.

The [vc_reader benchmark](../benchmark/README.md) compares sampling under the same fill rules. Here both the full rebuild and the selective update use CT Profiles. Neither test times Villa model inference.
