# CT Profiles

CT Profiles helps you choose which missing CT blocks to fetch for ink detection. Give it a papyrus surface and a local copy of a scan. It extracts a depth profile at each surface pixel and predicts how many profiles would become complete if you retrieved one block or a pair.

[Try the demo](demo/README.md) · [Use your own scan](docs/USAGE.md) · [Test the Villa depth mask](integration/flat/REPLAY.md) · [Check the benchmarks](docs/MEASUREMENTS_EN.md)

## Does a missing depth affect the rest of the patch?

I withheld one CT block on each of PHerc0841, PHerc1447 and PHerc0800. I used zero for missing voxels before interpolation in one run and set unsupported samples to zero after interpolation in the other. The measured samples were identical.

With Villa's 2D mask, 517,096 of 720,976 complete pixels changed by at least one gray level in the output TIFF. Most changes were small. The mean absolute difference in predicted ink probability was 0.00697. With the optional depth mask, every score stayed the same across the two runs. Ink ranking improved on one labeled field and declined on the other.

![Effect of partial interpolation on Reader V3 in three scrolls](integration/flat/coverage.png)

Use the [mask exporter](integration/flat/README.md) with the [Villa fork at ad6b34d](https://github.com/RomanSytnyk/villa/commit/ad6b34d366ffcba0d0a6d2cd170a768ee1341807). The [three-scroll comparison](integration/flat/REPLAY.md) gives the commands and results. The demo below runs without Villa.

## What changes when a block arrives?

I withheld one 128³ block from a local copy of PHerc0841. In the [earlier two-scroll test](integration/REPLAY.md), CT Profiles predicted that restoring it would give 27,023 more pixels all 17 depths needed for scoring. I put the block back and ran Villa Reader V3 through the [masking adapter](integration/README.md). The count matched. On PHerc1447 the prediction and the observed gain were both 19,021.

![Reader V3 scored 27,023 more surface pixels on PHerc0841 and 19,021 more on PHerc1447 after one CT block returned to each local copy.](docs/availability.png)

Across the two 384 × 384 windows, the number of complete profiles rose from **248,039 to 294,083**. The adapter left the remaining 829 pixels unscored. The test measures input coverage. It does not tell us whether more letters became legible.

## Run the demo

Start in the repository root with Python 3.11. The demo runs on CPU and creates its own small test volume. You can try it without a scan, Villa or model weights.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
```

On glibc Linux x86-64 or ARM64, use the [locked dependencies](docs/COMPATIBILITY.md). The ARM64 build needs a compiler and Python development headers.

```sh
sh ci/dependencies.sh
```

On macOS, install the [core packages](requirements.txt) in the same kind of fresh environment.

```sh
python -m pip install -r requirements.txt
```

Run the Python demo on either platform.

```sh
python -I -B demo/test_demo.py
```

In mirror mode the number of complete profiles should rise from 63 to 119 when two blocks return. Either block alone would complete zero profiles. The [worked example](demo/README.md) explains why the pair matters. In a clean checkout the native test skips until you build the optional C++17 sampler.

To compile the sampler and run the full suite, use `sh ci/smoke.sh`. With dependencies in place, the demo and tests run offline. See [platform checks and limits](docs/COMPATIBILITY.md) for the tested environments.

## Work with your own data

Use a tifxyz surface and a local Zarr v2 array in the same voxel coordinates. A nonzero interpolated intensity can depend on missing voxels. CT Profiles keeps the reason for each missing sample alongside the intensity.

1. [Extract a window](docs/USAGE.md#extract-a-window). Choose `mirror` for an incomplete copy, `sparse` when absent chunks have a known fill value, or `inventory` when you have a list of missing chunks.
2. [Rank the blocks you can retrieve](docs/USAGE.md#choose-blocks-to-retrieve). The planner counts how many profiles each choice would complete. You fetch the blocks yourself.
3. [Refresh the affected tiles](docs/USAGE.md#refresh-an-append-only-mirror). If existing blocks changed, run a fresh extraction. After either operation, regenerate any model predictions.

The [earlier Reader V3 project](https://github.com/RomanSytnyk/vesuvius-reader-cpu) reduced memory use during inference. CT Profiles prepares the inputs and runs independently of that project.

## How much work does a refresh save?

In eight larger windows on two scrolls and a control fragment, selective updates resampled **42 of 400 tiles**. The results matched a full extraction with the same native sampler.

| Measure | Full extraction | Refresh |
|---|---:|---:|
| CT data decoded | 1,752 MiB | 250 MiB |
| Time across eight windows | 3.75 s | 2.58 s |

Times are sums of per-window means on one macOS ARM64 machine with a warm file cache. Each run wrote a new output directory.

In a [separate comparison with vc_reader](benchmark/README.md), both samplers used the same geometry and fill rules. CT Profiles took 13.5% less time across the eight windows and 7.6% less across the six scroll windows. One window favored vc_reader. See the [per-window measurements](docs/MEASUREMENTS_EN.md) for run order, individual times and limits of the comparison.

## License and citation

[MIT](LICENSE) © 2026 Roman Sytnyk. To cite the software, see [CITATION.cff](CITATION.cff).

Obtain scans, surfaces and weights from their providers. The software license applies to the original CT Profiles code. The [scan records](docs/DATA_EN.md), [dataset citation](SCANS.bib) and [third-party notices](THIRD_PARTY_NOTICES.md) cover the material used for testing. The repository contains no CT volumes, surface meshes, label images, model weights or third-party binaries. The 354 label positions in [integration/flat/labels](integration/flat/labels/README.md) are shared under CC BY-NC 4.0.
