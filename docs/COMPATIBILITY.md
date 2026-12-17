# Tested platforms and dependencies

I tested CT Profiles locally on 17 December 2026 using CPU only. The Linux tests ran in temporary containers on a macOS ARM64 host, with package downloads isolated from test inputs. Version 2.1.0 retains the sampler and Linux tests from 2.1.0-rc.1. I tested the [two-scroll replay](../integration/REPLAY.md) introduced in 2.1.0-rc.2 on macOS ARM64.

| Environment | Tested here | Evidence |
|---|---|---|
| Debian 12 Linux ARM64 | CPython 3.11.18, GCC 12.2, fallback and native engines, 28 unit tests and two complete CLI demos | [Test summary](linux_checks.txt) |
| Debian 12 Linux x86-64 | Same Python, GCC, 28 tests and both demos under emulation | [Test summary](linux_checks.txt) |
| Linux ARM64 C++ replay | 16 cases, 3,487,110 depth positions, 2,628,046 supported | [Replay counts and errors](linux_kernels.csv) |
| macOS ARM64 | Native and Python CT Profiles, CLI, single-threaded CMake build of the Villa comparison adapter | [Six comparisons](reader_rebuild.csv) |
| macOS ARM64 with Reader-v3 | One-tile model inference and masking with a trusted pinned checkout and weights | [Seven cases](reader_v3.csv) and [instructions](../integration/README.md) |

The Linux tests cover the standalone program. The x86-64 run used emulation, so its speed does not represent native hardware. I tested Villa integration on macOS only. Windows, CUDA and MPS remain untested. The [manual GitHub Actions workflow](../.github/workflows/linux.yml) defines two Linux jobs. The results above come from local runs.

The [three-scroll comparison](../integration/flat/REPLAY.md) uses a separate CPU environment for a newer Villa revision with a local patch. It tests full flat inference on macOS, including overlap and TIFF export. We have no Linux results for that patch.

## Run on Linux

Use a clean CPython 3.11 environment on glibc Linux with a C++17 compiler. I recommend glibc 2.28 or newer for the binary packages. ARM64 also needs Python development headers. On Debian the usual prerequisites are build-essential, python3.11-dev and python3.11-venv, depending on how you installed Python.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
sh ci/dependencies.sh
sh ci/smoke.sh
```

The [dependency script](../ci/dependencies.sh) selects a SHA-256 lock for the architecture. Linux x86-64 uses wheels. For ARM64 the tested [numcodecs 0.15.2 release](https://pypi.org/project/numcodecs/0.15.2/) did not offer a CPython 3.11 manylinux wheel. The script first installs the locked build tools and remaining dependencies, then builds the pinned source archive without fetching unpinned build requirements. It finishes with `pip check`. On an isolated machine set `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` to an approved local directory containing the exact artifacts. See the [x86-64 lock](../ci/linux-x64.txt), [ARM64 lock](../ci/linux-arm64.txt) and [source archive digest](../ci/numcodecs-source.txt).

For the C++ shared-library check alone, run `sh tests/check_linux.sh`. It builds in a temporary directory, tests the exported functions with an analytic surface and four synthetic blocks, and removes its products. It needs no Python installation. The full [test script](../ci/smoke.sh) builds the optional library inside the checkout and treats an unexpected skip as a failure. The default CLI engine is Python. Select `--engine native` to use the compiled code.

## What the real-data checks cover

The [replay](linux_kernels.csv) used the central 128 × 128 tiles of each of the eight original windows, plus four repeats with the central block withheld and four synthetic cases. The Python reference ran on macOS and supplied input buffers and expected outputs. An isolated Debian GCC build of the same sampler computed both surface geometry and intensities. It checked finite values, NaN masks, support, reason bits, single-key repair counts and joint counts. All recorded maximum absolute differences were zero. A zero surface error is meaningful only for cases supplied with mesh data. Three edge cases supplied positions directly. The raw test inputs stay with their providers.

The [CMake wrapper](../benchmark/CMakeLists.txt) rebuilt the CPU reader from Villa c7de81c. Repeating the three additional 768² windows under two encodings reproduced coverage and numerical errors from the earlier adapter. The adapter reports failure if the maximum intensity discrepancy exceeds one unit. See the [source parity record](../benchmark/reader_sources.json). This build is independent of the older Python checkout used for the [Reader-v3 comparison](../integration/README.md).

The Reader V3 example uses a separate environment with the pinned Python source and weights. The unmodified dataset loader handled the complete tile. Partial input required an explicit validity mask. Running the same model with two preprocessing routes checks that the inputs reach the model as intended. It provides no evidence of improved ink detection or a new reading.
