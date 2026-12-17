# Compare the CT samplers on local data

This example uses the first of three additional windows on real scrolls. Run the commands from the repository root on a single CPU thread. Start with the Python and C++ samplers in CT Profiles. To time vc_reader as well, supply a trusted local Villa build. The repository includes no Villa source tree, CT blocks, weights or compiled libraries.

## Input subset

For each of 11 windows, [fields.json](fields.json) gives the zero-based coordinates, source path, shape, layer count, block addresses and original SHA-256 digests. It lists every block the window might touch, so a run can read fewer blocks than the manifest lists. Use the original uncompressed 128³ uint8 objects and matching tifxyz files. Repacked or incomplete objects can fail verification. The staging command reads the source and writes a new subset. See the [data records and terms](../docs/DATA_EN.md).

```sh
python -I -B benchmark/stage.py check_w00 --source /path/to/scan.zarr/0 \
  --codec blosc --out subset.zarr/0
python -I -B tool/build_native.py
python -I -B benchmark/compare.py --ct subset.zarr/0 \
  --surface /path/to/scroll.tifxyz --reader-layers 28 --window 288 3056 768
```

Use `--codec raw` with a different destination to test uncompressed storage. Here the window takes three numbers (Y, X, side). The extraction CLI takes four (Y, X, height, width).

The script computes positions before timing. It runs Python once as a reference, then times the native mirror and fill modes twice each in opposite orders. It checks CT values, masks, support and both dependency tables. These repetitions match the three additional windows. The saved results for check_w00 were also checked with Blosc Zstd.

The original eight-window trial used four run orders and a separate mesh adapter that normalized tangents before taking the cross product. This replay uses the export geometry with the same axis direction and offsets. Expect small numerical differences near edges.

## Include vc_reader

The benchmark linked [adapter.cpp](adapter.cpp) against prebuilt native archives from [Villa c7de81c](https://github.com/ScrollPrize/villa/tree/c7de81c8636873ab51e2d16b2b1bedc640914077/vc_reader). The [main snapshot 3f7e0de](https://github.com/ScrollPrize/villa/tree/3f7e0de539003b2391d99851cb9a84391cb2dbb9/vc_reader) changed 7 of 833 files. The archive members in the link map and the dependency paths for all 18 linked reader objects and the adapter identified 80 unique project sources and headers. [Every referenced Git blob](reader_sources.json) matched the checked snapshot. This check covers only the code linked into the sampler. The build, external libraries, writer, high-level Python binding and entire application were not rebuilt from that snapshot.

I used the [CMake wrapper](CMakeLists.txt) to build the CPU reader from c7de81c in a clean directory on macOS ARM64. The six [rechecks](../docs/reader_rebuild.csv) reproduced coverage and numerical errors on all three new windows with both encodings. The timing tables still report the original trials. The Linux tests cover CT Profiles separately.

Use a compiler with C++20 and C23 support for the reader, CMake 3.22 or newer and pkg-config. The test used CMake 3.31.10 and Ninja 1.13.2. Supply the native dependencies required by your checkout, including Boost, concurrentqueue, nlohmann_json, vc_delta3d 0.3.2, Blosc, Blosc2 ≥2.13, zstd, LZ4, CURL, SQLite, TIFF, PNG, JPEG and zlib. Set CMAKE_PREFIX_PATH and PKG_CONFIG_PATH for nonstandard prefixes. Automatic dependency downloads are disabled. Python bindings and CUDA are off. Skip this step if testing the standalone tool.

```sh
cmake -S benchmark -B local-adapter -DCMAKE_BUILD_TYPE=Release \
  -DVC_READER_SOURCE=/path/to/villa/vc_reader
cmake --build local-adapter --target adapter --parallel 1
python -I -B benchmark/compare.py --ct subset.zarr/0 \
  --surface /path/to/scroll.tifxyz --reader-layers 28 --window 288 3056 768 \
  --vc-adapter local-adapter/libadapter.dylib
```

On Linux the expected library name is libadapter.so. Load only a trusted adapter, since the library runs native code. The comparison fails if the maximum absolute intensity discrepancy exceeds one unit.

The adapter opens a local array offline. A configured worker can run alongside the calling thread, so the adapter replaces the idle array with the same specification and schedules work on the calling thread alone. It uses a single cache shard of 64 MiB, trilinear interpolation, reportInside, one level and `vcr::grid::sample(Points,Request)`. The C++ timer covers the first and repeat calls separately. It excludes process startup, the result copy and the equality check. The command discards its temporary files on exit.

Compare `fill` and `vc` for the same treatment of absent keys. Mirror mode treats missing blocks as unknown. The repeat call reuses an open array and cannot predict remote latency. See the [measurements and limitations](../docs/MEASUREMENTS_EN.md).
