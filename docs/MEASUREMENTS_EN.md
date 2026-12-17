# CT Profiles on two scrolls and a control fragment

I ran the local benchmarks on one macOS ARM64 machine on 17 December 2026. See the [scan records and coordinates](DATA_EN.md) and [instructions for repeating the comparison](../benchmark/README.md).

![Per-window comparison and export times](timings.png)

## First extraction

Each window uses 17 depths. The first three time columns cover allocation and sampling with geometry already in memory. The next three include loading the tifxyz surface, extracting CT and writing a new result with masks, recovery tables and index verification. The last column counts profiles that became complete after I returned one withheld 128³ block.

| Segment | Side | vc_reader ms | CT fill ms | CT mirror ms | Python export s | Native export s | Refresh s | Profiles restored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| w00 | 768 | 206.8 | 210.9 | 192.3 | 2.234 | 0.351 | 0.238 | 27,023 |
| w058 | 768 | 206.9 | 180.4 | 181.6 | 2.214 | 0.347 | 0.238 | 20,608 |
| w060 | 768 | 201.7 | 177.2 | 177.7 | 2.002 | 0.339 | 0.229 | 19,966 |
| 343P | 768 | 248.4 | 172.8 | 133.4 | 2.850 | 0.303 | 0.223 | 18,847 |
| w00 | 1024 | 385.0 | 368.5 | 372.2 | 3.972 | 0.682 | 0.421 | 27,023 |
| w058 | 1024 | 373.3 | 324.4 | 357.7 | 3.303 | 0.604 | 0.412 | 22,006 |
| w060 | 1024 | 389.5 | 368.1 | 334.9 | 3.618 | 0.618 | 0.436 | 20,392 |
| 343P | 1024 | 451.2 | 327.0 | 225.3 | 5.295 | 0.503 | 0.387 | 23,412 |

Compare **vc_reader and CT fill** for the same treatment of missing keys. Both use the declared Zarr fill of zero. CT Profiles also computes support and flags. Summing the four-run means for all eight windows gives 2.463 s for vc_reader and 2.129 s for CT fill. CT Profiles took 13.5% less time overall. It was faster in seven windows. On w00 at 768², vc_reader took 206.8 ms and CT fill took 210.9 ms. Excluding the two unusually sparse fragment windows leaves a 7.6% reduction across the six scroll windows. Mirror mode took 1.975 s in total. It can skip interpolation at absent blocks because it treats those inputs as unknown.

The [timing records](timing.csv) include two stages. In the first, I compared the Python sampler with the first native version in two opposite orders. The native version was faster in all four 768² windows (1.302 s against 11.094 s). The speedup of 8.52× exceeded the prespecified 1.5× threshold. Across both sizes it was 8.95×.

The final sampler checks the extremes of each ray. If every voxel needed for interpolation lies in one block, the sampler can reuse that lookup across depths. In the follow-up, mirror mode took 2.080 s with the earlier native kernel and 1.975 s with the final one. I selected this optimization on the same fields. Times from separate stages cannot isolate its effect.

The follow-up used four orders (ABCD, DCBA, CADB and BDAC). A, B, C and D correspond to `vc`, `native_initial`, `native_final` and `fill` in the CSV. I opened the array for each reader run and recorded a second call on the same reader as `vc_repeat`. The comparison above uses only the first call.

All tests used a single thread and a warm OS file cache. Each engine targeted a 64 MiB decoded cache. The reader uses local mmap and records time inside its C++ sampler. CT Profiles uses Python Zarr with 128² surface tiles. Its times include looping over tiles and assembling the arrays in memory. Sampling times exclude staging, opening the arrays, loading Python, building the kernel, model inference, file output and network transfer.

## Three more windows after optimization

I chose three more 768² windows by geometry and block inventory. On each segment they share no surface pixels with the original benchmark windows. The tifxyz code in this release computed the positions and normals. I ran each geometry twice per encoding with identical voxels, alternating the engine order. The results below keep the two encodings separate.

| Scroll and segment | Surface origin Y, X | Full profiles of 589,824 |
|---|---|---:|
| PHerc0841 w00 | 288, 3056 | 441,029 |
| PHerc1447 w058 | 816, 3504 | 443,198 |
| PHerc1447 w060 | 976, 2288 | 442,595 |

In the [additional runs](holdout.csv) on uncompressed blocks, the sums were 612 ms for vc_reader, 464 ms for CT fill and 416 ms for CT mirror. With Blosc Zstd level 3 and byte shuffle, they were 906, 767 and 739 ms. CT fill took 24.2% and 15.3% less time than vc_reader, respectively. I chose these windows for coverage near 75%. Their timings cannot predict performance on a complete volume, a cloud store or a parallel system.

## Agreement and missing input

Across the [first eight windows](sampling.csv), 94,171,875 of 111,411,200 samples had usable input, 16,824,423 had an in-grid missing dependency, and 414,902 were outside the working grid. The fragment extent was estimated from the block archive. Some windows overlap. These counts describe the work performed and cannot be converted into a unique area of papyrus. On supported values, the reader and CT Profiles agreed to a mean absolute difference of 0.00342 and a maximum of 0.12981 CT units on a 0–255 scale. The full nominal fill comparison had maximum error 0.15782. Corresponding maxima on the additional regions were 0.14441 and 0.20087. The acceptance limit was 1 unit. The reader stores positions as float32 and CT Profiles computes them in float64. Small differences are expected.

The final native sampler matched the Python reference on all eight windows for failure flags, validity, support and counts of missing keys and pairs. The largest intensity difference on supported samples was 0.00000763. The tolerances were 0.00003 for CT and 0.000001 for support.

In the three additional regions, **65,574 depth samples** had nonzero intensity under standard fill even though some of the contributing voxels were missing. A point can lie inside the grid and still lack the input needed for interpolation. Use mirror mode only if you know the local copy is incomplete.

## Returning missing blocks

In [paired end-to-end trials](export.csv) the native and Python versions of CT Profiles used different geometry and sampling engines but shared the exporter and cache checks. The summed mean time, including local output, fell from 25.488 s with the original Python sampler to 3.747 s with the native sampler (6.80×). Both measurements are for CT Profiles. They say nothing about export speed in vc_reader.

For each window I counted how often each available block contained the lower corner of the interpolation cell at a surface center. I withheld the block with the highest count, breaking ties in Z, Y, X order. I then extracted the incomplete window, recorded the predicted gain, restored the original bytes and compared the refresh with two fresh extractions. I ran Python, native and refresh in that order and then in reverse.

All eight predictions matched the observed gains. The sum was 179,277 complete profiles across overlapping windows. The update resampled 42 of 400 tiles. The loader decoded 250 MiB of CT data, down from 1,752 MiB. Even with a separate output directory for each run, refresh took 2.584 s against 3.747 s for the full native calculation (1.45×). Values, masks, support and repair counts matched exactly. Reuse requires a trusted local copy where existing blocks never change.

The [pair tests](pairs.csv) used blocks containing at least one lower corner at a surface center. For each of four seeds (3771–3774), I withheld a random 25%, a random 50% or a 25% neighborhood around one random key. I rounded up and selected at least two blocks. Existing gaps stayed in place. Only the deliberately withheld blocks could return.

I compared four strategies at equal cost and checked the scores of every pair against the dependency tables. For each scenario I restored each distinct recommended pair and resampled the window. All 178 returns across 96 scenarios matched their predicted gains.

| Two blocks chosen by | Sum of additional full profiles | Cases where joint selection did better |
|---|---:|---:|
| Most affected depth samples | 3,587,283 | 54 |
| Most affected profiles | 3,566,746 | 58 |
| Highest single-block gains | 3,647,809 | 8 |
| Highest combined gain | 3,650,784 | 0 |

Choosing blocks jointly tied the best individual ranking in 88 of 96 cases. The overall gain was 0.082% over that ranking and 1.77% over ranking by affected samples. Most of the benefit came from counting profiles that would become complete. The same windows appear in several simulations. These figures measure coverage only. They provide no evidence of improved ink detection or a new reading.

Run `python -I -B docs/verify.py` to check the tables and recalculate totals. Each aggregate time is the sum of per-window means. Speedup is the ratio of sums. A time reduction uses the baseline as denominator.
