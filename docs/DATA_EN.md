# CT scans, surface coordinates and reuse conditions

Source records checked on 17 December 2026.

## Dataset credit

Vesuvius Challenge. [*Vesuvius Challenge - CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite). Use the full author list in the linked citation for publications and presentations. All three acquisitions below took place at ESRF Grenoble in 2025. The collection is in the care of the Officina dei Papiri Ercolanesi, Biblioteca Nazionale di Napoli “Vittorio Emanuele III”. The specimen links identify the acquisitions, reconstructed volumes, surface records and terms.

| Specimen and role | Acquisition ID | Volume ID | Pitch and energy | Surface segment ID |
|---|---|---|---|---|
| [PHerc0841](https://scrollprize.org/data_browser/PHerc0841), scroll | `20250719115350` | `20250821151531` | 9.366 µm, 113 keV | `20260220213127-w00` |
| [PHerc1447](https://scrollprize.org/data_browser/PHerc1447), scroll | `20250509011039` | `20250521151220` | 8.640 µm, 116 keV | `20260928183143-w058` |
| [PHerc1447](https://scrollprize.org/data_browser/PHerc1447), same scroll and scan | `20250509011039` | `20250521151220` | 8.640 µm, 116 keV | `20260928183144-w060` |
| [PHerc0343P](https://scrollprize.org/data_browser/PHerc0343P), control fragment | `20250510090703` | `20250521134555` | 8.640 µm, 116 keV | `20250511003658-tifxyz` |

## Benchmark windows

The benchmark covers four surface segments from two scrolls and a control fragment. Each coordinate pair gives the top left pixel on the surface canvas in zero-based row Y, column X order. I selected the two window sizes separately. Depth offsets are in CT voxels, listed in output order with a step of −1.

| Segment | 768 × 768 origin | 1024 × 1024 origin | 17 depth offsets |
|---|---|---|---|
| PHerc0841 w00 | 1872, 2736 | 1776, 2752 | +7.5 through −8.5 |
| PHerc1447 w058 | 2848, 3504 | 2720, 2624 | +8 through −8 |
| PHerc1447 w060 | 1424, 3424 | 1168, 3104 | +8 through −8 |
| PHerc0343P tifxyz | 1152, 416 | 848, 368 | +8 through −8 |

I estimated coverage at one point per 16 × 16 surface pixels and favored windows with more CT data. The two sizes on a segment can overlap. A coarse check can miss gaps between sampled points. These windows therefore tell us little about how often blocks are missing across the collection.

Three additional 768 × 768 windows used w00 at (288, 3056), w058 at (816, 3504) and w060 at (976, 2288). Their original blocks were also re-encoded with Blosc Zstd level 3 and byte shuffle to test compression. [Full dataset citation](../SCANS.bib) and [third-party conditions](../THIRD_PARTY_NOTICES.md).

## Changes made for this benchmark

- I sampled the masked level-0 CT reconstructions and matching tifxyz surfaces listed above. I decoded selected blocks from incomplete local copies into temporary, uncompressed Zarr v2 arrays with unsigned 8-bit values, Z, Y, X axes and 128 × 128 × 128 chunks. The voxel coordinates stayed the same.
- Both scrolls retain their original array dimensions. The local PHerc0343P fragment lacked the full shape. I used the far edge of the outermost available chunk on each axis as the working limit. That choice affects which samples count as out of bounds.
- The sampler interpolates surface positions, estimates normals from surface tangents and samples intensities by trilinear interpolation. It records depth profiles, support weights, availability flags and block dependencies. In the refresh tests I withheld blocks in temporary copies and restored their original bytes.
- In the sparse-array comparison, absent keys use the declared zero fill under [Zarr v2 semantics](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html). Mirror mode treats absent keys as unknown and retains zeros in stored data. Coverage depends on which blocks are present locally. A gap in a copy tells us nothing about physical damage to the papyrus.

## Terms for the source material

The three specimen records and the [dataset licensing page](https://scrollprize.org/data#licenses) specify [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/), subject to any asset-specific notices. For uses governed by this license, keep the required credits, notices, source links and license reference, state the modifications and retain prior modification notices. Observe the noncommercial restriction and avoid implying endorsement. Consult the [legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en) for the full conditions and warranty disclaimer.

The [Vesuvius Challenge FAQ](https://scrollprize.org/faq) calls for written approval before publishing a revelation of hidden text or associated code. The benchmark measures how much input is available for scoring. It reports no new readings.
