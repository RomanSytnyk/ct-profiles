# Data and software credits

Roman Sytnyk licenses the original CT Profiles software under [MIT](LICENSE). The following sources have their own terms. Obtain the scans, surfaces and optional model from their providers.

## CT data and surfaces

G. Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. [Full author list in BibTeX](SCANS.bib) and [the provider's citation instructions](https://scrollprize.org/data#how-to-cite). These scans were acquired at ESRF Grenoble in 2025.

| Record | CT volume | Surface |
|---|---|---|
| [PHerc0841](https://scrollprize.org/data_browser/PHerc0841) | `20250821151531` | w00 |
| [PHerc1447](https://scrollprize.org/data_browser/PHerc1447) | `20250521151220` | w058, w060 |
| [PHerc0800](https://scrollprize.org/data_browser/PHerc0800) | `20250521135224` | `20251028222030-auto_grown_20251028222030940` |
| [PHerc0343P](https://scrollprize.org/data_browser/PHerc0343P) | `20250521134555` | tifxyz control fragment |

The records specify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), subject to [asset-specific notices](https://scrollprize.org/data#licenses). The license covers noncommercial use. When sharing covered material, credit the providers, retain required notices and source links, link the license and identify changes. The [legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en) includes the warranty disclaimer.

For the benchmark I sampled depth profiles along surface normals from selected CT blocks and simulated gaps in local copies. The tables contain timings and aggregate coverage and error measurements. Identifiers, coordinates and checksums specify the inputs needed to repeat each test.

If the [Vesuvius Challenge Data Agreement](https://docs.google.com/forms/d/e/1FAIpQLSf2lCOCwnO1xo0bc1QdlL0a034Uoe7zyjYBY2k33ZHslHE38Q/viewform) applies, it separately restricts redistribution of data. Read the [publication guidance](https://scrollprize.org/faq) and obtain the required written approvals before disclosing hidden text, ink label images or code associated with such a disclosure. This benchmark makes no claim to a new reading.

See the [three-scroll comparison](integration/flat/REPLAY.md) for the annotation credits and the scope of the label checks.

## Optional comparison and inference

- [ScrollPrize/Villa](https://github.com/ScrollPrize/villa) supplies the external vc_reader library and inference routines. The project lists the [MIT license](https://github.com/ScrollPrize/villa/blob/main/LICENSE), copyright 2024 Vesuvius Challenge. The [upstream MIT notice](licenses/villa-MIT.txt) applies to Villa material. See each component's own terms for any bundled dependencies.
- [Reader V3](https://huggingface.co/domenicor046/reader-v3) by Domenico Russo is an optional checkpoint. The provider lists MIT for the [model release](https://huggingface.co/domenicor046/reader-v3/tree/main). The [checkpoint file record](https://huggingface.co/domenicor046/reader-v3/blob/main/reader-v3.pth) identifies the expected SHA-256 digest `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`.

The repository includes no CT voxels, surface meshes, label images, pretrained weights or compiled Villa libraries. You can run the synthetic example without a scan or model. Acknowledging these providers does not imply their endorsement.
