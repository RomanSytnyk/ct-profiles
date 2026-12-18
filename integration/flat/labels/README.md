# Label points for the three-scroll comparison

`label_points.csv` holds the 354 labelled points behind the label agreement in the [three-scroll comparison](../REPLAY.md#agreement-with-ink-labels): 226 on PHerc0841 w00 and 128 on PHerc1447 w060. Each row gives the subpixel position on the native surface canvas (row, column, zero-based), the class (1 for ink), the annotation block and the Reader V3 probability at that point under three conditions.

| Column | Condition |
|---|---|
| `p_two_dimensional` | Withheld block, ordinary zero fill and Villa's 2D mask of complete profiles |
| `p_per_depth` | Withheld block and the per-depth mask from the fork's `--validity-zarr` option |
| `p_restored` | The block restored, ordinary path |

I took every previously registered label inside each window whose four neighbours had all 17 depths in every compared input, and I interpolated each probability bilinearly at the original subpixel position before TIFF encoding. The rule is in [PLAN.md](PLAN.md), which I wrote on 17 December 2026 at 14:41 CET before running the comparison (SHA-256 `27a90d007f111ea76e90f5fd05da94e8f52eaed8e8e7da9a9d919bfe5654440d`). It counts a consistent improvement only if the AUC with the per-depth mask is higher on both scrolls.

## Recalculate the scores

```sh
python3 -I -B evaluate_labels.py
```

The script uses the standard library. It recalculates the point counts, ROC AUC with half credit for ties and the Brier score for each condition and checks them against [results.json](../results.json). The AUC rose on PHerc1447 and fell on PHerc0841, and the Brier score worsened on both, so the result does not meet the rule above.

## Sources and licence

PHerc0841 points come from the Vesuvius Challenge release `ink-labels/2.403um-volume-20260319124803/20260918`, mapped to segment `20260220213127-w00`. PHerc1447 points come from [Youssef Nader's labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317), which include model-assisted refinement, mapped to segment `20260928183144-w060`. The label sets were drawn by class, so their class frequencies do not represent the scrolls, and I had used them in earlier analyses. The positions carry the registration error of the original mapping.

The point positions and classes are derived from data released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), and I share this file under the same licence. See the [scan records](../../../docs/DATA_EN.md) for credits. The MIT licence of CT Profiles covers the script only.
