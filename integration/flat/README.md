# Use a CT Profiles mask in Villa

A stored zero can be a real measurement. In a [CT Profiles v2.1.0 extraction](https://github.com/RomanSytnyk/ct-profiles/blob/v2.1.0/docs/USAGE.md), the `reason` bits tell you which depths had enough CT data. The exporter keeps every finite measurement whose reason is zero. It reads one tile at a time and leaves the intensities in place.

From this directory, run the exporter in the CT Profiles Python 3.11 environment with NumPy and Zarr 2.18.7. Use a fresh destination outside the source group.

```sh
python -I -B export_validity.py profiles.zarr validity.zarr
```

The output is a standalone Zarr v2 array of unsigned bytes. A 1 marks a usable sample. A 0 marks a gap. The mask uses the same depth, row and column order as `profiles.zarr/0`. Keep both paths together. After a refresh, export a new mask from the updated group.

The JSON counts cover all input depths. A complete profile has a measurement at every depth. If `unflagged_nonfinite` is positive, check the extraction before interpreting scores. The exporter excluded these values even though the reason bits were clear.

## Run the Villa fork

Use the [Villa fork at ad6b34d](https://github.com/RomanSytnyk/villa/commit/ad6b34d366ffcba0d0a6d2cd170a768ee1341807) in a separate Python 3.14 environment. The `--validity-zarr` option is part of this fork. Use a 17-layer extraction in the order expected by the Reader V3 checkpoint and a new output path.

```sh
python -I -B -m vesuvius.ink_detection.inference.infer \
  profiles.zarr/0 reader-v3.pth output.tif \
  --validity-zarr validity.zarr --coverage-tiff coverage.tif \
  --device cpu --no-compile --num-workers 0 --batch-size 1 --direction forward
```

Check that the command's `--help` lists both options. The [three-scroll comparison](REPLAY.md) shows how to select the checkout explicitly. The [older adapter](../README.md) targets Villa 47a9c37.

Pass the intensity array directly as `profiles.zarr/0`. The `reason` array has the opposite convention from the mask, and `complete` loses the individual depth flags. Villa infers depth from the shortest axis. Both image dimensions must exceed 17 for this depth-first example. Supply a standalone aligned uint8 mask, with every chunk available or a known zero fill for absent mask chunks. Keep both inputs immutable during a run. Villa checks shape and binary values on the patches it reads. It cannot verify registration.

A zero in a probability TIFF can also mean a low score. The optional coverage TIFF records 255 where the final blend weight exceeds 1e-6 and 0 elsewhere. Use a fresh path. With an ROI, both TIFFs receive matching coordinates in their JSON sidecars. A user-supplied 2D foreground mask can further restrict the output. Gaussian blending can fall below the threshold near a corner. These examples use Hann blending.

The validity option takes one input volume with all required layers. For two directions and coverage output, run each direction separately. Real zeros remain measurements, nonfinite depths are excluded, and unobserved values cannot contribute to patch statistics. The mask does not fill the gaps or guarantee better ink predictions.

## Check the exporter

```sh
python -I -B test_export_validity.py -v
```

The tests use temporary local arrays. They cover real zeros, flag combinations, nonfinite values, partial and empty profiles, incomplete extractions and output collisions. The exporter expects a finished `ct-profiles/1` group, including the chunks that contain only zeros. Keep the source files unchanged throughout the export.

To compare the exported mask with the original flags on the demo plane, run the example scripts from a trusted local CT Profiles v2.1.0 checkout.

```sh
python -I -B check_example.py /path/to/ct-profiles
```

Of 170 pixels, expect 63 complete profiles in mirror mode, 170 in sparse mode and 87 with the supplied inventory. The same stored zero remains valid in every run.
