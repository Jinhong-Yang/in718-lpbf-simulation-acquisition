# Temmler sensitivity on the H200

The v1 scorer stopped during its comparison of two F-only fits, before reading the Temmler measurements. The pre-deposit Windows and post-deposit H200 fits differ in the last binary64 digits of three M9 diagnostics. The largest absolute difference is 2.013 × 10⁻¹⁵. The fitted lower slopes consumed by the score are exactly equal for every method and source. The issued ten-point forecasts agree byte for byte with the archived input.

Extract the v1 calibration sensitivity supplement in the study directory. After the public deposit, K calibration and S2 parameter lock, run the following command on the H200.

```sh
python -B errata/temmler-roundoff.py --study /path/to/dca_am_20261202
```

The adapter accepts exact agreement or the three documented pairs of binary64 encodings. It checks the rest of the fit, the archive, the issued forecasts, the K receipt, the method lock and all original source digests. The original score function receives the actual locked H200 parameters. A separate reconciliation receipt is written before access to the remelting study. This is a post-deposit execution erratum for the retrospective extrapolation sensitivity.
