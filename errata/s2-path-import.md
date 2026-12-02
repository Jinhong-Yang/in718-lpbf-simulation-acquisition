# Execution correction for the 2025 and FLaMI retrospective panels

During the first S2 retrospective run on 2 December 2026, the driver wrote the 2025 and FLaMI forecast table. It then raised a Python `NameError` while preparing the issuance receipt, before the subsequent statement that loads measured depths for evaluation. The receipt needs `Path(__file__)` to record the hash of its own driver.

The [one-line patch](s2-path-import.patch) imports `Path` from the Python standard library. The released driver has SHA-256 `ad2db9d6a73d127049d8d8be249dedc7d2f0ffecaf536cba89ec398838293249`. From the protocol repository root, `git apply --check errata/s2-path-import.patch` checks applicability, and `git apply errata/s2-path-import.patch` applies the change to a working copy.

For the H200 continuation, the corrected driver runs as a sibling copy. The run records the hashes of both drivers and of the pre-existing forecast table. Its write-once table routine requires identical forecast bytes before releasing the measurements for scoring. K calibration, the one-time G−1 gate and the calibrated parameter lock retain their original receipts.

The registered source is retained at [protocol-v1](https://github.com/Jinhong-Yang/in718-lpbf-simulation-acquisition/tree/protocol-v1) and in the [Zenodo deposit](https://doi.org/10.5281/zenodo.24737467).
