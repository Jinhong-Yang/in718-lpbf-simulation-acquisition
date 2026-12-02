# Simulation acquisition for IN718 laser powder bed fusion

Hyojin Park and Jinhong Yang

The registered version is identified by the Git tag `protocol-v1` and [Zenodo DOI 10.5281/zenodo.24737467](https://doi.org/10.5281/zenodo.24737467). The Zenodo deposit includes a Git archive of this tag. Its ZIP comment contains the full Git commit identifier.

This repository collects the protocol and reproducibility materials for a study of when purchasing an additional thermal simulation improves the prediction of cross-sectional melt depth. The operative protocol defines the zero-purchase comparator, the correction and adoption rules, and the matched-budget comparison of PPO with non-RL acquisition.

## Protocol and files

- Read the [operative protocol](deposit/protocol_v1.md), the [scope amendment](deposit/protocol_scope_amendment_20261202.md), and the [results already known before deposit](deposit/development_results_known_before_deposit.md) together. The amendment records the withdrawal of external independent validation before any independent campaign data were received.
- [Deposit files](deposit/) contains the 20 original files prepared for Zenodo. The [SHA-256 manifest](SHA256SUMS) verifies their exact bytes. It can be checked from this directory with `sha256sum -c SHA256SUMS`.
- [Scoring source and numerical checks](source/README.md) provides the unpacked contents of the scoring archive for browsing. Its [internal manifest](source/SHA256.json) identifies the original files. The source README lists the CPU checks and the additional inputs required for formal scoring.

The research plan requires public protocol registration before the first physical K calibration score. The protocol names the identifier reserved for that registration. The separately documented development results use previously exposed physical panels or controlled simulations. The independent physical endpoint has zero campaigns. The separate AI-Hub analysis uses eight past observations, one same-day observation and weight 0.5. Its source records are held locally.
