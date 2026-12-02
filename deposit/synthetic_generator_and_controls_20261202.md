# Synthetic generator, matched selector predictions and G1 source purchase measurements

2 December 2026. These development results were available before public deposit. The simulation jobs described here used the NVIDIA H200 NVL. The two field archives were verified against the file hashes printed on the server. No K depth score, retrospective 2025 gate, or registered synthetic test outcome was calculated. The separate AI-Hub analysis retains eight historical and one same-day observation and weight 0.5.

## From measured development residuals to synthetic campaigns

The 2022 campaign supplies the multitrack generator with an equal-plate reference offset of 12.54846 µm and an offset scale of 13.39803 µm. The reference includes the fitted 2022 offset and structure. The additional mean and scaled structure in the printed S3-a equation are both retained. The native section maps are interpolated by position divided by scan length with constant endpoint extension. The equal-plate projected residual mean is removed once. Each synthetic campaign samples a plate and then contiguous circular track blocks of length four for BP2 and three for BP3. The three sections share indices, while the four programs draw their tracks separately. No empirical result outside the two development plates enters the multitrack residual generator.

Single-track F supplies a fractional offset unit of 0.042112 and a mean absolute residual of 5.23590 µm after removal of the fitted linear structure. Nine of 36 grid conditions satisfy the registered domain rule. One of the nine provides the anchor, eight form the in-domain non-anchor set and 27 are reported as stress. Development and test share the 36 process inputs in the prescribed design. Both nominal simulation fields are available at all those inputs in synthetic F. An additional zero-marginal-call predictor reuses the F map. The registered M9 direct benchmark charges 36 source calls and reports its timings. A generated nonpositive F measurement that precludes fitting log depth is retained in the denominator accounting, with its own status.

Each world draws one shared κ, with independent offset and residual seeds for each of its two F, four K and one test campaigns. Doubling the test offset reuses the latent state and the residual draw. Fourteen analytic role checks reproduced the printed equations to within 1.2 × 10⁻¹³ µm. In three analytic single-track test runs a change confined to test inputs left the F fit, four K scores and all pre-anchor predictions identical. These are code fixtures. Formal synthetic coverage, harm and recovery will use the registered worlds after G−1.

## Matched PPO and supervised controls

The archived GP and trained position-selector heads issued predictions on twelve four-program blocks before measurement or generation of their target thermal fields. There were 46 candidate designs per block including zero, for 552 design values. Each used the archived surrogate and 512 common-random draws. Thirteen selectors at the two- and four-history-call budgets produced 312 paths. Both histories at the same site count as two calls. The five matched position-head seeds are 12007, 13009, 14009, 15013 and 16001. The earlier checkpoint selection supplies primary seed 12007. The work order's three original historical PPO seeds are tracked separately.

For seed 12007 the two selectors purchased the same set in 10 of 12 blocks at two calls and five of 12 at four calls. Across the five paired seeds the counts were 52/60 and 27/60. For identical outcome coordinates and weights, the mean absolute difference of the issued predictions bounds the absolute difference of their MAEs. The bounds under equal block weights were 0.10222 and 0.26187 µm at the two budgets. With the issued test-block frequencies the bounds were 0.10041 and 0.26377 µm. These quantities contain no test outcomes. The old four-program control check reproduced 46 prior values within 7.2 × 10⁻¹⁵ µm and the archived gated predictions within 0.000125 µm. The prior design favored one site in two blocks and two sites in ten. Its expected utility is a property of the archived GP and quoted price.

## Separate G1 source purchases

Thirty-six standalone H200 invocations cover nine historical candidate sites, two optical histories and two G1 sources. These sites are disjoint from the 48 new programs and four retrospective gate programs. The nominal flow was 3.226883562 m/s, the attenuation was 0.164200309 and the spot diameter was 72 µm. The ultra-grid time step was 9.375 µs with 81 lateral readouts. Within the 18 matched pairs the order of the two source runs was balanced. Solver time includes source construction and synchronized all-time boundary readout.

The 2,430 paired coordinates gave a mean absolute source difference of 1.92275 µm, a maximum difference of 8.50904 µm and a maximum change in sectionwise odd-minus-even contrast of 5.13119 µm. These coordinates are outputs of the nine input geometries. The total synchronized solver time was 249.070 seconds and the median call took 6.776 seconds. The two histories at a site took 10.156–17.361 seconds for 1100 and 20.444–36.685 seconds for both sources. The ratio ranged from 1.901 to 2.240. The same-setting pilot replay discrepancy was at most 0.00756 µm.

The archived shift update was applied to the purchased source fields at all 552 block/design combinations. For each paid combination the 1100 and 1105 updates share the selected sites and interpolation weights. The median block/action mean absolute difference was 0.63634 µm and its maximum was 1.71354 µm. Under this common design and unit multiplier, replacing the 1100 update by the equal-source mean can change block MAE by at most 0.85678 µm. Joint approval and different site designs may change which prediction is deployed. Same-clock M9 timing on the target programs remains a separate comparison.

## Reproducible inputs and outputs

The candidate and control manifests contain SHA-256 hashes of each original H200 result file. Source-update verification commits the two-law prediction arrays and per-action table. The following checksums also identify the generator, numerical checks and issuances used in this record.

| Relative file | SHA-256 |
|---|---|
| s3/prepare_generator_inputs.py | 9d6ed0f55652daf1b2729806a8d1c4ac3bb2c4169923ea82b5a72274ede31971 |
| s3/generator_inputs.npz | a9e5f74fde5c59cce199be7d65c2cea0b8965fc7d70cccac509eda887d3d2e55 |
| s3/generator_inputs_lock.json | 9d7d7bb81ac11bcbdf6f574daec8d9f6945f900a8421d4007a60da83223fa72a |
| s3/world_generator.py | c1cd6ca95d50b6465a9e3de6d61c8fbcb0702cadba4921eca9a72a834a4a1d36 |
| s3/single_world_methods.py | d6a5493a77dbf46d6aabe1b1966fb7cd8710d91d4fd1b1d0442c039ff0a95d9c |
| s3/run_single_worlds.py | 799de9041fbc53e9b8159662e7d77f77438ca00ae16e9b24be62fd87294bce0f |
| tests/check_s3_generator.py | 24847b80ab758711629b8bb4e15fe503cecbbb6043cffb8bb2cf5a9ea5b69fe2 |
| tests/s3_generator_fixture_receipt.json | 804e50beaecdfe95d3294be4b098a6bedb854e92b3968c69cb100980301e6fdf |
| s6/prepare_control_inputs.py | 9eacba6f8ec316dc3481a950d5e83af48ce780d51951be232e33d680bf1e7f3b |
| s6/h200_control_forecasts.py | 81f06c7021c9a174b25184526ecb8a3e08825b592e2440335f53dab3853e05d0 |
| s6/verify_control_forecasts.py | 35bc8dd538861186b1d8f02a2a7d0ae7ed6e535985766723cf1e8a7fcbd39ed8 |
| s6/synthetic_controls/control_design.json | 4cb9bed09531b00edbccedc3838a52607a5ae968ca147b73a53aa213048e238e |
| s6/synthetic_controls/results/control_manifest.json | 8b5aebb3ef96ca7025af35a198b68da083f6204e0353068a0c3b524c1397015b |
| s6/synthetic_controls/matched_forecast_distance.csv | be4d38f5eb44ce2de3a5dd18893c2ae9263bd3e02a1b65af549922ad67574972 |
| s6/synthetic_controls/verification.json | 4f9e73bd79214b8c84d1a24ba3d59f704c633ca00c708d60d01f34a5424b1b28 |
| s3/candidate_fields/prepare_candidates.py | b13daf7db9d956bfb8b648f592b784894def61b453a7a9e304ff829ee05610ae |
| s3/candidate_fields/h200_candidate_laws.py | 6afc29b0840209dc6b68bd769a3717d36f056f3226d812d063101b0578a4e68b |
| s3/candidate_fields/verify_candidates.py | 06b516adfbfb3d1fd18064d369aa6c985b49c6e3f9af2039325f9ad780e2a8f9 |
| s3/candidate_fields/project_candidate_laws.py | c7ce5239f6acd2d1d29f4cdbe84e902fd9bc8f4998d59bab1fb82861b4c53044 |
| s3/candidate_fields/candidate_design.json | bba127eda32907fe538bbdc77187f43d47160bae3f4370a4f9bfc4543b9d6a1c |
| s3/candidate_fields/results/candidate_manifest.json | 8c5bd4f4b356da0a8c972bb000ff71c8df8d3a24484f42ee3d69f2a2baa65c8c |
| s3/candidate_fields/verification.json | 862f42141c5370767da38f9a87e3f117be9076aa21e64f0e4d8cc78cd1b35b25 |
| s3/candidate_fields/source_update_verification.json | 3b0bc98711b702e2be5d4935341997e512bfcab22215dd9cc13685a4c50ffc40 |
