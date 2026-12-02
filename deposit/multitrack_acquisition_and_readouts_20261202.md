# Multitrack purchase uncertainty, separate line anchors and paired reporting

2 December 2026. This pre-deposit supplement declares the S3-a implementation choices and development checks available before generation of new target fields. Public K calibration scores, the official 2025 G−1 and registered synthetic campaign scores remain at zero. Independent physical test campaigns remain at zero.

## Purchase before calibration

The mature multitrack update assigns each of three station shifts to all 45 tracks. Each purchased site supplies two optical histories. The 1100 and 1105 priors have different mean response vectors. Their history-specific station means were projected from 42 previously computed development geometries using the archived qualified Matérn kernel (length 0.65 and ridge 0.005). None of the nine candidate positions coincides with a training geometry. Both sources retain the archived 54-channel nuisance covariance and use the same 512 Gaussian innovations. Their actual nine-site purchase responses are reserved for applying a selected action.

The primary quote uses the original multitrack currency conversion of 1/162.162 µm per H200 second and the historical candidate experiment's median time of 12.33102 seconds for the two histories under 1100. This gives 0.0760414 µm per site. M7 pays two quotes per site. Later comparisons report measured standalone run times alongside the pre-purchase quote. The five price settings for the input diagnostic are zero, half the quote, the quote, double the quote and the historical 0.5 µm per site. Original PPO and supervised controls retain their original acquisition parameters.

The S3-a common offset is additive with scale one, as in work order §4.1. S3-b uses the proportional scale. With the nominal acquisition parameters κ=t=1 and B=E=σ, the adverse offset is attained at one of the two endpoints. For each candidate response draw the lower bound is min(mean |Δ−σ|, mean |Δ+σ|)−3σ. Average its positive part over the 512 draws before taking the minimum across source laws for M7. Deployed multipliers use the exact complete shared-offset breakpoint set.

NVIDIA H200 NVL computed 1,104 expected positive bounds for 46 designs in 12 blocks and two source laws. At 5% of the 2022-corrected reference depth (σ=8.2070–9.7872 µm) all nonzero designs had zero expected positive bound. M6 and M7 chose zero purchase in every block at all five prices. At the primary quote, the synthetic prior's source-specific purchases can first become profitable as σ falls below block-specific cutoffs of 4.4918–5.8471 µm for M6 and 3.7728–5.1720 µm for M7. For each synthetic world the production algorithm uses its own F-fitted mean to set σ.

A diagnostic ablation retained the measured price. With both penalties removed M6 and M7 purchased in 12 and 12 blocks. Leaving only the common offset produced purchases in 12 and 8 blocks. Leaving only the residual penalty also produced purchases in 12 and 8. Both penalties together produced zero purchases. Across 552,960 nonzero design/source/draw combinations, the largest signed joint bound was −1.7109 µm. These terms are correlated integration evaluations. The sign of a measured correction requires a test outcome.

## Independent line readout and common wall clock

The work order calls for exploratory multitrack anchoring on single lines from the same campaign. The pad-only generator did not specify these auxiliary observations. For S3-a, simulate one separate sweep of the identical scan program for each of the four program geometries. Read all three sections along each line. The exploratory anchor datum is the mean over these twelve sections. The zero-purchase proxy and the F-fitted linear adjustment are evaluated at the corresponding first-track covariates. The published campaign correction supplies its three station shifts at these coordinates. Center the pad correction by the mean predicted line shift, and anchor its baseline by the mean of measured line minus proxy, which preserves the mean anchor exactly. The finished pad's first-track response never enters this anchor.

For an isolated line the synthetic response follows the S3-a equation at the first-sweep covariates with its separately simulated physical depth. Its world κ, campaign β, physical source, atmosphere, optical history and empirical plate template match its parent pad. Within a campaign the residual indices of the four lines are drawn separately from the pad on a fixed role-specific random stream, jointly over the three sections. The doubled test offset is paired for both line and pad. These shared discrepancies specify a synthetic transfer assumption. Physical line-to-pad transfer requires independent evidence.

The same synchronized H200 wall timer covers standalone direct 1100 runs, actual candidate purchases and the six G1 reference batches per pad program (three winds and two histories, six source–attenuation pairs per batch). In a pilot on the preexisting c0 geometry, 20 calls reproduced earlier nominal fields within 0.00760 µm. Across 108 source/atmosphere/section pairs, all absolute differences between a separately simulated line and the first track of the finished pad were below 0.01 µm (maximum 0.00935 µm). Two standalone 1100 histories on this geometry took 10.651 seconds for M9, six full G1 reference batches took 38.930 seconds, and six isolated-line batches took 0.436 seconds. A separate two-history candidate timing took 9.511 seconds for 1100 and 19.012 seconds for both laws. These prices describe one historical geometry. Measurements across the 48 target programs follow their scheduled generation date.

## Synthetic outcomes and reporting

Each world fits its pad baseline intercept and track/gap/section structure on two F campaigns. Common weights are equal across programs, sections and tracks. Each method's reliability uses the two F campaigns. Four K campaigns set the maxima. M7 calibrates one maximum over its two source scores. Predictions for the pad are committed before revealing any test line, then M2 and M8 are committed after the line-only release, before any pad outcome is compared. The implementation also returns M0, M1, fixed/random/greedy/GP and paired PPO/supervised controls at identical budgets, simulation-only M4, modular discrepancy-GP M5, direct and certified M9, and post-release same-budget oracle headroom. The M5 modular GP uses the F measurement minus nominal simulator residual, with the archived geometry kernel and a per-coordinate discrepancy variance. Its 46-design value of information uses expected absolute loss and a per-site price. Every M4 evaluation pays for the full G1 reference and its candidate calls. M9 pays its direct target invocations.

Six analytic multitrack exercises included a full generator-to-scoring run, positive certification, off-event harmful updates, a conflicting second source, zero acquisition, and changes confined to the test or line information. The checks compared 165 general-multiplier cases with the original exact enumeration. An interior offset was more adverse than either endpoint in 44 trial-multiplier cases. No held synthetic or physical outcome entered the fixtures.

The reporting code requires both complete 1,800-world panels and the public gate. Each cell retains all 50 assigned worlds in its completeness count. Ratios of sums are used for oracle recovery, with zero denominator reported as undefined. Use 2,000 paired bootstrap replicates of test block crossed with unique physical source, and compare the registered ID mixture to joint seven-role equal-source reweighting in S3-a. The single-track grid has only two source clusters. Its clustered intervals are descriptive. The multitrack comparison with 2025 uses the five common four-call selectors, the same archived historical deployment gate, and both pooled-plate and lag-specific ranks. Outcomes remain conditional on the generator. AI-Hub remains domestic at eight previous and one same-day observation, with weight 0.5.

## File commitments

| Relative file | SHA-256 |
|---|---|
| s3/multitrack_acquisition/prepare_prior.py | 74d234678b6cbfb1dcfce874b7f3f392ed2b9f26c238972339221476348236e8 |
| s3/multitrack_acquisition/h200_prior.py | 49154c154562fa67794f12d5d790038075d2ec52ad73ed0a504b4c12e6a0e82b |
| s3/multitrack_acquisition/decision_prior.py | 54bbcfaf1a3a824155c3c4f0170a10c6a75f0ca949ce03e95a6c812d70a283a7 |
| s3/multitrack_acquisition/prior_design.json | 6a731f9bebeeb65e2dd0e31b9016df31cd66d430a988d99580b46abe783733d4 |
| s3/multitrack_acquisition/results/prior_manifest.json | ddb82e306b396b2bb85ae045c0bfa8343489fa113abaa0d21cb8cd612abdd2ab |
| s3/multitrack_acquisition/verify_prior.py | 22c3e7aa2e7d407c00ac725735065a2db91ae36d56053fdfe1c7eef33d1c8d64 |
| s3/multitrack_acquisition/verification.json | 83f1317af519edef4e1ac7886962abf1ff67b5fc5a2cbd918ba0a9ef64802e4d |
| s3/multitrack_acquisition/uncertainty_components.py | d3df16f3b7b6ae8cd454923e6f8dce41e11736ee84e2862cc77d06bb5b6a62cd |
| s3/multitrack_acquisition/penalty_verification.json | 40586aaadc4a7145a28497a4ebea3442ff7b9a3a2d5f23689a88430d2263aae6 |
| s3/multitrack_readouts/prepare_readouts.py | 162f623e0915c24bfd0e6a1e4cc785935a9377ccc365dcab5ba4432d583665e6 |
| s3/multitrack_readouts/h200_readouts.py | 7d77c5ac288be9451094ef0cc7fb5c2c6e4cc989d8ed71f7b653dd00baf6a306 |
| s3/multitrack_readouts/readout_design.json | f5465c87124c6da6e14956b238465a11beecdf841770e6f6a1812e7a4eb3c0c5 |
| s3/multitrack_readouts/pilot/readout_manifest.json | 06a177094761966a83c6f13890fff09c0f9b20100ed76c05c8960ebe2de0204a |
| s3/multitrack_readouts/verify_pilot.py | 97d9b6cd504afe4e460bc25880b54997e5ba3ccb04bc4653a9f14c3c7c3ae1c7 |
| s3/multitrack_readouts/pilot_verification.json | e6c9e79c460f88d7846ff0b21d670ef26e5430e3bdb29b4130b0a18ae398ec7c |
| s3/multitrack_world_inputs.py | 2922b30c50bf4436e26af4f164cbaf12f5c531166647175c745141ca6e8866cd |
| s3/multitrack_world_methods.py | 128c0332fbd147fbc5ec3181d91c9d144afbdbe1a9d9b518a11ca2634f566fdd |
| s3/run_multitrack_worlds.py | cf93466ab9dd30b79f76f35477a66521ef3fcc531baf954585aa7fdf74975f00 |
| tests/check_multitrack_worlds.py | 58aef4954d1e77815f5acd57898f60a4e4ad121df28964c4272d7552b8d49206 |
| tests/multitrack_world_fixture_receipt.json | ac37dca68daab1cc930d4d09412776a909a43d9b863f6a1e6969a21499c69766 |
| s3/summarize_worlds.py | f6cd7fe4ecabcdfe3ed8764d29aa21dc2092cc5df40d5d4959b1094785146555 |
| tests/check_s3_reporting.py | 9943ef3664e66c6f6632b099ad2ab6ecef1cd25d123081d5c1fca6acc1481e79 |
| tests/s3_reporting_fixture_receipt.json | c4c85e2af94334a215a76377ddc3798ef5db74005b7b1dde7ca7a219b8669fc9 |
