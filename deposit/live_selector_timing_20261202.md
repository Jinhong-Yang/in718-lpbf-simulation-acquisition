# Live H200 timing of paired fixed-budget selectors

Development supplement prepared on 2 December 2026 before public protocol deposit. The historical PPO and supervised-regression heads use their common development-selected seed 12007. The experiment measures online wall time and the distance between forecasts. Independent physical test campaigns, real K calibration scores and formal synthetic test scores each remain at zero at the time of this supplement.

## Design and accounting

The timing design and its input package were hashed before execution. The same twelve frozen blocks of four target programs were presented to both methods. At each budget (two or four optical-history calls per block), the first selector was assigned by balanced randomization in the first pass. The second pass reversed the order within each block and budget. Block and budget order were independently randomized in each pass. Each selector chose its own locations from the nine historical candidates. Each chosen location incurred two fresh calculations. The second choice used the first live response. No paid-response cache was shared or shipped, and the thermal solver only received historical candidate geometries. Forty-eight target programs contributed input geometry and their already-issued common forecasts.

One resident NVIDIA H200 NVL executed 96 selector paths consisting of 48 paired comparisons. Both neural heads were loaded before timing. One warm-up at each optical history was excluded. The online clock included construction of the current block's predictors, site selection, thermal solves, and final forecasts through device synchronization. It excluded training, one-time initialization, file transfers and archive writing. A launch from the flat upload directory encountered an import error before any field calculation. The completed session loaded the original project modules from their installation directory after comparing their hashes to the timing package. No timed path was retried.

## Timings and forecast distances

| Calls per method and block | PPO mean seconds | Regression mean seconds | PPO minus regression, seconds | PPO / regression time | Same purchased set in both passes | Upper bound on absolute MAE difference, µm |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 3.60857 | 3.93159 | −0.32302 | 0.91784 | 20/24 | 0.10225 |
| 4 | 8.62845 | 8.47492 | +0.15353 | 1.01812 | 10/24 | 0.26188 |

The upper bounds in the table round upward. The MAE bound is the equally weighted mean absolute distance between the two issued forecasts, applied to an arbitrary shared target array. The actual direction and size of the MAE gain require target responses. Relative to the common forecast, mean absolute changes for PPO and regression were 2.72939 and 2.82551 µm at two calls and 3.32031 and 3.30582 µm at four. The historical acceptance gate adopted the update on all 384 program evaluations, counting the two methods, two budgets and two passes. These repeated evaluations cover 48 unique programs. This gate is separate from the uncertainty-based M6/M7 rule.

The signed time differences attributable to the timed thermal segment were −0.32336 and +0.15298 seconds at two and four calls. The corresponding differences in all other timed work were +0.00034 and +0.00055 seconds. In the two-call comparisons, the two blocks where the chosen location differed accounted for the average time saving. On the 20 same-location pairs, PPO averaged 0.02906 seconds longer. On the four different-location pairs, it averaged 2.08342 seconds less. Timing uncertainty was summarized descriptively by resampling the 12 paired blocks 5,000 times with both passes retained together (seed 2026120218). The middle 95% of resampled mean differences occupied [−1.01412, +0.05109] and [−0.87820, +1.26222] seconds. Both intervals concern this H200 session and these blocks.

At the pre-existing study price of 0.00616667 µm per second, the observed time cost difference (PPO minus regression) was −0.001992 and +0.000947 µm-equivalent. Subtracting that cost difference from the unknown PPO accuracy gain (regression MAE minus PPO MAE) bounds net gain in [−0.10026, +0.10424] and [−0.26282, +0.26093] µm-equivalent, rounded outward. The two budgets admit net gain of either sign.

## Reproduction and provenance

Across 288 freshly paid history calls, six of nine candidate sites were selected. Thermal work accounted for 590.959 of 591.445 measured online seconds. All 96 ordered paths matched the previously issued paths, including their ordering. The largest change from the earlier reference archive was 0.007401 µm in a purchased field and 0.000242 µm in a final forecast. A CPU reconstruction from the actual live field responses matched the 96 GPU-issued forecast sets to within 2.85 × 10⁻¹⁴ µm. The two passes reproduced forecasts to within 0.000096 µm. Completion was recorded on the H200 at 07:39:38 UTC.

| Artifact | SHA-256 |
|---|---|
| Frozen timing design | 63942a132fc45ccd515088b9b1d641e58c8729c45a021bafcc7c14ed855e0b2a |
| Worker and input package | f5f41974ebe5ec62005f8f6d822bb2779d06010f0722842bfacf71778544dd70 |
| Remote file manifest | 1ba419f55a2ee0bdbd7670e1ee97410ab76903a1f64b32393472d4b9604e8beb |
| Remote result archive | 6137c68b58a650f839392a7bb82375b9d608e86d6bd3c7b20df734dd141a5d90 |
| Local comparison code | 06a48165c0e96e1dd38503c9017f7321961f75a12b6e330c79084f3e49ec0cb8 |
| Paired budget summary | 773168ce81f72952c137ca7301e62fb11a88fa2893af3f3106544a38fc7f26c4 |
| Verification and detailed provenance | c29153d62e5f99e974650ee4f15670846d22eac5d8d7d9640c64b56be6df270c |
