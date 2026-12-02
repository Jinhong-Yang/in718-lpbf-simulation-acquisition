# Retrospective physical panels and hatch decisions

2 December 2026. Implementation choices and input-only development replay before public protocol deposit. The experiment uses the 2025 bare plates, the FLaMI pad and the Florence campaign as previously exposed observations. The independent physical test denominator is zero. Real K scores, the one-time G−1 and the revised S2.4/S5 physical scores are pending.

## 2025 and FLaMI

After public deposit, G−1 and the calibrated method lock, issue both the archived common baseline and the 2022 bias/structure adjustment with every archived correction. Freeze these forecasts before rejoining the exposed observations. Apply the 2022 fit to chronological track, preceding laser-off time and longitudinal section coordinate. In 2025 report the six individual plates and their equal-weight mean across two lag settings. Retain the G−1 tables for coherent reference-state gains, break-even offsets and necessary shift sizes. The three plates at one lag share a program. In FLaMI use the archived center section at 2.42 mm and the three previously locked longitudinal positions on track five. The original FLaMI transfer uses the local transit window. Report both equal-coordinate weighting and equal-section weighting, and the two individual sections. One pad supplies all eight coordinates.

## Florence input replay and anchor transfer

The archived H200 study used three candidate hatches per coupon and five chronological sweeps. An input-only CPU replay verified two reference fields and 150 archived coupon fields. For 25 recipes and three hatches the maximum absolute difference from the archived common overlap forecast was below 0.000001 µm. The three first-sweep depth forecasts for the same recipe and the three different candidate hatches were identical. The study used no Table 6, 8 or 9 measurement during this replay.

Use the historical 2 mm program, center at 1 mm, two optical histories, double mesh, assumed return delay 0.75 ms and 170 °C. Carry forward its observation of the depth at intersections of neighboring transit-window contours. M0 is the archived common overlap depth. For M1 apply the additive 2022 adjustment to that observable. The reported depth averages four adjacent-pair intersections. Giving each endpoint of each pair half its weight gives mean chronological track 3, and mean preceding off-time 7/8 of 0.75 ms. This is a transfer convention for overlap regions. Retrospective depth scoring will show its consequences.

For the Table 6 line comparison, project the same archived zero-call centerline adjustment onto the first chronological track. Its transit window ends before the second sweep starts. Use the first-track peak over the five archived near-center offsets and the same reference subtraction and common projection used by the historical overlap forecast. Apply the 2022 structure at track 1, zero preceding off-time and the same 1 mm position. After locking the before-anchor forecasts, estimate one additive campaign offset as the mean of the 25 Table 6 line depth residuals, giving each recipe equal weight. Use it to adjust M1 across the 75 overlap regions. This defines exploratory M2 and assumes transfer of the mean line discrepancy to neighboring-track overlap. Previously measured line and overlap depths are different observables. With zero multitrack K units M8 falls back to M2. Its incremental decision changes are structurally zero. The ellipse comparator uses the measured depth and width separately for each recipe.

## Continuous decision thresholds

After S2.4, compare M0, M1, M2, M8 and the ellipse by choosing the widest passing hatch at 90, 100 or 110 µm or holding the recipe. Freeze choices as functions of threshold before the new S5 outcome join. Report all thresholds from 42 to 48 µm, including exact equality at the endpoints, and recipe-level detail at 42, 45 and 48 µm. For continuous reporting use the combined observed and predicted breakpoints. Depths equal to a threshold pass. The first interval is the singleton 42, and all subsequent intervals are open on the left and closed on the right. Integrated summaries weight intervals by length. Thresholds and neighboring regions do not increase the number of physical campaigns.

Apply both the depth rule and the joint 20% overlap-width rule. The predicted width gate uses the measured Table 6 line width for each of the 25 recipes. The observed reference width uses Table 8 only in grading. Count exact choices, infeasible positive choices, false holds, overly wide and overly narrow choices separately. Record choices changed relative to M0 and to the method's own comparator. For the latter, report recovered exact cases, lost exact cases and changes between two incorrect choices. The optional keyhole endpoint remains unavailable.

Five artificial recipes checked the offset equation and both width rules in 1,560 threshold-method comparisons at breakpoints, immediate floating-point neighbors and interior thresholds. In a separate generated case, changing from eight equal coordinate weights to two equal section weights changed the sign of the FLaMI-like gain. These numbers describe arithmetic checks. No retrospective performance endpoint was scored. The first real join requires the public DOI, the completed G−1 calculation and the locked parameters. The domestic AI-Hub history and same-day sample counts remain eight and one with weight 0.5.

## File commitments

| Relative file | SHA-256 |
|---|---|
| s2/florence_overlap_inputs.py | e708e7fbbbaf19e10578b109b202a3a39b7ffa83e434ae64c9f52cbcc637cd2c |
| s2/florence_overlap_inputs.csv | 6299b0871fff59e5ef40378fcaf1e827fd91549dcd6583e7d77246ec18ff9aa6 |
| s2/florence_input_replay.json | 2d4e93b3ba7807fb158087270c704a7295fb9720f917acc4921dea01df26ee69 |
| s2/florence_retrospective.py | b5e51cbda664295e554dd33d70fa0190062d842de105245eb18a61d16e672411 |
| s2/retrospective_track_panels.py | ad2db9d6a73d127049d8d8be249dedc7d2f0ffecaf536cba89ec398838293249 |
| s5/score_hatch_interval.py | 0be5f5fa16718d8d062a5b224872190a041f0300d38cea2debe6c9e5473f49d2 |
| tests/check_retrospective_track_panels.py | 56c7c91b1b3998cd8e8e5b2f6f7a87a43d5cff8adea091b9dabbc4ff59172f5c |
| tests/retrospective_track_fixture_receipt.json | 1e88c4a0d46702cc10aa80968453ac01a71038ab2789a37aa9cc7d185ceb024f |
| tests/check_florence_and_hatch.py | 8de2fd9fb0ef66fe58a7f3111181b85acc3ac3b4b2718ef9f49056ec579b1b8e |
| tests/florence_hatch_fixture_receipt.json | c4ea770fc1f9e5e667c60318b3ac399f84aa6bea4cf7ae1717043f42c730cc0a |
