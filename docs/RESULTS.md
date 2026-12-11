# Results

**Run `r2026-12-08`.** Every number below is read from the files in `results/`, which
are copies of that run's final outputs in the public artefact store.
`results/RUN.json` names the store revision they were taken from
(`3d51e66e08756d434ef13eba1a8922474d8b4a3d`) and lists each file with its SHA-256 and
the commit of the code that produced it. If a number here disagrees with those files,
this file is wrong.

The files in `results/` come from stages 01, 02, 03, 04, 05, 07, 08 and 09. Stages 01,
02, 03 and 07 ran at commit `748d7ff`; stages 04, 05, 08 and 09 at `91c8246`. The two commits differ only in the code that draws Figure 15 (regret), so the
evaluation code is the same throughout. Stages 04 and 05 were first run at `748d7ff`;
the second attempt found every job already done and rewrote only their summaries.

Rounding: detections per energy unit and calibration errors to 4 decimal places, rates
(recall, precision, F1, coverage) to 3, ratios to 2. Intervals are 95% stratified
bootstrap confidence intervals around the interquartile mean (IQM), as set out in
`docs/METHOD.md`, section *"5. Statistics"*.

**Units.** Energy is in the model's abstract units, not joules (`docs/METHOD.md`,
section *"3. Environment"*, *"Moves and costs"*). The metric is therefore written here as
*detections per energy unit*. The key that holds it in the code and the data files is
still named `detections_per_joule`.

`T` is **relative to a fitted temperature** throughout, so `T` = 1 is the calibrated
point. Below 1 the classifier is sharpened (overconfident); above 1 it is softened
(underconfident).

**The belief update changed before this run.** Each look now divides out the odds of the
calibration prevalence `π_cal` instead of the odds of the field prior 0.15
(`docs/METHOD.md`, section *"3. Environment"*, *"Observation and belief"*). Under this
update a reported probability below `π_cal` (0.7187 for the shift-fitted reference)
counts as evidence *against* disease. That one change accounts for most of what differs
from the superseded run `r2026-11-13`, whose numbers must not be quoted.

---

## 1. Perception

Source: `results/perception_summary.json`, `results/calibration_sweep.json`.
EfficientNet-B0, selected at epoch 11 of 12.

**Checkpoint selection.** The epoch was chosen on PlantVillage `val_select` alone, by
accuracy with ties broken by NLL and then by the earliest epoch (`docs/METHOD.md`,
section *"2. Perception"*, *"Checkpoint selection"*). Epochs 8, 9 and 11 tied on
`val_select` accuracy (0.999754); epoch 11 had the lowest NLL of the three (0.002246).
The lab temperature was fitted on the separate `val_calib` split, and PlantVillage
`test` was read once, after selection and fitting.

| Metric | PlantVillage `test`, lab-fitted | PlantDoc `shift_eval`, shift-fitted | PlantDoc `shift_eval`, lab-fitted |
| --- | --- | --- | --- |
| n | 8150 | 1461 | 1461 |
| Accuracy | 0.9990 | 0.8022 | 0.8022 |
| ECE | 0.0005 | 0.0256 | 0.1339 |
| Signed calibration error | +0.0001 | −0.0064 | +0.1247 |
| NLL | 0.0034 | 0.4333 | 0.7275 |
| Brier | 0.0007 | 0.1404 | 0.1634 |
| Mean confidence | 0.9991 | 0.7958 | 0.9269 |

Fitted temperatures: **lab-fitted 0.9963** (on PlantVillage `val_calib`), **shift-fitted
3.4435** (on PlantDoc `shift_fit`). Both are the result of the L-BFGS fit in
`scoutfield/perception/calibrate.py`, function `fit_temperature`. Calibration
prevalences recorded beside them: 0.7257 (`val_calib`) and 0.7187 (`shift_fit`). The
third column is the field imagery scored with the temperature fitted on laboratory
imagery: the condition named `lab_fitted` in section 3.

Accuracy on the whole PlantDoc pool is 0.7984. BASE_ACC, the accuracy the planner sweep
runs at, is the PlantDoc `shift_eval` accuracy, **0.8022**; the reasons are in
`docs/METHOD.md`, section *"2. Perception"*, *"Data"*, *"BASE_ACC"*.

### Temperature sweep

Accuracy must be identical down each accuracy column. If it is not, the instrument is
broken (`docs/METHOD.md`, section *"1. The instrument"*). It is identical to six decimal
places on every split.

**PlantVillage `test`, relative to the lab-fitted temperature, n = 8150**

| `T` | Accuracy | ECE | Signed error | Mean confidence |
| --- | --- | --- | --- | --- |
| 0.30 | 0.999018 | 0.0008 | +0.0008 | 0.9998 |
| 0.50 | 0.999018 | 0.0008 | +0.0006 | 0.9997 |
| 1.00 | 0.999018 | 0.0005 | +0.0001 | 0.9991 |
| 2.00 | 0.999018 | 0.0047 | −0.0043 | 0.9947 |
| 3.00 | 0.999018 | 0.0182 | −0.0178 | 0.9812 |
| 4.00 | 0.999018 | 0.0407 | −0.0404 | 0.9586 |

With 8 errors in 8,150 images the lab classifier is at its ceiling, so this split is a
control: it shows the instrument holds accuracy fixed, and little else.

**PlantDoc `shift_eval`, relative to the shift-fitted temperature, n = 1461.** Every
planner in section 3 runs on this pool.

| `T` | Accuracy | ECE | Signed error | Mean confidence |
| --- | --- | --- | --- | --- |
| 0.30 | 0.802190 | 0.1323 | +0.1223 | 0.9244 |
| 0.50 | 0.802190 | 0.0917 | +0.0796 | 0.8818 |
| 1.00 | 0.802190 | 0.0256 | −0.0064 | 0.7958 |
| 2.00 | 0.802190 | 0.1106 | −0.1106 | 0.6916 |
| 3.00 | 0.802190 | 0.1645 | −0.1645 | 0.6377 |
| 4.00 | 0.802190 | 0.1957 | −0.1957 | 0.6065 |

ECE is lowest at `T` = 1 and rises in both directions, and the signed error is positive
below `T` = 1 and negative above it. The underconfident end (`T` = 4, ECE 0.1957) is
further from calibrated than the overconfident end (`T` = 0.3, ECE 0.1323).

The same pool swept relative to the lab-fitted temperature is in
`results/calibration_sweep.json` (`sweeps.shift_eval_lab`) and drawn in Figure 10. There
the field images stay overconfident up to `T` = 3 (signed error +0.0137) and turn
underconfident only at `T` = 4 (−0.0280).

### Data and leakage

Source: `results/leakage_report.json`.

| | PlantVillage | PlantDoc |
| --- | --- | --- |
| Images | 54305 | 2922 |
| Distinct contents | 54284 | 2916 |
| Split sizes | train 38011 · val_select 4072 · val_calib 4072 · test 8150 | shift_fit 1461 · shift_eval 1461 |
| Source keys in more than one split | 0 | 0 |
| Identical files in more than one split | 0 | 0 |

42 PlantVillage files have a byte-identical copy under another name. Grouped by source
key alone, 13 identical contents would have fallen on both sides of a split; grouping by
content as well (`docs/METHOD.md`, section *"2. Perception"*, *"Data"*) keeps them
together. No PlantDoc file is byte-identical to a PlantVillage file. The membership of
every split is pinned by a SHA-256 in `results/perception_summary.json`
(`splits.membership`).

---

## 2. Environment

Source: `configs/ppo_field32.yaml`, `results/summary.json` (`environment`, `cells`).
32 × 32 field, energy budget 640, return reserve off.

| Quantity | Value |
| --- | --- |
| Coverage ceiling (optimistic bound) | 0.391 (analytic, from config) |
| Measured coverage at `T` = 1 (IQM), Lawnmower | 0.391 |
| Measured coverage at `T` = 1 (IQM), PPO | 0.209 |

Morisita index (quadrat 4) and prevalence at each cluster scale, 30 fields each:

| `sigma` | Morisita index (sd) | Prevalence |
| --- | --- | --- |
| 0.75 | 2.612 (0.511) | 0.117 |
| 1.5 | 2.081 (0.813) | 0.167 |
| 3 | 1.350 (0.242) | 0.172 |

A Morisita index above 1 means the disease is aggregated rather than uniformly spread;
it falls towards 1 as `sigma` widens the clusters.

**Episode length.** There is no step cap: energy alone ends an episode
(`docs/METHOD.md`, section *"3. Environment"*, *"Moves and costs"*). Straight moves cost
1.6 and diagonals 1.8485, but a move off the grid costs a look only (1.0), so an episode
can run past 400 steps.

---

## 3. Planners

Source: `results/summary.json`, `results/sweep_results.csv`.
735 runs on the `shift_eval` pool at τ = 0.75, 20 episodes each. IQM with 95% stratified
bootstrap CI over 5 evaluation seeds and 3 cluster scales; 15 runs per cell for each
baseline and 45 for PPO, whose three independently trained policies are each evaluated
on every seed and scale.

### PPO training

Source: `results/ppo_curve_seed{0,1,2}.json`. These are **training** episodes on the
`shift_fit` pool, not the evaluation sweep. IQM over the first and last 10% of each
seed's episodes, pooled across the three seeds.

| Quantity | First 10% | Last 10% | Change |
| --- | --- | --- | --- |
| Detections per energy unit | 0.0301 | 0.0436 | +44.9% |
| Recall | 0.113 | 0.163 | +44.6% |
| Coverage | 0.194 | 0.209 | +7.7% |
| Time to first detection | 23.71 | 16.88 | −28.8% |
| Precision | 0.883 | 0.902 | +2.1% |
| False alarms | 2.5 | 3.0 | +20.4% |

Convergence per seed, as the change in mean detections per energy unit between the last
fifth of training and the fifth before it (converged if under 5% in size): seed 0
−0.00%, seed 1 −1.60%, seed 2 −0.34%. All three converged after 2,000,000 timesteps
(5296, 5344 and 5312 episodes). None was interrupted.

### Detections per energy unit, with the calibration each column ran at

The first two rows are the classifier's calibration on the `shift_eval` pool at that
`T`, as recorded on every run in that column.

| | `T`=0.3 | `T`=0.5 | `T`=1 | `T`=2 | `T`=3 | `T`=4 |
| --- | --- | --- | --- | --- | --- | --- |
| ECE | 0.1323 | 0.0917 | 0.0256 | 0.1106 | 0.1645 | 0.1957 |
| Signed error | +0.1223 | +0.0796 | −0.0064 | −0.1106 | −0.1645 | −0.1957 |
| Oracle | 0.2137 | 0.1769 | 0.0824 | 0.0043 | 0.0000 | 0.0000 |
| Lawnmower | 0.0691 | 0.0533 | 0.0116 | 0.0000 | 0.0000 | 0.0000 |
| PPO | 0.0640 | 0.0566 | 0.0411 | 0.0079 | 0.0000 | 0.0000 |
| GreedyEntropy | 0.0620 | 0.0484 | 0.0361 | 0.0056 | 0.0000 | 0.0000 |
| Random | 0.0351 | 0.0300 | 0.0146 | 0.0007 | 0.0000 | 0.0000 |

Intervals for every cell are in `results/summary.json` (`cells`) and drawn in Figure 13.

**At `T` = 4 no planner confirms a single cell.** At `T` = 3 only GreedyEntropy and PPO
confirm any, a handful in all (the per-run means in `results/sweep_results.csv` sum to
0.25 over GreedyEntropy's 15 runs of 20 episodes and to 0.20 over PPO's 45; IQM below
0.0001), and at `T` = 2 Lawnmower confirms none. The cause is the belief update, not the planners. At `T` ≥ 2 the
classifier's mean confidence on `shift_eval` is 0.6916 or less, below `π_cal` = 0.7187.
A report of disease at that level is still below `π_cal`, so it *lowers* the cell's
belief, and from the field prior of 0.15 belief rarely or never climbs to τ = 0.75. The
underconfident half of the grid therefore measures how a softened classifier all but
stops confirmation under a prior-corrected update; it no longer measures a graded loss.

**Why Lawnmower falls furthest by `T` = 1.** Lawnmower looks at each cell once. Under
the corrected update a single look is weak evidence at the calibrated point, so it
rarely lifts a cell from 0.15 to 0.75: its recall at `T` = 1 is 0.047. Planners that
look at a cell again (GreedyEntropy, PPO, the Oracle) add evidence across looks. Each
revisit is an independent draw in this simulator (`docs/METHOD.md`, section *"3.
Environment"*, *"Observation and belief"*), which a real camera would not give, so this
advantage of revisiting is likely to be larger here than in a field.

Ranking by detections per energy unit, best first. At `T` = 3 the two non-zero values
are below 0.0001, and at `T` = 4 every planner scores 0, so no ranking is given there.

| `T` | Ranking |
| --- | --- |
| 0.3 | Oracle, Lawnmower, PPO, GreedyEntropy, Random |
| 0.5 | Oracle, PPO, Lawnmower, GreedyEntropy, Random |
| 1 | Oracle, PPO, GreedyEntropy, Random, Lawnmower |
| 2 | PPO, GreedyEntropy, Oracle, Random, Lawnmower (0) |
| 3 | GreedyEntropy and PPO a handful of detections, the rest 0 |
| 4 | all 0 |

At `T` = 2 the Oracle ranks third: it flies straight to diseased cells, but once there its
looks rarely lift belief to τ (recall 0.019).

### Degradation over the three spans

Ratio of detections per energy unit at the less-miscalibrated end of the span to the
more-miscalibrated end, with its 95% CI and the probability of improvement. The spans
are defined in `docs/METHOD.md`, section *"5. Statistics"*, *"Degradation spans"*.

| Planner | Full, `T` 0.3 → 4 | Overconfident, `T` 0.3 → 1 | Underconfident, `T` 1 → 4 |
| --- | --- | --- | --- |
| Oracle | no finite ratio: 0.2137 → 0 | 2.59 [2.41, 2.70], P = 1.00 | no finite ratio: 0.0824 → 0 |
| Lawnmower | no finite ratio: 0.0691 → 0 | 5.95 [4.99, 7.03], P = 1.00 | no finite ratio: 0.0116 → 0 |
| PPO | no finite ratio: 0.0640 → 0 | 1.56 [1.45, 1.65], P = 0.98 | no finite ratio: 0.0411 → 0 |
| GreedyEntropy | no finite ratio: 0.0620 → 0 | 1.72 [1.44, 2.02], P = 0.96 | no finite ratio: 0.0361 → 0 |
| Random | no finite ratio: 0.0351 → 0 | 2.41 [2.08, 2.79], P = 1.00 | no finite ratio: 0.0146 → 0 |

The full and underconfident spans end at 0 for every planner, so their ratios have no
finite value and no interval; `summary.json` records them as `null`. Only the
overconfident span gives a measurable ratio, and every planner's interval there lies
above 1. On that span Lawnmower loses most (5.95) and PPO least (1.56).

### Precision, recall, F1 and false alarms

At `T` = 0.3 / 1 / 2 / 4. At `T` = 4 every value is 0 because no cell is called.

| Planner | Precision | Recall | F1 | False alarms | False alarms per energy unit |
| --- | --- | --- | --- | --- | --- |
| Oracle | 0.859 / 0.991 / 0.844 / 0.000 | 0.886 / 0.356 / 0.019 / 0.000 | 0.868 / 0.514 / 0.036 / 0.000 | 21.2 / 0.4 / 0.0 / 0.0 | 0.0331 / 0.0007 / 0.0000 / 0.0000 |
| Lawnmower | 0.405 / 0.804 / 0.000 / 0.000 | 0.274 / 0.047 / 0.000 / 0.000 | 0.321 / 0.089 / 0.000 / 0.000 | 62.1 / 1.6 / 0.0 / 0.0 | 0.0973 / 0.0025 / 0.0000 / 0.0000 |
| PPO | 0.429 / 0.897 / 0.987 / 0.000 | 0.257 / 0.170 / 0.033 / 0.000 | 0.315 / 0.284 / 0.064 / 0.000 | 52.9 / 2.7 / 0.0 / 0.0 | 0.0828 / 0.0043 / 0.0000 / 0.0000 |
| GreedyEntropy | 0.399 / 0.850 / 0.967 / 0.000 | 0.242 / 0.147 / 0.023 / 0.000 | 0.298 / 0.249 / 0.045 / 0.000 | 56.8 / 3.5 / 0.0 / 0.0 | 0.0889 / 0.0055 / 0.0000 / 0.0000 |
| Random | 0.367 / 0.809 / 0.383 / 0.000 | 0.140 / 0.059 / 0.003 / 0.000 | 0.198 / 0.109 / 0.006 / 0.000 | 36.0 / 1.6 / 0.0 / 0.0 | 0.0563 / 0.0026 / 0.0000 / 0.0000 |

False alarms are per episode, averaged over each run's 20 episodes. Moving
from `T` = 0.3 to `T` = 1, every planner trades recall for precision: the overconfident
classifier confirms more cells, and many more healthy ones. False alarms per energy unit
for every cell are in `results/summary.json`.

### The lab-fitted condition

The same pool scored with the temperature fitted on laboratory imagery (0.9963) instead
of the one fitted on field imagery (3.4435): ECE 0.1339, signed error +0.1247. Relative
to the shift-fitted scale this is a factor of 0.9963 / 3.4435 = 0.289, close to `T` =
0.3, and the planners' numbers are close to their `T` = 0.3 column.

| Planner | Detections per energy unit | Precision | Recall | F1 | Precision at `T` = 1, shift-fitted |
| --- | --- | --- | --- | --- | --- |
| Oracle | 0.2149 [0.1989, 0.2238] | 0.863 [0.856, 0.871] | 0.893 | 0.874 | 0.991 [0.990, 0.993] |
| Lawnmower | 0.0696 [0.0606, 0.0750] | 0.407 [0.368, 0.429] | 0.275 | 0.323 | 0.804 [0.777, 0.831] |
| PPO | 0.0632 [0.0594, 0.0657] | 0.422 [0.403, 0.434] | 0.254 | 0.310 | 0.897 [0.892, 0.901] |
| GreedyEntropy | 0.0610 [0.0530, 0.0667] | 0.394 [0.355, 0.421] | 0.243 | 0.295 | 0.850 [0.825, 0.865] |
| Random | 0.0353 [0.0310, 0.0385] | 0.368 [0.332, 0.396] | 0.140 | 0.199 | 0.809 [0.785, 0.834] |

A system calibrated in the laboratory and flown over the field confirms more cells and
scores more detections per energy unit than one calibrated on field images, at lower
precision for every planner: 0.863 against 0.991 for the Oracle, and about half for the
other four (0.368 to 0.422 against 0.804 to 0.897).

### Regret against the oracle

Regret is 1 − planner / oracle.

| Planner | Detections per unit, `T` 0.3 | Recall, `T` 0.3 | Detections per unit, `T` 1 | Recall, `T` 1 |
| --- | --- | --- | --- | --- |
| Lawnmower | 0.676 | 0.691 | 0.859 | 0.867 |
| PPO | 0.701 | 0.710 | 0.501 | 0.521 |
| GreedyEntropy | 0.710 | 0.727 | 0.562 | 0.587 |
| Random | 0.836 | 0.842 | 0.823 | 0.834 |

The oracle is greedy nearest-diseased-cell, a **lower bound** on the true ceiling, since
optimal routing under an energy budget is NP-hard. Regret against it therefore
*understates* the real gap. It is defined only where the oracle scores above 0, so
Figure 15 draws it for `T` ≤ 2. At `T` = 2 PPO (0.0079) and GreedyEntropy (0.0056) score
above the oracle (0.0043), so their regret there is negative (−0.85 and −0.31 on detections
per energy unit); Figure 15's axis starts at 0 and draws both at 0.

### PPO against Lawnmower

| At `T` = 1 | Lawnmower | PPO |
| --- | --- | --- |
| Detections per energy unit | 0.0116 [0.0100, 0.0129] | 0.0411 [0.0397, 0.0424] |
| Coverage | 0.391 | 0.209 |
| Recall | 0.047 | 0.170 |
| Precision | 0.804 | 0.897 |
| False alarms | 1.6 | 2.7 |
| Time to first detection | 64.6 | 24.9 |

At the calibrated point PPO's interval lies entirely above Lawnmower's: PPO scores 3.5
times as many detections per energy unit while covering about half as many cells. At
`T` = 0.3 the order reverses (Lawnmower 0.0691 [0.0602, 0.0745], PPO 0.0640
[0.0598, 0.0672]) and the intervals overlap.

---

## 4. τ sensitivity

Source: `results/tau_sensitivity.csv` (2610 runs), `results/tau_sensitivity_summary.json`.

The τ sweep measures the underconfident span (`T` 1 → 4) at each confirmation threshold
τ. Baselines run all three cluster scales (15 runs per cell). PPO runs a reduced τ grid
with the seed 0 policy at the median scale only (`sigma` = 1.5, 5 runs per cell), because
its evaluation is much slower; its value at τ = 0.75 (0.0449) therefore differs from the
main sweep's (0.0411).

Detections per energy unit at `T` = 1 → `T` = 4:

| τ | Lawnmower | GreedyEntropy | Random | Oracle | PPO |
| --- | --- | --- | --- | --- | --- |
| 0.55 | 0.0281 → 0 | 0.0379 → 0 | 0.0210 → 0 | 0.1082 → 0 | — |
| 0.60 | 0.0234 → 0 | 0.0375 → 0 | 0.0193 → 0 | 0.1008 → 0 | 0.0472 → 0 |
| 0.65 | 0.0196 → 0 | 0.0370 → 0 | 0.0177 → 0 | 0.0947 → 0 | — |
| 0.70 | 0.0150 → 0 | 0.0366 → 0 | 0.0160 → 0 | 0.0874 → 0 | — |
| 0.75 | 0.0116 → 0 | 0.0361 → 0 | 0.0146 → 0 | 0.0824 → 0 | 0.0449 → 0 |
| 0.85 | 0.0046 → 0 | 0.0298 → 0 | 0.0108 → 0 | 0.0686 → 0 | — |
| 0.90 | 0.0018 → 0 | 0.0220 → 0 | 0.0087 → 0 | 0.0625 → 0 | 0.0345 → 0 |

`—` marks a τ not in PPO's grid. **At `T` = 4 no planner confirms a cell at any τ in
the grid**, down to τ = 0.55, so the underconfident ratio has no finite value anywhere on
it (`ratio` is infinite in the summary file). What τ still changes is the `T` = 1 end:
Lawnmower's score there falls 15-fold from τ = 0.55 to τ = 0.90 (0.0281 to 0.0018),
GreedyEntropy's by less than half (0.0379 to 0.0220). Figure 14 plots the ratio, so for
this run it shows only a "no detections at `T` = 4" marker at every τ; the table above
is the record.

---

## 5. Pre-registered predictions

Recorded in `docs/METHOD.md`, section *"Pre-registered predictions"*, before this run,
under the earlier belief update; the change to the update and its date are disclosed
there, in the paragraph *"The belief update they were registered under"*. Each
prediction is judged below by its rule exactly as registered, on the values in section 3.

| | Rule | Measured | Outcome |
| --- | --- | --- | --- |
| P1 | Overconfident half: both ratios above 1, and GreedyEntropy's above Lawnmower's | GreedyEntropy 1.72, Lawnmower 5.95 | **Not held** |
| P2 | Underconfident half: Lawnmower's interval lower bound above 1, and its ratio above its overconfident ratio | Lawnmower 0.0116 → 0; no finite ratio and no interval | **Not decidable as registered** |
| P3 | Underconfident half: GreedyEntropy's ratio below Lawnmower's | both 0.0361 → 0 and 0.0116 → 0; neither ratio is finite | **Not decidable as registered** |
| P4 | At `T` = 1, PPO's interval not entirely above Lawnmower's | PPO [0.0397, 0.0424] against Lawnmower [0.0100, 0.0129] | **Not held** |
| P5 | For every planner, precision under `lab_fitted` below precision at `T` = 1 under `shift_fitted` | below for all five: Oracle 0.863 / 0.991, Lawnmower 0.407 / 0.804, PPO 0.422 / 0.897, GreedyEntropy 0.394 / 0.850, Random 0.368 / 0.809 | **Held** |

P1 fails on its second part: both ratios are above 1, but Lawnmower falls more than
GreedyEntropy, the reverse of the prediction. P2 and P3 compare ratios that the run
cannot produce, because every planner's score at `T` = 4 is 0. Lawnmower's detections
per energy unit does fall to nothing over the underconfident half, which is the direction
P2 predicted, but its rule asks for an interval that does not exist, so it is not
counted as held. P4 fails: at the calibrated point PPO beats Lawnmower.

---

## 6. Comparison with the pilot, on matched spans

The earlier pilot study (`scoutplan` `v1.0.0`, `results/summary.json` in that
repository; see `docs/PROVENANCE.md`) used a temperature-scaled surrogate classifier on a
12 × 12 field and a belief update that divided by the field prior. Only the
overconfident span is measurable in both.

| Planner | Span | Pilot | This run |
| --- | --- | --- | --- |
| Lawnmower | Full, `T` 0.3 → 4 | 13.41 | no finite ratio (0.0691 → 0) |
| Lawnmower | Overconfident, `T` 0.3 → 1 | 1.23 | 5.95 [4.99, 7.03] |
| Lawnmower | Underconfident, `T` 1 → 4 | 10.86 | no finite ratio (0.0116 → 0) |
| GreedyEntropy | Full, `T` 0.3 → 4 | 1.84 | no finite ratio (0.0620 → 0) |
| GreedyEntropy | Overconfident, `T` 0.3 → 1 | 1.59 | 1.72 [1.44, 2.02] |
| GreedyEntropy | Underconfident, `T` 1 → 4 | 1.16 | no finite ratio (0.0361 → 0) |

The pilot found most of Lawnmower's loss on the underconfident half. Here the loss
starts on the overconfident half and becomes total on the underconfident one. The two
studies differ in the classifier, the field and the belief update, so the change cannot
be assigned to any one of them.

---

## 7. Uncertainty methods

Read from `results/uncertainty_comparison.json` and
`results/member1_summary.json` to `results/member4_summary.json`; the method is in
`docs/METHOD.md`, section *"2. Perception"*, subsection *"Uncertainty methods"*. Three
methods are compared on the same images: temperature scaling (the stage 01 classifier),
MC-dropout (the same classifier, 30 draws with its head's dropout on) and a five-member
deep ensemble (the stage 01 classifier and four members fine-tuned with seeds 1 to 4).
Each is scored raw and with its own temperature, fitted on `shift_fit` for `shift_eval`
and on `val_calib` for `test`.

This is a calibration comparison on one pool of 1,461 field images. It does not rank the
methods: the differences between them after fitting are smaller than 0.004 ECE, no
interval is computed for them, and on lab images all three are at the ceiling.

**The comparison uses the run's classifier.** Recomputed here, temperature scaling
reproduced stage 02 on `shift_eval`: shift-fitted temperature 3.4435 (difference
1.08e-07), ECE at that temperature 0.0256 (difference 1.87e-09), accuracy 0.8022
(identical), all within the 1e-3 tolerance.

**Ensemble members.** Each new member was fine-tuned as stage 01 was, on the same split,
and selected by the same rule on `val_select`.

| Member | Seed | Selected epoch | PlantVillage `test` accuracy | PlantDoc `shift_eval` accuracy |
| --- | --- | --- | --- | --- |
| 0 (stage 01) | 0 | 11 | 0.9990 | 0.8022 |
| 1 | 1 | 11 | 0.9994 | 0.8001 |
| 2 | 2 | 9 | 0.9995 | 0.7981 |
| 3 | 3 | 6 | 0.9989 | 0.8063 |
| 4 | 4 | 5 | 0.9990 | 0.8084 |

The members agree on lab imagery and differ by up to 0.0103 in accuracy on field
imagery.

**PlantDoc `shift_eval`** (1,461 images; raw / with the method's own fitted
temperature):

| Method | Accuracy | Fitted temperature | ECE | Signed error | NLL | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| Temperature scaling | 0.8022 | 3.4435 | 0.1337 / 0.0256 | +0.1244 / −0.0064 | 0.7254 / 0.4333 | 0.1634 / 0.1404 |
| MC-dropout | 0.8022 | 3.3673 | 0.1297 / 0.0225 | +0.1217 / −0.0072 | 0.7107 / 0.4333 | 0.1628 / 0.1405 |
| Deep ensemble | 0.8063 | 3.1670 | 0.1155 / 0.0250 | +0.1153 / −0.0060 | 0.6746 / 0.4262 | 0.1531 / 0.1369 |

Raw, all three are overconfident on field imagery by a similar margin (signed error
+0.1153 to +0.1244); the ensemble is the least so. Neither MC-dropout nor the ensemble
removes the overconfidence on its own: each still needs a fitted temperature between
3.17 and 3.37, close to the one temperature scaling fits. With it, the three end within
0.0031 ECE of each other. The ensemble's accuracy differs (0.8063 against 0.8022):
averaging members moved some predictions across the boundary, so this comparison is not
at fixed accuracy.

**Spread on `shift_eval`.** Mean predictive variance on wrong predictions against
right ones:

| Method | Right | Wrong | Wrong ÷ right | Right / wrong predictions |
| --- | --- | --- | --- | --- |
| MC-dropout | 0.0014 | 0.0034 | 2.42 | 1,172 / 289 |
| Deep ensemble | 0.0050 | 0.0157 | 3.13 | 1,178 / 283 |

For both, the variance is larger on wrong predictions than on right ones, so it carries
information the probability alone does not. Temperature scaling has no such output.

**PlantVillage `test`** (8,150 images, the in-distribution control): accuracy 0.9990
(temperature scaling, MC-dropout) and 0.9995 (ensemble); ECE 0.0005, 0.0007 and 0.0007
raw. With 8, 8 and 4 images wrong, the methods cannot be told apart on lab images.

Figure 16 draws each method's reliability with its fitted temperature on `shift_eval`,
and the ECE of all three raw and fitted.

**Limits.** Not at fixed accuracy (above). Not a planner comparison: the planners were
flown on temperature-scaled logits only, so whether MC-dropout or the ensemble would
change where a drone flies is not measured. The members share their ImageNet starting
weights, which limits how far they can disagree. The deployed ONNX model runs with
dropout off, so MC-dropout is not available in the demonstration.

---

## 8. Deployment

Read from `results/export_record.json`, `results/policy_export_record.json`,
`results/demo_logit_check.json` and `results/deployment_latency.json`; the method is in
`docs/METHOD.md`, section *"6. Deployment"*.

**Export.** The run's `selected.pt` (stage `01_perception`) was exported to a single
ONNX file (opset 18). On 65 seeded random inputs, ONNX Runtime and PyTorch gave
identical predictions, and their logits differed by at most 1.19e-05, within the 1e-4
tolerance.

**The PPO policy.** The seed 0 policy was exported to ONNX (opset 18). Over 1,122
observations from PPO episodes on `shift_eval` at `T` = 0.3, 1 and 4, the exported
policy chose the same action as Stable-Baselines3 every time; action scores differed by
at most 1.14e-05.

**The deployed path on real photographs.** The 12 demonstration sample photographs
(10 PlantDoc, from the store; 2 PlantVillage, kept off the public store by their
licence) went through the deployed path: NumPy and Pillow preprocessing, then the
exported classifier on ONNX Runtime's CPU provider. Their logits differed from the ones
stage 02 recorded for the same photographs with PyTorch by at most 1.91e-05, within the
1e-4 tolerance, and every prediction agreed. The random-input check above tests the
graph; this one also covers image decoding and preprocessing.

**Latency.** Measured on a laptop, not on drone hardware: an 11th Gen Intel Core
i7-1165G7 at 2.80 GHz (4 cores, 8 threads), 15.7 GB RAM, Windows 11, on mains power
with the Windows power mode set to Best performance; ONNX Runtime 1.28.0 on the CPU,
Python 3.13.2. One image per call (1 × 3 × 224 × 224), the model call only, without
decoding or resizing the image. Each figure is the middle of three repeats of 500 timed
calls after 50 warm-up calls; the range across the repeats is in brackets. Milliseconds
to 1 decimal place.

| Threads | Median (ms) | p95 (ms) | Images per second (at the median) |
| --- | --- | --- | --- |
| ONNX Runtime default | 13.5 [13.0, 17.4] | 38.2 [25.4, 44.8] | 73.8 |
| 1 | 23.3 [21.7, 25.2] | 45.6 [38.8, 48.1] | 42.9 |

On a single thread, 95% of classifications finish within 49 ms in every repeat, so on
this machine the classifier would not hold up a scout that classifies a few images per
second. The spread between repeats is wide (default-thread median 13.0 to 17.4 ms), so
these figures describe this laptop under its load at the time, not a fixed property of
the model. An on-board computer is slower than this laptop, and its latency has not
been measured.

---

## 9. Energy model sensitivity

Source: `results/energy_sensitivity.csv` (1800 runs), `results/energy_sensitivity_summary.json`
(stage `09_energy`). The conditions are set out in `docs/METHOD.md`, section *"3.
Environment"*, *"Energy conditions"*. Each changes one thing against the default of
stage 04; the cost conditions scale the budget so that it buys the same 400 straight
steps.

| Condition | Look | Flight per cell | Budget | Return reserve | Runs |
| --- | --- | --- | --- | --- | --- |
| default (stage 04) | 1.0 | 0.6 | 640 | off | 735 |
| `return_reserve` | 1.0 | 0.6 | 640 | on | 630 |
| `look_dominated` | 1.0 | 0.2 | 480 | off | 390 |
| `equal` | 1.0 | 1.0 | 800 | off | 390 |
| `flight_dominated` | 1.0 | 2.0 | 1200 | off | 390 |

Detections per energy unit is in each condition's own units, so conditions are compared
here only through ratios, rankings and route measures.

**Rankings do not change with the energy model.** At `T` = 0.3 the order is Oracle,
Lawnmower, PPO, GreedyEntropy, Random in all five conditions. At `T` = 1 it is Oracle,
PPO, GreedyEntropy, Random, Lawnmower in all five.

**Overconfident ratio, `T` 0.3 → 1**, per condition:

| Planner | default | `return_reserve` | `look_dominated` | `equal` | `flight_dominated` |
| --- | --- | --- | --- | --- | --- |
| Oracle | 2.59 [2.41, 2.70] | 2.64 [2.45, 2.75] | 2.63 [2.43, 2.75] | 2.60 [2.41, 2.71] | 2.60 [2.42, 2.71] |
| Lawnmower | 5.95 [4.99, 7.03] | 5.90 [5.07, 6.84] | 5.95 [4.99, 7.03] | 5.95 [4.99, 7.03] | 5.95 [4.99, 7.03] |
| PPO | 1.56 [1.45, 1.65] | 1.56 [1.45, 1.65] | 1.43 [1.29, 1.59] | 1.49 [1.36, 1.69] | 1.54 [1.32, 1.78] |
| GreedyEntropy | 1.72 [1.44, 2.02] | 1.62 [1.38, 1.86] | 1.68 [1.45, 1.91] | 1.56 [1.34, 1.82] | 1.54 [1.34, 1.78] |
| Random | 2.41 [2.08, 2.79] | 2.39 [2.01, 2.78] | 2.25 [1.85, 2.76] | 2.39 [2.02, 2.82] | 2.32 [1.92, 2.82] |

Every interval overlaps the default's. Lawnmower's route does not depend on costs, so
its ratio is the same in the three cost conditions. At `T` = 4 no planner confirms a cell
in any condition, as in the default.

**The return reserve.** With the reserve on, each episode keeps the energy of a straight
flight home and is charged for it at the end. At `T` = 1 the flight home costs, as an
IQM, between 6.79 (PPO) and 9.00 (Lawnmower) energy units, about 1% to 1.4% of the
budget. Lawnmower loses 6 of its 400 distinct cells (394.0). Detections per energy unit
changes little:

| Planner | default `T` 0.3 | reserve `T` 0.3 | default `T` 1 | reserve `T` 1 |
| --- | --- | --- | --- | --- |
| Oracle | 0.2137 [0.1988, 0.2219] | 0.2126 [0.1978, 0.2215] | 0.0824 [0.0818, 0.0832] | 0.0806 [0.0799, 0.0815] |
| Lawnmower | 0.0691 [0.0602, 0.0745] | 0.0680 [0.0596, 0.0730] | 0.0116 [0.0100, 0.0129] | 0.0115 [0.0101, 0.0124] |
| PPO | 0.0640 [0.0598, 0.0672] | 0.0629 [0.0587, 0.0658] | 0.0411 [0.0397, 0.0424] | 0.0403 [0.0393, 0.0413] |
| GreedyEntropy | 0.0620 [0.0535, 0.0673] | 0.0590 [0.0509, 0.0648] | 0.0361 [0.0314, 0.0396] | 0.0365 [0.0331, 0.0389] |
| Random | 0.0351 [0.0309, 0.0383] | 0.0359 [0.0305, 0.0389] | 0.0146 [0.0130, 0.0156] | 0.0150 [0.0132, 0.0160] |

Oracle's two intervals at `T` = 1 do not overlap (0.0824 against 0.0806), a difference
of 2%. PPO was trained without a reserve and is evaluated as trained, so this is a
zero-shot result for it.

**Route measures at `T` = 1** (IQM per episode), in the `return_reserve` condition:

| Planner | Detections | Distinct cells | Revisits | Path length (cells) | Energy spent | Return energy |
| --- | --- | --- | --- | --- | --- | --- |
| Oracle | 51.5 | 98.8 | 293.8 | 398.8 | 638.1 | 7.17 |
| Lawnmower | 7.4 | 394.0 | 0.0 | 393.0 | 637.8 | 9.00 |
| PPO | 25.7 | 212.0 | 158.8 | 436.1 | 638.2 | 6.79 |
| GreedyEntropy | 23.3 | 237.7 | 128.7 | 442.5 | 638.3 | 7.34 |
| Random | 9.6 | 167.8 | 204.3 | 433.4 | 638.2 | 7.09 |

The Oracle and PPO spend most of their looks on cells already seen (293.8 and 158.8
revisits); Lawnmower never revisits. With independent draws on every look, revisiting
is where confirmations come from at `T` = 1, which is the pattern in section 3. The
route measures for every condition are in `results/energy_sensitivity_summary.json`.

---

## 10. Figures

All in `figures/`, drawn from the files in `results/` named below. Every number a figure
shows is in its results file.

| Figure | Shows | Drawn from |
| --- | --- | --- |
| 9 | Reliability on PlantDoc `shift_eval`, lab-fitted against shift-fitted temperature | `results/calibration_sweep.json` |
| 10 | Accuracy and ECE against `T`: PlantVillage `test`, and `shift_eval` under both temperatures | `results/calibration_sweep.json` |
| 11 | Coverage ceiling against energy budget on the 32 × 32 field | `configs/ppo_field32.yaml` (no results file: the ceiling follows from the field size and the energy costs) |
| 12 | PPO learning curves, three seeds | `results/ppo_curve_seed0.json`, `results/ppo_curve_seed1.json`, `results/ppo_curve_seed2.json`; seeds from `results/sweep_metadata.json` |
| 13 | Detections per energy unit against `T`, every planner, with intervals | `results/summary.json` |
| 14 | No planner confirms a cell at `T` = 4 at any τ, so no ratio is finite; the figure shows detections per energy unit at `T` = 1 against τ, with intervals | `results/tau_sensitivity_summary.json` |
| 15 | Regret against the oracle at each `T` where the oracle scores above 0 | `results/summary.json` |
| 16 | Temperature scaling, MC-dropout and the deep ensemble on `shift_eval`: reliability with each method's fitted temperature, and ECE raw and fitted | `results/uncertainty_comparison.json` |

---

## 11. What the pilot measured

For comparison. These are from 195 executed runs of the earlier pilot study
(`scoutplan` `v1.0.0`; `docs/PROVENANCE.md`), not from this repository.

| Finding | Value |
| --- | --- |
| Accuracy across all temperatures | 0.8161 (invariant, 4 d.p.) |
| ECE range | 0.0037 (`T`=1) → 0.1980 (`T`=4) |
| Lawnmower detections per energy unit, `T` 0.3 → 4 | 0.0781 → 0.0058 = 13.4× |
| Lawnmower recall, `T` 0.3 → 4 | 0.628 → 0.060 |
| GreedyEntropy degradation, `T` 0.3 → 4 | 1.84× |
| Ranking reversal at `T`=4 | GreedyEntropy beats Lawnmower 7.3× |

Two hypotheses were refuted there: the advantage did not grow with spatial clustering,
and performance was **not** monotone in ECE. The learned planner lost to the lawnmower
baseline at every temperature. This repository reports its own results to the same
standard, including the three predictions in section 5 that did not hold or could not
be judged.
