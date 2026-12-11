# Method

Every parameter, its value, and the citation or measurement behind it — so the
implementation can be checked against the method without reading the code.

Values here mirror `configs/*.yaml`. **The YAML is the source of truth**; if the two
disagree, the YAML is right and this file is stale. Keep them in step in the same change.

Every component described here is scoutfield's own implementation; the components, their
modules and the third-party libraries are listed in [`PROVENANCE.md`](PROVENANCE.md).

---

## 1. The instrument

The independent variable is **calibration error at fixed accuracy**.

Temperature scaling divides the logits by a scalar `T` before the link function. Because
the link is strictly monotone and the decision threshold sits at logit 0, dividing by any
`T > 0` leaves the arg-max — and therefore the accuracy — exactly unchanged, while moving
the reported confidence. Frenkel and Goldberger (2022) state this property explicitly.

```
T = 1   calibrated (relative to the fitted reference temperature)
T < 1   overconfident
T > 1   underconfident
```

**The sweep is applied relative to a fitted temperature.** A real network's raw logits
are not calibrated, so its ECE bottoms out at the fitted `T*`, not at 1. Sweeping the raw
temperature would put the calibrated point somewhere other than 1, and "T = 4" would
denote a different manipulation for every network. The effective divisor is `T* × T`, so
sweep `T = 1` is the calibrated point.
`CNNClassifier` takes `reference_temperature = T*` and applies this internally; the
`observe()` signature is unchanged.

**Two reference temperatures are fitted, and the planner sweep uses the shift one.**
A temperature fitted on laboratory validation data does not transfer to field imagery:
under the PlantVillage-to-PlantDoc shift the network is overconfident at the
lab-fitted point, so a grid centred there never reaches underconfidence, the half of
the grid where the earlier pilot study (`PROVENANCE.md`) found most of its effect. Stage 02 therefore fits:

| Reference | Fitted on | Used for |
| --- | --- | --- |
| `lab_fitted` | PlantVillage `val_calib` | the in-distribution sweeps, and the lab-calibrated condition below |
| `shift_fitted` | PlantDoc `shift_fit` | the planner sweep, PPO training and the τ sweep (`reference_condition: shift_fitted` in `configs/sweep.yaml` and `configs/ppo_field32.yaml`) |

Relative to `shift_fitted`, `T = 1` is calibrated on field imagery, so the grid
`0.3 … 4` straddles it. Stage 02 asserts this: on `shift_eval` the
signed calibration error must be positive at every `T < 1` and negative at every
`T > 1`, or the run stops.

**The lab-calibrated condition.** One extra condition (`named_conditions: [lab_fitted]`)
runs every planner at effective divisor = the lab-fitted temperature on the same
`shift_eval` pool: a system calibrated in the lab and flown over a field. Its rows are
labelled `reference_condition = lab_fitted` in the CSV and are kept apart from the
temperature grid in the summary.

This is why the study is possible with no budget: a real CNN cannot give this
counterfactual, because accuracy and calibration co-vary under retraining. Only a
post-hoc scalar separates them.

**The invariant, asserted in code, not assumed:**

```python
accs = {evaluate(model, T=t)["accuracy"] for t in (0.3, 1.0, 4.0)}
assert len(accs) == 1, f"instrument broken: {accs}"
```

A failure means the temperature is applied after a softmax, or the hard prediction is
recomputed from already-scaled values. It is not a tolerance issue — the invariance is
exact, to floating-point equality of the arg-max.

---

## 2. Perception

`configs/perception.yaml`

| Parameter | Value | Why this value |
| --- | --- | --- |
| Backbone | EfficientNet-B0, ImageNet-pretrained | smallest member of a family with strong transfer; fine-tunes in minutes on a free-tier GPU; exports cleanly to ONNX. The binding constraint is a weekly Kaggle quota, so a backbone needing a day of training is out of scope regardless of accuracy. |
| Head | `Dropout(0.3) → Linear(1280, 1)` | one logit, decision boundary at 0, the scalar the temperature instrument divides. Dropout must be a real `nn.Module` so it can be reactivated at inference for MC-dropout. |
| Output | single raw logit, no sigmoid in the model | the calibration code needs the raw logit; a sigmoid buried in the model is the most likely cause of the invariance failing. |
| Image size | 224 | standard EfficientNet-B0 input; changing it changes the pretrained receptive field. |
| Optimizer | AdamW, head 3e-4 / backbone 3e-5 | discriminative rates: a randomly initialised head at full LR against a pretrained backbone destroys pretrained features in the first steps. |
| Backbone freeze | 1 epoch | lets the head reach a sane initialisation before the backbone moves. |
| Schedule | cosine, 12 epochs | fits inside one Kaggle session with margin for a restart. |
| Weight decay | 1e-4 | standard; not tuned. |
| Label smoothing | **0.0** | it is a standard accuracy trick that directly alters confidence calibration — the dependent variable. Enabling it would confound the measurement. If ever enabled it must be swept and reported. |
| Batch size | 64 | fits a T4 at 224px with AMP. |
| AMP | on when CUDA available | quota, not accuracy. Verify it does not shift ECE before trusting a calibration number from an AMP run. |

### Data

| | Dataset | Role |
| --- | --- | --- |
| Train / val_select / val_calib / test | PlantVillage | lab-condition imagery: uniform background, controlled lighting, single centred leaf |
| Shift test | PlantDoc | field imagery: cluttered backgrounds, variable lighting, occlusion |

Training on one and testing on the other is the distribution shift the study needs. Deep
classifiers are miscalibrated in-distribution and degrade *further* under shift, so the
PlantDoc evaluation is where the calibration story becomes non-trivial.

**Never train on PlantDoc.** It is the held-out test and contaminating it destroys the
only shift measurement this project has.

Both datasets are multi-class over (crop, condition) pairs and are collapsed to
healthy / diseased to match the binary environment. Keep the fine-grained label
alongside the binary one: per-class calibration explains *why* the model is miscalibrated
in a way an aggregate ECE cannot.

**The two datasets name their classes incompatibly, and the collapse is not a regex.**
PlantVillage uses `<Crop>___<Condition>` and names its healthy class explicitly
(`Tomato___healthy`). PlantDoc never uses the word "healthy" at all: its healthy classes
are `<Crop> leaf` (`Apple leaf`, `Tomato leaf`, `grape leaf`) and its diseased classes
carry the condition in the name (`Apple Scab Leaf`, `Tomato mold leaf`, `grape leaf black
rot`). Collapsing on the string "healthy" alone would mark every PlantDoc image diseased,
turning accuracy-under-shift into the diseased prevalence and producing a number credible
enough to publish. PlantDoc's 28 classes are therefore enumerated explicitly in
`scoutfield/perception/datasets.py` (`PLANTDOC_HEALTHY`, `PLANTDOC_DISEASED`), verified
against the canonical release (Singh et al., 2020) — 28 classes in `train/`, 27 in
`test/`, which omits *Tomato two spotted spider mites leaf*. An unrecognised directory
name raises instead of defaulting, and `build_dataloaders` refuses to return a shift split
that is entirely one class.

**One PlantVillage rendering, not three.** PlantVillage is distributed as three parallel
copies of the same photographs — `color`, `grayscale`, `segmented`. `data.plantvillage_variant`
selects one, default `color`. Using all three counts every leaf three times and lets one
photograph's renderings straddle the train/val boundary. `color` specifically, because it
is the only rendering consistent with both PlantDoc's RGB field imagery and an
ImageNet-pretrained backbone, and because `segmented` removes the background — the very
cue that fails under shift, so training on it would flatter the model.

**PlantDoc's own train/test split is merged, then halved for this design.** PlantDoc's
internal split carries no meaning here. All of it is pooled and then split into two
halves, stratified by binary label so both keep PlantDoc's class balance
(`calibration.shift_fit_fraction` = 0.5, `calibration.shift_split_seed` = 0 in
`configs/perception.yaml`):

| Split | Role |
| --- | --- |
| `shift_fit` | fits the shift temperature; PPO trains on its logit pool |
| `shift_eval` | every planner is scored on its logit pool; BASE_ACC is its accuracy |

No image both fits the calibration point and is evaluated against it, and no policy is
scored on the logits it trained on.

**Split by source image and by content, not by file.** Augmented PlantVillage variants
circulate widely; the same leaf appearing in train and val inflates accuracy and makes the
model look better calibrated than it is. Images are grouped before splitting, and two
images join a group when they share a source key (the filename with augmentation
suffixes removed) **or** have byte-identical contents (SHA-1 of the file). Links chain, so
a group is a connected component. The same grouping is applied to the PlantDoc halves.
`experiments/00_check_leakage.py` runs before fine-tuning and counts source keys and
identical files found in more than one split (both must be zero), identical files shared
between PlantVillage and PlantDoc, and what a split by source key alone would have left
on both sides. Its report is `leakage_report.json` in stage `01_perception`.

**One job per PlantVillage split.** A split that chooses the epoch, fits the temperature
or reports a result can do only one of these: any two on the same images leak one into
the other, and the reported number then measures, in part, the choice it was used for.
PlantVillage is therefore split four ways:

| Split | Fraction | Role |
| --- | --- | --- |
| `train` | remainder | fine-tuning |
| `val_select` | half of `val` | chooses the epoch (*"Checkpoint selection"* below), and nothing else |
| `val_calib` | the other half of `val` | fits the lab temperature, and its diseased share is the lab calibration prevalence; nothing else |
| `test` | `test_fraction` = 0.15 | the reported in-distribution accuracy, read once, after the epoch is selected |

`val` is drawn at `val_fraction` = 0.15 and `test` at `test_fraction` = 0.15, by group, as
described below. `val` is then halved by the same groups, stratified by binary label so
both halves keep its class balance (`data.val_select_fraction` = 0.5,
`data.val_split_seed` = 0 in `configs/perception.yaml`). The seed is separate from the
training seed, so changing one does not move the other. The whole of `val` is never
offered to training or calibration; its membership hash is recorded beside those of the
two halves.

**The splits are pinned.** A split's membership hash is the SHA-256 of the sorted list of
its images, each named by its last three path components, so the hash is the same on
Kaggle and on a laptop. `data.expected_membership` in `configs/perception.yaml` records
the hashes of `train`, `val`, `test`, `shift`, `shift_fit` and `shift_eval`, and building
the splits stops if any recomputed hash differs.

#### BASE_ACC

**BASE_ACC is the PlantDoc `shift_eval` accuracy**, read from
`results/perception_summary.json` (`accuracy_shift_eval`), not the accuracy on the
PlantVillage `test` split. Three reasons, in order of weight:

1. **It is the accuracy the sweep actually runs at.** `configs/sweep.yaml` sets
   `pool_split: shift_eval`, so every planner number in `docs/RESULTS.md` is produced against a
   classifier operating at the shift accuracy. A BASE_ACC drawn from a split the
   experiment does not use would describe nothing that was measured.
2. **The in-distribution condition is degenerate for this study's question.** PlantVillage
   is controlled laboratory imagery and a fine-tuned network sits near the accuracy
   ceiling on it, with near-zero calibration error. A false positive then essentially
   cannot occur at τ = 0.75, so the precision-for-recall trade this study exists to
   measure has no room to appear.
3. **It is a deployment operating point.** Ahmad et al. (2023) report 0.816 as the
   accuracy of plant-disease classifiers in deployment rather than in the lab, the value
   the earlier pilot study fixed for its surrogate. The shift accuracy is the matching
   operating point here, measured rather than assumed.

The `test` split is therefore the **control** condition: it establishes that the
temperature instrument works on a real network — accuracy invariant across the sweep —
and that the model is well calibrated where it was trained. It is not the experimental
condition, and its accuracy is not BASE_ACC.

### Checkpoint selection

Stage 01 trains for `train.epochs` = 12 epochs and keeps one of them; every later stage
uses that epoch's weights. The rule is fixed in `configs/perception.yaml` (`selection`)
before any run, and `scoutfield/perception/train.py` refuses any other:

1. the epoch with the highest `val_select` accuracy;
2. among epochs tied on accuracy, the one with the lowest `val_select` negative
   log-likelihood, at `T` = 1;
3. among epochs tied on both, the earliest.

PlantVillage accuracy sits near the ceiling, so ties on accuracy are common. The NLL
break prefers the better calibrated of the tied epochs, and like the accuracy it is read
from `val_select` alone. The selected weights are written to `selected.pt`
(`selection.checkpoint_file`); `last.pt` carries the latest epoch and the per-epoch
history, for resuming.

| Element | Rule | Why |
| --- | --- | --- |
| Splits read during training | `train`, and `val_select` once per epoch | the epoch loop receives no other loader, so no split that reports a result or fits a temperature can influence which epoch is kept |
| Per-epoch history | training loss, `val_select` accuracy, NLL and ECE, learning rate | the record the rule is applied to; it holds no other split |
| After the last epoch | the selected epoch is reloaded; the lab temperature is fitted on `val_calib`; `test` and the PlantDoc halves are evaluated once | `results/perception_summary.json` records the selected epoch, its `val_select` accuracy and NLL, and the rule |
| Ensemble members | the same rule, on the same `val_select`, written to `member<k>_selected.pt` | members differ only by seed |

`tests/test_selection.py` runs the training code on recording loaders and fails if
`test`, `val_calib` or a PlantDoc half is read before the last epoch and the last save of
`selected.pt`, or if `test` is read more than once.

### Calibration

| Parameter | Value | Source |
| --- | --- | --- |
| Temperature fit | LBFGS on log-T, NLL; lab on PlantVillage `val_calib`, shift on PlantDoc `shift_fit` | Guo et al. (2017) |
| Calibration prevalence | the diseased share of the split each temperature is fitted on, recorded beside it in `calibration_sweep.json` as `lab_fitted_calibration_prevalence` and `shift_fitted_calibration_prevalence`, with the split names under `calibration_splits` | a calibrated probability is a posterior at that split's base rate; the planners' belief update divides it out (section *"3. Environment"*, *"Observation and belief"*) |
| Shift split | `shift_fit_fraction` = 0.5, `shift_split_seed` = 0, stratified by binary label | the fit needs one scalar, the evaluation needs a pool per class; half each way |
| Temperature sweep | 0.30, 0.50, 1.00, 2.00, 3.00, 4.00 | the grid of the earlier pilot study, so its ratios can be set beside these span by span |
| Sweeps written | `val_calib`, `test` relative to lab; `shift_eval` relative to shift; `shift_eval` relative to lab | the third is the planner condition, the fourth the lab-calibrated one |
| ECE bins | 15, equal-width over [0, 1], half-open `(lo, hi]` | Two ECE implementations with different binning give different numbers, so one convention is fixed in `scoutfield/perception/metrics.py` and used by every metric there. |
| MC-dropout samples | 30 | diminishing returns beyond ~30 for a single dropout layer |
| Ensemble members | 5 | each member is a full stage 01 fine-tune, about 40 GPU-minutes on Kaggle's T4 (step 1 of run `r2026-11-13`), so four new members cost about 2.7 GPU-hours; more would take a large share of a weekly quota. Members must differ in initialisation *and* data order — ensembling checkpoints that differ only in data order understates real ensemble diversity. |

**The fitted temperature is the optimiser's result, not an exact minimiser.**
`fit_temperature` in `scoutfield/perception/calibrate.py` runs PyTorch's L-BFGS on log `T`
from `T` = 1, with `lr` = 0.1, `max_iter` = 50 and no line search, and every result in
`docs/RESULTS.md` uses the value it returns. For run `r2026-12-08` that value is 3.4435 on
`shift_fit`. A grid search over 20,001 values of `T` from 0.5 to 10 on the same pool
(`02_calibration/logit_pool_shift_fit.npz` in the artefact store) finds the lowest NLL at
`T` = 3.4897, where the NLL is 2.2e-5 lower (0.436580 against 0.436602). The fit therefore
stops about 1.3% short in `T`, and the calibration it yields is within that margin of the
minimum-NLL calibration. To reproduce the check:

```python
import numpy as np
z = np.load("logit_pool_shift_fit.npz")
logit = np.concatenate([z["logits_0"], z["logits_1"]]).astype(float)
label = np.r_[np.zeros(len(z["logits_0"])), np.ones(len(z["logits_1"]))]
nll = lambda t: np.mean(np.logaddexp(0, logit / t) - label * logit / t)
grid = np.linspace(0.5, 10, 20001)
best = grid[np.argmin([nll(t) for t in grid])]
print(best, nll(best), nll(3.4435115383420634))
```

Beyond ECE, report **signed** calibration error. ECE takes an absolute value and discards
the sign, and the direction of miscalibration can matter more than its magnitude:
overconfidence trades precision for recall, while underconfidence loses both.

Every split, at its fitted temperature and at every `T` of the sweep, reports these
metrics (`scoutfield/perception/metrics.py`, written to `calibration_sweep.json`):

| Metric | Definition | Why it is reported |
| --- | --- | --- |
| Accuracy | share of hard predictions that match the label | the instrument's invariant: identical at every `T` |
| ECE | `Σ_b (n_b / n) × |conf_b − acc_b|` over the non-empty bins `b` of 15 equal-width, half-open `(lo, hi]` bins, with `n_b` predictions, mean confidence `conf_b` and accuracy `acc_b` (Guo et al., 2017) | the standard calibration measure |
| Signed calibration error | the same weighted average without the absolute value, which equals mean confidence minus accuracy | keeps the direction ECE discards: positive is overconfident |
| Maximum calibration error | largest gap in any bin | the worst region, which an average hides |
| NLL | mean binary negative log-likelihood of the reported probability of disease | a proper scoring rule, the objective of the temperature fit |
| Brier score | mean squared difference between the reported probability of disease and the label | a proper scoring rule that, unlike NLL, stays bounded on confident mistakes |
| Mean confidence | mean reported probability of the predicted class | shows which way `T` moved the classifier |

Confidence, in ECE and its relatives, is the probability of the *predicted* class,
`max(p, 1 − p)`.

### Uncertainty methods

Stage 07 compares three ways for the classifier to state how sure it is, on one
axis (`experiments/07_uncertainty.py`, `scoutfield/perception/uncertainty.py`, settings
under `uncertainty` in `configs/perception.yaml`, stage `07_uncertainty`).

| Method | What gives the probability | Second output |
| --- | --- | --- |
| Temperature scaling (Guo et al., 2017) | stage 01's `selected.pt`, its logit divided by one fitted scalar | none |
| MC-dropout (Gal & Ghahramani, 2016) | the same classifier with the head's dropout (p = 0.3) left on: mean probability over 30 seeded draws | variance across the draws |
| Deep ensemble (Lakshminarayanan et al., 2017) | five classifiers fine-tuned with the stage 01 recipe: mean of their probabilities | variance across the members |

| Element | Rule | Why |
| --- | --- | --- |
| Ensemble members | member 0 is stage 01's `selected.pt` (seed 0); members 1 to 4 are fine-tuned with seeds 1 to 4 (`uncertainty.member_seeds`) | the same code, hyperparameters, selection rule and number of epochs as stage 01, so the members differ only by seed |
| What a member seed changes | the head's initial weights, the order of the training data and the augmentation draws | the PlantVillage split is drawn from the top-level `seed` alone, so every member trains and is selected on the same images; a test holds this |
| Backbone start | the same ImageNet weights in every member | as in any fine-tuned ensemble; it limits how much the members can disagree, and is stated as a limitation |
| MC-dropout draws | the head's only dropout layer applied to backbone features computed once per image, from a generator seeded with `uncertainty.mc_dropout_seed` | identical to 30 full forward passes with dropout on, at a thirtieth of the cost, and reproducible |
| Scored splits | PlantDoc `shift_eval`, the planners' split; PlantVillage `test` as the in-distribution control | the comparison sits where the planners fly |
| Raw and fitted | each method scored raw, and after its own temperature is fitted by the stage 02 NLL fit: on `shift_fit` for `shift_eval`, on `val_calib` for `test` | temperature scaling is otherwise the only method fitted on field imagery, which would favour it |
| Metrics | those of the table above, plus, for MC-dropout and the ensemble, mean variance on right and on wrong predictions | variance that is larger on wrong predictions carries information the probability alone does not |
| Consistency with stage 02 | temperature scaling here must reproduce stage 02's shift-fitted temperature, `shift_eval` ECE and accuracy within 1e-3 (`uncertainty.consistency_atol`), or the stage stops | member 0 must be the classifier the rest of the run used |

Two limits are stated with every result of this comparison. It is **not at fixed
accuracy**: averaging draws or members can move predictions near the boundary, so each
method reports its own accuracy, whereas the temperature sweep holds accuracy fixed
within one method. And it is **not a planner comparison**: the planners were flown on
temperature-scaled logits only, so whether MC-dropout or an ensemble would change where
a drone flies is not measured. The exported ONNX model serves point estimates with
dropout off, so MC-dropout is not available in the deployed demonstration.

### The logit pool, and its one limitation

The environment cannot run a network per observation: a scouting episode makes hundreds of
observations and the sweep runs thousands of episodes. Instead the network is run once over
a split, the logits are cached by true label, and `CNNClassifier.observe(label)` draws from
that cache. Temperature acts only on logits, so caching is exact rather than approximate —
no fidelity is lost relative to running the network each time.

Which split the cache comes from **is the experimental condition**. Stage 02 builds three
pools: `shift_fit` (PPO trains on it), `shift_eval` (every planner is scored on it) and
`test` (in-distribution PlantVillage, the control). Training and scoring use the two
halves of one field condition, so PPO is not scored on the logits it trained on, and is
not the only planner evaluated away from the distribution it was fitted on.

Each pool file carries a hash of its split's sorted member list, and
`calibration_sweep.json` records the hash each split should have. A pool whose hash does
not match is rebuilt from the stage 01 checkpoint, and the rebuild must then match the
recorded hash, or the run stops: the data on that machine is not the data the run used.
The pool and condition are written into every row of `results/sweep_results.csv`.

**Limitation: the pool is finite, and small on the shift split.** PlantDoc holds a few
thousand images, with healthy leaves the minority class, while a single episode can
observe up to about 400 cells (the coverage ceiling, 0.391 × 1024, section
*"3. Environment"*). Draws are with
replacement, so an episode reuses a meaningful fraction of the healthy pool and two
episodes are not fully independent in the logits they see.

This is a bootstrap from the empirical logit distribution rather than draws from a
generative model, which a synthetic surrogate could supply without limit. The trade is
deliberate — the empirical distribution
is the real classifier's, including whatever asymmetry and heavy tails it has, which is
the point of this phase — but it means confidence intervals over episodes understate
variance slightly, and a result resting on differences smaller than the pool's granularity
should not be trusted. Report the pool sizes alongside any such result; they are in
`calibration_sweep.json` under `pools`.

---

## 3. Environment

`configs/ppo_field32.yaml`, section `env`. Code: `scoutfield/envs/`.

### One episode

1. A disease field is drawn. Every cell's belief is set to the field prior.
2. The drone starts at the start cell and looks once at it, at no cost. This look is
   step 0.
3. Each step the planner chooses one of eight moves. The drone pays for the move and one
   look, arrives, and looks at the cell under it.
4. The look updates that cell's belief. If the belief reaches τ, the cell is called
   diseased.
5. The episode ends as soon as the remaining energy cannot pay for the dearest move. With
   the return reserve on (stage 09 only), it ends earlier, while a straight flight back to
   the start cell is still affordable, and that flight is charged.

### Parameters

| Parameter | Value | Why this value |
| --- | --- | --- |
| Grid | 32 × 32 | large enough that the budget below reaches well under half the field, so a planner has to choose where not to go |
| Start | `centre`, cell (16, 16) | one fixed opening position for every planner; a config value (`start`) |
| Field prior (`prior`) | 0.15 | every cell's belief at the start, close to the field's measured prevalence; not the divisor of the belief update |
| Budget | 640 energy units | 640 / (1.0 + 0.6) = 400 straight steps over 1024 cells: an optimistic coverage ceiling of 0.391 |
| Look cost (`energy.hover`) | 1.0 | one look: hovering and capturing an image |
| Flight cost (`energy.translate`) | 0.6 per cell | a diagonal step costs `0.6 × √2` |
| Return reserve (`energy.return_reserve`) | off | on only in stage 09's `return_reserve` condition; see *"Return reserve"* below |
| τ (confirmation) | 0.75, **swept** | see *"The τ caveat"* below |
| Belief clip (`belief_eps`) | 1e-6 | keeps belief, and a reported probability before its log-odds are taken, strictly inside (0, 1) |
| Patch | 5 × 5 | the local view in the observation |
| Global map | 8 × 8 | fixed size, so the observation does not grow with the field |
| Reward weights | `alpha` 1.0, `lam` 6.0, `mu` 0.15 | see *"Reward"* below |

**Energy is in abstract units, not joules.** The look and flight costs are chosen values
with no physical source: a look costs more than a cell of flight, and a full sweep of the
field costs far more than the budget. In the planner sweep (stage 04) and the τ sweep
(stage 05) there is no reserve for a return to base: the budget is spent on scouting
alone, and an episode ends wherever the drone is. Stage 09 measures the effect of a
return reserve and of other cost ratios (*"Energy conditions"* below). The metric name
`detections_per_joule` in the code is kept for continuity and means **detections per
abstract energy unit**.

**What the energy model leaves out.** The model charges a fixed amount per look and per
cell flown, and nothing else. It does not represent:

| Factor | What the model assumes instead |
| --- | --- |
| Airspeed | every cell is flown at one unstated speed, so a cell always costs the same |
| Altitude | the drone flies at one height; climbing and descending cost nothing |
| Wind | still air: a cell costs the same in every direction |
| Payload | the aircraft's mass never changes |
| Acceleration and turning | a turn, a stop and a start cost nothing beyond the cells flown |
| Take-off and landing | neither is charged |
| Battery voltage sag | every unit of the budget is equally available, to the last one |
| Temperature | battery capacity and power draw do not depend on it |
| Onboard computing | running the classifier and the planner draws no power |

Each of these would change what a look or a cell of flight costs on a real aircraft, and
several would change it during a flight. The results therefore compare planners under one
abstract cost model; they are not predictions of flight time or battery use for any
aircraft.

### Return reserve

Switched on by `env.energy.return_reserve` (`configs/ppo_field32.yaml`); off in every
planner sweep, on in stage 09's `return_reserve` condition. Code:
`scoutfield/envs/energy.py`, class `ReturnFlightReserve`.

The flight home is one straight line from the drone's cell to the start cell, flown
without stopping to look:

```
return cost = translate × d        d = straight-line (Euclidean) distance to the start cell, in cells
```

The episode ends after the first step at which

```
remaining ≤ hover + translate × √2 + translate × (d + √2)
```

that is, when the remaining energy no longer covers the dearest move *and* the flight
home from the farthest cell that move could reach. Measuring the flight home one move
ahead is what keeps the reserve: the next step costs at most the dearest move and can
carry the drone up to √2 cells further from home, so a rule that measured the flight home
from the current cell could leave it short by up to `translate × √2` = 0.85 units. Under
this rule the energy left after every step covers the flight home.

When the episode ends, the return cost from the final cell is added to the energy spent.
No look is taken on the way home, so beliefs, calls and coverage are unchanged. The
reserve rule always fires no later than the stopping rule above, so the budget is never
overdrawn. In PPO's reward, the step that ends the episode charges `mu` times the step's
cost and the flight home.

**Detections per energy unit counts the flight home**: the denominator is the energy
spent, return included, because a mission that must come back pays for the flight. The
energy spent before it is reported as `scouting_energy`, and the flight itself as
`return_energy` (0 with the reserve off).

**The planners are not told about the reserve.** The observation is unchanged; the
environment alone ends the episode and charges the flight. The hand-written planners
and the oracle follow the same rules as without it and stop earlier. The PPO policies
were trained without a reserve and are evaluated as trained: a zero-shot evaluation, in
which the policy does not plan its way home and is stopped by the environment.

The return from the farthest cell, a corner 22.63 cells from the centre, costs
0.6 × 22.63 = 13.58 units, 2.1% of the budget. The reserve keeps the energy of a straight
flight home in the model's abstract units. It is not a battery-management system: it
does not represent any of the factors in the table above, and it does not guarantee that
a real aircraft could return.

### Moves and costs

Eight unit moves, indices 0 to 7 in compass order: N, NE, E, SE, S, SW, W, NW
(`scoutfield/envs/energy.py`). There is no stay action.

```
cost of a step = hover + translate × distance        distance = 1 or √2
```

**A move off the grid is refused.** The drone keeps its position, pays the look cost only
(1.0), and looks again at the same cell.

**Stopping rule.** The episode ends when the remaining energy is no more than the cost of
the dearest move, `hover + translate × √2` = 1.8485. The budget can therefore never be
overdrawn. There is no step cap: energy alone ends an episode.

### Disease field

A Neyman–Scott cluster process (Heck et al., 2021: field epidemiology reports
aggregated, not uniform, disease) in `scoutfield/envs/disease_field.py`:

1. Draw the number of parent foci from Poisson(`n_parents`) and place each uniformly at
   random in the continuous square [0, 32) × [0, 32).
2. Give each parent Poisson(`offspring_mean`) offspring, each displaced from its parent
   by a Gaussian with standard deviation σ (`cluster_sigma`) cells in each direction.
3. Map each offspring to a cell by flooring its coordinates. Offspring that land off the
   grid are discarded. A cell is diseased if at least one offspring lands in it; a
   parent's own cell is diseased only if an offspring lands there.

| Parameter | Value | Why this value |
| --- | --- | --- |
| `n_parents` | 18 | the parameters generate an absolute count of diseased cells, not a density, so prevalence is measured at this grid size: mean 0.17 over 30 seeds at σ 1.5 (`tests/test_disease_field.py` holds it in [0.15, 0.19]) |
| `offspring_mean` | 14 | cluster size |
| `cluster_sigma` | 1.5; swept over 0.75, 1.5, 3.0 (`cluster_sigmas` in `configs/sweep.yaml`) | the aggregation dial: smaller σ, tighter clusters |

Prevalence matters because it moves planner performance on its own: a prevalence change
can reorder the planners, and would then be read as a calibration effect.

**Aggregation is measured, not asserted.** The Morisita index (Morisita, 1962) is
computed over 4 × 4-cell quadrats (`morisita_quadrat` in `configs/sweep.yaml`):

```
I = Q × Σ x_q (x_q − 1) / (N (N − 1))
```

where `Q` is the number of quadrats, `x_q` the diseased cells in quadrat `q`, and `N` the
diseased cells in the field. It is undefined (NaN) when `N < 2`. A field of independent
cells scores about 15/16 with 16-cell quadrats, because a binary cell holds at most one
case; clustered fields score above that, and higher as σ shrinks.

**A new field every episode.** The first `reset` of an environment uses the field it was
built with; every later `reset` draws a new field from the same generator. The sweep
builds one environment per episode; PPO training keeps one environment per worker, so
it meets a new field every episode.

### Observation and belief

**Only the cell under the drone is observed.** A look passes that cell's true label to
the classifier, which returns the probability of disease for a held-out image of that
class (`scoutfield/perception/adapter.py`).

**Simulation assumption: every look is an independent, class-conditional draw.** The
cell's true label selects which half of the logit pool a look samples: one logit is drawn
at random from the held-out images of the cell's true class, and its probability is
reported at the current temperature. A revisit draws again, independently. A real camera
revisiting a cell would see much the same scene again, so its errors would repeat;
here they do not, and repeated looks carry more independent evidence than they would in
a field. Planners that revisit cells, and GreedyEntropy in particular, may therefore look
more robust here than they would be in a real field. The ground-truth label is used only
to choose the pool; no planner sees it.

**Belief update.** Bayesian, in odds form (`scoutfield/envs/belief.py`):

```
odds(b′) = odds(b) × [p / (1 − p)] / [π_cal / (1 − π_cal)]        odds(x) = x / (1 − x)
```

with `b` the cell's belief before the look and `p` the reported probability, clipped to
[1e-6, 1 − 1e-6]. The new belief is clipped to the same range.

`π_cal` is the **calibration prevalence**: the diseased share of the split the reference
temperature was fitted on, PlantDoc `shift_fit` for the shift-fitted condition and
PlantVillage `val_calib` for the lab-fitted one. Stage 02 records it beside the fitted
temperature (`calibration_sweep.json`, section *"2. Perception"*, *"Calibration"*), and
the sweep, the τ sweep, PPO training and the demonstration all read it from that record;
a record without it stops the run. It is never set by hand.

Why `π_cal` and not the field prior. A calibrated `p` is a posterior at the base rate of
the split it was calibrated on: its odds are that split's prior odds times the likelihood
ratio `f(image | diseased) / f(image | healthy)`. Dividing by `π_cal / (1 − π_cal)` leaves
the likelihood ratio, the evidence one image carries, and multiplying it into the cell's
odds applies that evidence at the field's own base rate. This is the standard correction
of a classifier's outputs for a change in class priors (Saerens et al., 2002). The field
prior 0.15 is therefore every cell's starting belief but not the divisor: dividing by it
would count the calibration split's base rate, far above the field's, as evidence of
disease on every look.

A report of `p = π_cal` carries no evidence and leaves the belief where it was. Temperature
still changes `p`, so a miscalibrated classifier still biases belief in one direction
rather than adding noise: an overconfident `p` moves belief too far, an underconfident one
not far enough. That mechanism is the project's contribution, not an implementation
detail.

**Confirmation.** A cell is called diseased when its belief is at least τ (`b ≥ τ`).
Only the cell under the drone can be called. A call is permanent: a called cell is never
called again. True positives and false alarms are kept apart.

**Observation vector** (206 values with the global map, 78 without):

| Part | Values | Detail |
| --- | --- | --- |
| Local patch | 75 | 5 × 5 cells around the drone, three channels in this order: belief; binary entropy of the belief in bits (0 to 1); visits squashed as `v / (1 + v)`. Flattened channel by channel. Patch cells off the grid are 0 in every channel. |
| Scalars | 3 | remaining energy as a fraction of the budget; row and column, each divided by `n − 1` |
| Global belief map | 64 | belief mean-pooled to 8 × 8. Mean, not max: max lets one confident cell dominate a region and hides the uncertainty structure the planner exists to use. A grid that does not divide by 8 is padded with the prior, not 0: 0 asserts "certainly healthy", a claim with no evidence. |
| Global position map | 64 | 1 in the 8 × 8 block holding the drone, 0 elsewhere |

`env.observation.global_belief_map: false` drops the two maps, so their contribution can
be measured.

### Reward

Used for PPO training only; the hand-written planners do not read it.

```
reward = alpha × (drop in total map entropy, in bits) + lam × (new true detections) − mu × (energy cost of the step)
```

| Weight | Value | Purpose |
| --- | --- | --- |
| `alpha` | 1.0 | rewards information: the entropy of every cell's belief, summed over the map, before the step minus after it |
| `lam` | 6.0 | rewards each new true positive; a false alarm earns nothing |
| `mu` | 0.15 | charges the energy the step cost, so wasted flight is penalised |

The weights are chosen values, held fixed for the whole run so that no result depends on
reward tuning.

### Metrics reported by the environment

| Key | Definition |
| --- | --- |
| `recall` | true positives / every diseased cell in the field; NaN on a field with no disease, and left out of every average |
| `precision` | true positives / all calls; 0 when nothing was called, flagged by `precision_defined` |
| `detections_per_joule` | true positives / energy spent: detections per abstract energy unit |
| `false_alarms` | calls on healthy cells |
| `coverage` | cells looked at least once / all cells |
| `time_to_first_detection` | the step of the first true positive; NaN when there is none, and left out of every average |

### Route measures

Reported by the environment in every mode and written, per run, to the CSVs of stages 04,
05 and 09 (averaged over a run's episodes); stage 09's summary aggregates them. They make
coverage, detections, revisits and energy comparable under the same budget.

| Key | Definition |
| --- | --- |
| `detections` | true positives called in the episode |
| `distinct_cells` | cells looked at at least once, the start cell included |
| `revisits` | looks at a cell already looked at, including the look after a refused move; `distinct_cells + revisits` = steps + 1 |
| `path_length` | cells flown while scouting: 1 per straight move, √2 per diagonal, 0 for a refused move; the flight home is not included |
| `energy_spent` | energy spent, the flight home included |
| `return_energy` | the energy charged for the flight home; 0 with the reserve off |

**Coverage ceiling.** The analytic bound for 32 × 32 at budget 640 is 0.3906, reached only
if every step is a straight move to a new cell. A Lawnmower episode from the centre
reaches it exactly: 399 straight steps of 1.6, leaving 1.6, which cannot pay for a
diagonal, and 400 distinct cells with the start.

**Termination.** Running out of energy is a genuine terminal state: there is no future
return to bootstrap. The Gymnasium wrapper reports it as `terminated=True,
truncated=False`. Getting this backwards makes SB3 bootstrap a value that does not exist,
a bug that still trains, still improves, and quietly caps final performance.

### Seeding

A run is reproducible from `(agent, seed, T, τ, σ)`, and in stage 09 from
`(agent, seed, T, τ, σ, condition)`; the condition is part of each stage 09 run's id. The
field's generator is a child
stream spawned from one `numpy.random.SeedSequence([seed, round(1000 × σ)])`
(`scoutfield/utils/seeding.py`); the classifier's image draws and the planner each use a
generator seeded with `seed`. `T` and τ enter no seed, so at one seed every temperature
and threshold meets the same fields (common random numbers), and differences come from
the manipulation rather than from luck. An energy condition enters no seed either, so
every stage 09 condition meets the same fields and image draws as stage 04. No unseeded generator, clock or process id
enters the field, the environment or the planners; `tests/test_independence.py` checks.

### Energy conditions

Stage 09 (`experiments/09_energy_sensitivity.py`, settings under `energy_sensitivity` in
`configs/sweep.yaml`) repeats the planner comparison with the energy model changed, one
condition at a time. Everything else is as in stage 04: the `shift_eval` pool, the
shift-fitted reference temperature, τ = 0.75, the temperature grid, the evaluation seeds,
the three cluster scales and the fields. Stage 04's reference rows are the default
condition and are not re-run. The conditions are not crossed with each other.

| Condition | Look (`hover`) | Flight (`translate`) | Budget | Reserve |
| --- | --- | --- | --- | --- |
| default (stage 04) | 1.0 | 0.6 | 640 | off |
| `return_reserve` | 1.0 | 0.6 | 640 | on |
| `look_dominated` | 1.0 | 0.2 | 480 | off |
| `equal` | 1.0 | 1.0 | 800 | off |
| `flight_dominated` | 1.0 | 2.0 | 1200 | off |

**The cost conditions hold the coverage ceiling.** Only the ratio of flight cost to look
cost can change a decision: multiplying both costs and the budget by one number changes
nothing. Each budget is therefore set to buy the same 400 straight steps as the default,
`budget = 400 × (hover + translate)`, so the coverage ceiling stays 400 / 1024 = 0.391
and only the relative price of looking and flying moves. What changes is the relative
cost of a diagonal (`hover + √2 × translate` against `hover + translate`), of a refused
move (a look only), and of wandering and revisits. The stage stops if a condition's
budget does not buy 400 straight steps (`straight_steps`).

**The flight costs are sweep values, not measurements.** In the rotary-wing power model
of Zeng, Xu and Zhang (2019), hover power is the forward-flight power at zero speed, and
the speed that minimises power is above zero, so forward-flight power is of the same
order as hover power and can be lower. The energy of a look against a cell of flight is
then set mostly by time: how long the drone hovers to capture an image against how long
it takes to fly one cell. This model defines neither, nor a cell size or an aircraft, so
the ratio is swept over a factor of 10 rather than fixed.

| Planners | Runs per condition |
| --- | --- |
| Lawnmower, GreedyEntropy, Random, Oracle | every `T`, every seed, every cluster scale: 90 each |
| PPO, `return_reserve` | the three trained policies at every `T`, seed and cluster scale, as in stage 04: 270 |
| PPO, cost conditions | the policy trained at the top-level `seed` (0), at the median cluster scale (σ = 1.5), as in the τ sweep: 30 |

PPO is evaluated as trained, at the default costs and without a reserve, in every
condition. Under the cost conditions its intervals rest on fewer runs, and on one policy.

**What is compared.** Within each condition: detections per energy unit, F1 and false
alarms per energy unit, recall, precision, coverage and the route measures, with IQM and
stratified bootstrap intervals; the three degradation spans; the ranking at each `T`.
Detections per energy unit is in each condition's own units, so across conditions it is
compared only through quantities without units: the degradation ratios, the rankings,
and the route measures, detections per episode included. Stage 09 writes
`energy_sensitivity.csv` and `energy_sensitivity_summary.json` (stage `09_energy`).

### The τ caveat

τ interacts with `T` **by construction**. A detection is confirmed when posterior belief
exceeds τ; temperature scaling moves reported confidence, so it moves how often belief
crosses any fixed threshold. Raising `T` pushes probabilities toward 0.5 and makes
crossing τ = 0.75 rarer; lowering it makes crossing commoner.

Part of any degradation ratio is therefore an effect of the threshold rather than of
miscalibration.
`experiments/05_tau_sensitivity.py` measures the underconfident-span ratio (`T` 1 → 4)
over τ ∈ {0.55, 0.60, 0.65, 0.70, 0.75, 0.85, 0.90} (`tau_sensitivity.tau_grid` in
`configs/sweep.yaml`). Baselines run every cluster scale. PPO runs the reduced grid
τ ∈ {0.60, 0.75, 0.90} (`ppo_tau_grid`) with the policy trained at the top-level `seed`
of `configs/sweep.yaml` (0), at the median cluster scale only, because its evaluation is
far slower; its τ curve therefore rests on fewer runs per point, and its value at
τ = 0.75 is not the main sweep's. **Every degradation ratio is quoted with its τ.** The
measured dependence is in `docs/RESULTS.md`, section *"4. τ sensitivity"*.

---

## 4. Planners

Every planner implements one interface, `act(obs, env) -> int`, with an optional
`reset(env)` (`scoutfield/planners/base.py`), and every planner runs in the same
environment, sees the same observation and pays the same energy.

| Planner | Module | Rule |
| --- | --- | --- |
| Lawnmower | `baselines.py` | a fixed boustrophedon sweep that ignores what it observes. Waypoints are every cell, row by row along the column axis: row 0 west to east, row 1 east to west, and so on. It starts at the waypoint nearest the start cell (the first in sweep order on a tie), moves one cell at a time towards the next waypoint, and on reaching the last turns round and follows the sweep backwards until the energy runs out. |
| GreedyEntropy | `baselines.py` | moves to the on-grid neighbour with the highest `H(b) − 0.05 × visits`, where `H(b)` is the binary entropy of the neighbour's belief in bits and `visits` its looks so far (`planners.greedy_entropy.visit_penalty` in `configs/sweep.yaml`). Not divided by move cost. Exact ties are broken uniformly at random. |
| Random | `baselines.py` | a uniformly random move among all eight, including moves off the grid, which are refused and cost a look |
| PPO | `ppo.py` | Stable-Baselines3, `MlpPolicy`, `[256, 256]` |
| Oracle | `oracle.py` | a greedy clairvoyant reference: sees the true labels; defines regret |

Each hand-written planner takes a generator seeded with the evaluation seed.

### PPO

| Parameter | Value | Note |
| --- | --- | --- |
| `total_timesteps` | 2,000,000 | "converged" means the training curve is flat at the end on **every** seed, not that a step count was reached: the mean detections per energy unit over the last 20% of episodes is within 5% of the mean over the 20% before it, computed and written into each curve file |
| `n_envs` | 8 | `SubprocVecEnv`, each seeded distinctly — sharing an env across subprocesses correlates runs and silently narrows confidence intervals |
| `n_steps` / `batch_size` | 512 / 512 | |
| `gamma` / `gae_lambda` | 0.99 / 0.95 | |
| `clip_range` | 0.2 | Schulman et al. (2017) default |
| `ent_coef` | 0.01 | detection events are rare; premature entropy collapse is the failure to watch for |
| `learning_rate` | 3e-4 | |
| Seeds | ≥3 for the learning curve, 5 for evaluation | a single seed's curve is not evidence of convergence |
| `checkpoint_freq` | 400,000 | how often resume state is pushed to the artefact store; it does not affect learning. Each push is two store commits and the store accepts 128 an hour, so a shorter interval stops training on a fast GPU. A killed session loses at most this many steps. |
| Inference device | CPU | evaluation is thousands of short episodes where per-step transfer latency dominates; GPU is slower here and CPU keeps the sweep runnable without quota |

### Oracle, and the honesty about it

The oracle is a **greedy clairvoyant reference, not a globally optimal planner.** It sees
the true labels and flies to the nearest diseased cell it has not called. Optimal routing
under an energy budget is a variant of the orienteering problem and is NP-hard, so a
genuinely optimal oracle is out of reach at 32×32. The greedy oracle is a **lower bound**
on the true ceiling and is labelled as such wherever it appears. Overstating it as "optimal" would understate every
planner's regret — the flattering direction, and reason enough to be careful.

The oracle still confirms detections *through the classifier*, so it inherits the same
miscalibration the planners face. That isolates the routing ceiling from the perception
ceiling.

---

## 5. Statistics

`configs/sweep.yaml`

| Choice | Value | Why |
| --- | --- | --- |
| Estimator | interquartile mean | RL returns are heavy-tailed and multimodal; one lucky seed drags a mean. Agarwal et al. (2021) |
| Interval | stratified bootstrap, 10,000 resamples, 95% | stratify by seed: runs sharing a seed share a field layout and classifier draws, so treating them as independent gives intervals that are too narrow — the direction that manufactures significance |
| Also report | probability of improvement | "GreedyEntropy beats Lawnmower 7.3×" is a ratio of central tendencies and says nothing about how often it wins on an individual field. A practitioner choosing a planner cares about the latter. Agarwal et al. (2021) |
| Seeds | 5 | Colas et al. (2018, 2019) |

**Never mean ± std over three seeds.** It is the commonest reason RL results fail to
replicate.

### Metrics

Declared 13 November 2026, before the full re-run.

| Metric | Role | Definition, per episode, then averaged over a run's episodes |
| --- | --- | --- |
| Detections per energy unit (`detections_per_joule`) | **primary** | confirmed true positives / energy spent, in abstract energy units |
| F1 | secondary | 2 × precision × recall / (precision + recall); 0 when both are 0 |
| False alarms per energy unit (`false_alarms_per_joule`) | secondary | confirmed false positives / energy spent |

Detections per energy unit counts true positives only, so an overconfident classifier, which
confirms more cells, can raise it while confirming more healthy cells as diseased. The two
secondary metrics expose that cost: F1 brings precision back in, and false alarms per energy unit
prices the false confirmations on the same energy scale as the primary metric. Both are
reported beside the primary metric; neither replaces it.

### Degradation spans

The detections-per-energy-unit ratio is reported over three spans of the temperature grid
(`degradation_spans` in `configs/sweep.yaml`), each as the IQM at the lower temperature
over the IQM at the higher, with a stratified bootstrap interval on the ratio and the
probability that a run at the lower temperature beats a run at the higher:

| Span | Temperatures | Pilot Lawnmower | Pilot GreedyEntropy |
| --- | --- | --- | --- |
| full | 0.3 → 4 | 13.41× | 1.84× |
| overconfident | 0.3 → 1 | 1.23× | 1.59× |
| underconfident | 1 → 4 | 10.86× | 1.16× |

The pilot values are from the earlier pilot study, read from `scoutplan/results/summary.json`
at `v1.0.0` (`dpj_iqm`; see `PROVENANCE.md`). Most of the pilot's collapse lies on the
underconfident half, so a comparison between the two studies is like-for-like only span by
span.

### Pre-registered predictions

Recorded 13 November 2026, before the run that tests them. Each is judged on the
`shift_eval` pool, relative to the shift-fitted temperature, at τ = 0.75, from the
detections-per-energy-unit IQM in `summary.json` (`degradation` for P1–P3, `cells` for P4,
`conditions` for P5). The decision rule for each is fixed here, and each is reported as
held or not held in `docs/RESULTS.md`, section *"5. Pre-registered predictions"*.

**The belief update they were registered under.** P1 to P5 were registered when the
planners' belief update divided the reported odds by the odds of the field prior
(`prior` = 0.15). On 8 December 2026 the update was corrected to divide by the odds of
the calibration prevalence `π_cal` (section *"3. Environment"*, *"Observation and
belief"*), before the run on which the predictions are judged. The predictions and their
decision rules in the table below are as registered.

| | Prediction | Pilot value | Held if |
| --- | --- | --- | --- |
| P1 | On the overconfident half (T 0.3 → 1), Lawnmower detections per joule falls modestly, and GreedyEntropy falls more. | Lawnmower 1.23×, GreedyEntropy 1.59× | both ratios are above 1, and GreedyEntropy's ratio is above Lawnmower's |
| P2 | On the underconfident half (T 1 → 4), Lawnmower detections per joule falls sharply. How sharply, with a real classifier, is the question this phase answers. | Lawnmower 10.86× | the lower bound of Lawnmower's 95% interval on the underconfident ratio is above 1, and its ratio is above its overconfident ratio |
| P3 | On the underconfident half, GreedyEntropy is less sensitive than Lawnmower. | GreedyEntropy 1.16× against Lawnmower 10.86× | GreedyEntropy's underconfident ratio is below Lawnmower's |
| P4 | PPO, trained at the shift-calibrated point, does not beat Lawnmower on detections per joule. | the pilot's REINFORCE agent lost at every temperature | at T = 1, PPO's 95% interval does not lie entirely above Lawnmower's |
| P5 | The lab-calibrated condition has lower precision than the shift-calibrated condition, for every planner. | not measured in the pilot | for every planner, precision under `lab_fitted` is below precision at T = 1 under `shift_fitted` |

"Per joule" in the registered table means per abstract energy unit, the unit described
under *"Parameters"* in section *"3. Environment"*; the wording is kept as registered.

P2 predicts a direction, not a size: the pilot's 10.86× came from a Gaussian surrogate, and
nothing here predicts that a real classifier reproduces it. Every ratio is reported with
its interval whether or not its prediction held.

---

## 6. Deployment

`configs/deployment.yaml`

The trained classifier is exported to ONNX so that it runs with ONNX Runtime alone,
without PyTorch, as an on-board computer would run it. The export reads the run's
`selected.pt` from stage `01_perception` of the artefact store (or a local copy passed with
`--checkpoint`) and writes into the gitignored artefact cache, never into the repository.

| Setting | Value | Why |
| --- | --- | --- |
| Checkpoint | `01_perception/selected.pt` | the epoch selected on `val_select` (section *"2. Perception"*, *"Checkpoint selection"*), from which every reported number was computed |
| Opset | 18 | run by every onnxruntime the `app` extra allows (1.18 and later) |
| Batch axis | dynamic | one image at a time on board; batches when replaying a pool |
| Weights | inside the `.onnx` file | one file, so one SHA-256 covers the graph and the weights |
| Equivalence inputs | 64 seeded random images, batch sizes 1 and 8 | the datasets are not on a laptop; random inputs exercise every operator numerically but say nothing about accuracy, which stage 02 measures on real images |
| Logit tolerance | 1e-4 | the sigmoid's slope is at most 0.25, so 1e-4 in a logit moves a probability by at most 2.5e-5 at `T` = 1: far below one ECE bin (1/15) and below the fourth decimal place calibration is reported to |

After every export, ONNX and PyTorch are run on the same inputs. The hard predictions
must be identical and every logit must agree within the tolerance; otherwise the export
fails. `export_record.json` travels with the file and records the checkpoint's SHA-256,
the opset, the input and output shapes, the result of the check, the git commit and
whether the working tree was clean. Exported in eval mode, the model has dropout
switched off, so it serves point estimates only; MC-dropout cannot be run from it.

### Latency

Latency is measured on the exported file with ONNX Runtime's CPU execution provider,
because the target is a CPU-only on-board computer. It times the model call alone, not
image decoding or resizing, and it is measured on the machine that runs the script,
which for the reported figures is a laptop, not drone hardware.

| Setting | Value | Why |
| --- | --- | --- |
| Batch size | 1 | a scout classifies one view at a time |
| Warm-up calls | 50, discarded | the first calls pay for allocation and cache warm-up once per flight, not per image |
| Timed calls | 500 | about 25 calls above the 95th percentile, so that percentile is not set by one slow call |
| Repeats | 3 | a laptop's clock moves with temperature and turbo state; every repeat is recorded and the spread reported |
| Threads | ONNX Runtime default, and 1 | the default uses every physical core; 1 shows the cost when the classifier gets one core beside other work |
| Statistics | median and 95th percentile | tail latency decides whether a deadline is missed, and the mean hides it |

Every measurement records the machine, read from the system rather than typed: CPU
model, physical and logical cores, RAM, operating system, whether a laptop was on mains
power (on battery the CPU is throttled), and the ONNX Runtime and Python versions.

### The deployed path on real photographs

The export check uses seeded random inputs, so it tests the graph but not image decoding
or preprocessing. `experiments/08_check_demo_logits.py` closes that gap on real imagery:
every demonstration sample photograph goes through the deployed path (NumPy and Pillow
preprocessing, then the exported classifier on the CPU) and its logit is compared with
the logit stage 02 recorded for the same photograph with PyTorch. The tolerance is the
export's, 1e-4, and every prediction must agree. The record is
`demo_logit_check.json` (setting `demo.sample_check_file`).

### The PPO policy, exported

For the demonstration the PPO policy trained with seed 0 (`policy` in
`configs/deployment.yaml`) is exported to ONNX as well: the actor only, observation in
and one score per action out, the deterministic action being the highest score, as
Stable-Baselines3 chooses it. The export is accepted only if the ONNX and
Stable-Baselines3 policies choose the same action on every one of at least 1,000
observations from PPO's own episodes in the real environment, at T = 0.3, 1 and 4.

### The demonstration

The demonstration (`scoutfield/app/streamlit_app.py`) reproduces the experiment's
conditions rather than restating them. Its settings are in `configs/deployment.yaml`
under `demo`; the conditions it reproduces are read from the sweep's own configuration.

| Element | As in the experiment |
| --- | --- |
| Classify panel temperature | the experiment's T: a multiplier on the shift-fitted temperature, so T = 1 shows the calibrated probability |
| Image preprocessing | NumPy and Pillow, held equal to the training code's evaluation transform by a test |
| Plan panel observations | the stored PlantDoc `shift_eval` logit pool, scaled by the shift-fitted temperature times T |
| Field, energy, τ grid | `configs/ppo_field32.yaml` and `configs/sweep.yaml`, read, not repeated |
| Planners | Lawnmower and GreedyEntropy (`scoutfield/planners/baselines.py`); PPO through its exported policy |
| Default seed | chosen by `experiments/08_choose_demo_seed.py`: among 30 candidates, the seed whose single episodes at T = 1 and T = 4 are closest, in mean relative difference, to the sweep's IQM for the three planners |
| Sample images | chosen by rule from the stage 02 pools: correct images at evenly spaced quantiles of confidence and the most confident mistakes |
| Compare panel | the run's `summary.json`, the same file `docs/RESULTS.md` quotes |

The Plan panel shows one episode, not a measured result, and says so; the Compare panel
shows the measured result. Each panel states on screen whether it computes live on the
server (Classify, Plan, Analyse your leaves) or shows the run's stored results (Compare).
The Compare chart's vertical axis is linear, so a planner with no detections at a
temperature is drawn at zero rather than dropped, and the caption names the temperature
from which no planner confirms a cell, read from `summary.json`. Where a span's high
temperature had no detections the degradation table reads "no finite ratio: no detections
at the high T". The page and every figure draw each planner in one colour-blind-safe
colour (Okabe & Ito, 2008) with one marker and line style, named for the reader rather
than by its data key (`scoutfield/analysis/planner_style.py`), and energy is labelled in
abstract units throughout. The field is labelled as simulated. Sample images are
PlantDoc (CC BY 4.0, credited on the page) and, on the laptop only, PlantVillage (CC
BY-NC-SA 4.0).

**Analyse your leaves.** A fourth panel takes a visitor's own photographs and runs each
through the same deployed path: the same preprocessing, the exported classifier and the
shift-fitted temperature. Settings are under `demo.upload`.

| Element | Rule | Why |
| --- | --- | --- |
| Per image | prediction, calibrated probability at T = 1, the probability at the lowest and highest T of the sweep (0.3 and 4), the raw logit | the instrument shown on the visitor's own image: the prediction stays, the confidence moves |
| Uncertain | calibrated probability strictly between 1 − τ and τ (0.25 and 0.75 at τ = 0.75, read from `configs/ppo_field32.yaml`) | the planners confirm a cell at τ, so an image in this band is one a planner would confirm neither way |
| Batch summary | counts by prediction, the uncertain share, one sentence on what the classifier can and cannot say | the visitor reads the batch, not only single images |
| Report | CSV of the numbers, and a Markdown summary with the run, the fitted temperature, τ, the table, the limits and the privacy statement | numbers and stated limits, never the images |
| Limits per batch | 10 files, 10 MB each, 24 megapixels each (checked from the file header before decoding) | bounds memory; files beyond a limit are refused by name |
| Privacy | images read from memory, never written to disk or to the store; one full-size image decoded at a time across all visitors | stated on the page; a test asserts that analysing a batch opens no file for writing |

The stated limits, on the page and in the report: two classes only, with no disease
name or severity; trained on PlantVillage laboratory images and calibrated on held-out
PlantDoc field images; not a diagnosis; and any image gets a prediction, including one
that shows no leaf. The panel is an interface to the trained classifier, not a
measurement: its outputs are not part of the reported results.

Memory, measured on the laptop of `docs/RESULTS.md`, section "8. Deployment", running
from the store: 221 MB after the page loads, and a peak working set of 524 MB with the
worst batch the limits allow (ten 24-megapixel JPEGs of 9.1 MB each). Visitors on a
hosted copy share one process; a second visitor at the same moment adds their uploaded
files (up to 100 MB), but no second full-size decoded image.

A hosted copy runs on Streamlit Community Cloud at <https://scoutfield.streamlit.app/>;
its limits are in `docs/REPRODUCING.md`, section "7. Running the demonstration".

---

## 7. Where results live

Every stage reads its inputs from, and writes its outputs to, one public Hugging Face
dataset repository named in `configs/artifacts.yaml`, under `runs/<run_id>/<stage>/`. Each
run's `manifest.json` records every file's SHA-256, the commit of this repository that
produced it, and the files each stage read, so every number traces to its exact inputs.
The run's final CSV and JSON files are also copied into `results/`, and
`results/RUN.json` records which run and store revision they came from;
`docs/REPRODUCING.md` shows how to download a run and check it. The figures in
`figures/` are drawn from those `results/` files by figure scripts kept outside the
repository, so every number a figure shows can be checked against a tracked results file.

---

## 8. References

- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021).
  Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS 34*.
- Ahmad, A., Saraswat, D., & El Gamal, A. (2023). A survey on using deep learning
  techniques for plant disease diagnosis and recommendations for development of
  appropriate tools. *Smart Agricultural Technology, 3*, 100083.
- Colas, C., Sigaud, O., & Oudeyer, P.-Y. (2018). How many random seeds? Statistical
  power analysis in deep reinforcement learning experiments. *arXiv:1806.08295*.
- Colas, C., Sigaud, O., & Oudeyer, P.-Y. (2019). A hitchhiker's guide to statistical
  comparisons of reinforcement learning algorithms. *arXiv:1904.06979*.
- Frenkel, L., & Goldberger, J. (2022). Calibration of medical imaging classification
  systems with weight scaling. *MICCAI 2022*.
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing
  model uncertainty in deep learning. *ICML 2016*. https://arxiv.org/abs/1506.02142
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern
  neural networks. *ICML 34*.
- Heck, D. W., et al. (2021). Spatial pattern analysis of plant disease epidemics.
  *Phytopathology*.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable
  predictive uncertainty estimation using deep ensembles. *NIPS 2017*.
  https://arxiv.org/abs/1612.01474
- Morisita, M. (1962). Iσ-index, a measure of dispersion of individuals. *Researches on
  Population Ecology, 4*(1), 1–7. https://doi.org/10.1007/BF02533903
- Okabe, M., & Ito, K. (2008). *Color universal design (CUD): How to make figures and
  presentations that are friendly to colorblind people*. J\*Fly.
  https://jfly.uni-koeln.de/color/
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a
  classifier to new a priori probabilities: A simple procedure. *Neural Computation,
  14*(1), 21–41. https://doi.org/10.1162/089976602753284446
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal
  policy optimization algorithms. *arXiv:1707.06347*.
- Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). PlantDoc: A
  dataset for visual plant disease detection. *Proceedings of the 7th ACM IKDD CoDS and
  25th COMAD*, 249–253. https://doi.org/10.1145/3371158.3371196
- Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional
  neural networks. *ICML 36*.
- Zeng, Y., Xu, J., & Zhang, R. (2019). Energy minimization for wireless communication
  with rotary-wing UAV. *IEEE Transactions on Wireless Communications, 18*(4), 2329–2345.
  https://arxiv.org/abs/1804.02238
