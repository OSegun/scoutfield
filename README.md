# scoutfield

**Does a classifier's miscalibration change where a drone should fly?** scoutfield answers
with a fine-tuned EfficientNet-B0 crop-disease classifier, temperature scaling at fixed
accuracy, and a PPO planner on a simulated 32 × 32 field under an energy budget. It asks
the question an earlier pilot study asked with a synthetic classifier, and is independent
software: see [`docs/PROVENANCE.md`](docs/PROVENANCE.md).

| | |
| --- | --- |
| **Project** | Development of a Calibration-Aware UAV Path Planning Model for Efficient Crop Disease Detection Under Limited Battery Capacity |
| **Type** | Research engineering project, Miva Open University |
| **Author** | Oluwasegun Ibrahim Odusina |
| **Supervisor** | Dr. Chukwuemeka Odi Agwu |

[![tests](https://github.com/OSegun/scoutfield/actions/workflows/ci.yml/badge.svg)](https://github.com/OSegun/scoutfield/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Status: complete for run `r2026-12-08`.** Every stage of the pipeline has run end to
> end, and the results are reported in
> [`docs/RESULTS.md`](docs/RESULTS.md).
> The classifier's ONNX latency is measured on a laptop; temperature scaling, MC-dropout
> and a deep ensemble are compared on field images. Nothing here has been peer-reviewed.
>
> **Live demonstration: <https://scoutfield.streamlit.app/>** (Streamlit Community Cloud).
> It sleeps after 12 hours without visitors; the first visit after that wakes it, which
> takes up to a minute.

---

## The idea in one paragraph

Informative path planning decides where to look next by maximising expected information
gain. It assumes the information signal it consumes is calibrated. Deep classifiers are
systematically miscalibrated, and degrade further under distribution shift. Nobody has
quantified how that calibration error propagates into planner performance — the question
falls between two literatures, because path planning assumes good uncertainty and the
calibration community never closes a control loop around it.

Temperature scaling makes the question answerable. Dividing logits by a scalar `T` is
strictly monotone, and the decision boundary sits at logit 0, so **accuracy cannot move
while confidence does.** Sweep `T`, hold accuracy fixed, and any change in planner
performance is attributable to calibration alone. That is the whole experimental design,
and it needs no budget.

## What the repository contains

| Part | What it is |
| --- | --- |
| Classifier | EfficientNet-B0 fine-tuned on PlantVillage, with PlantDoc held out as field images |
| `CNNClassifier` | the classifier behind one method, `observe(true_label)`, the environment's only contact with perception |
| Temperature sweep | calibration varied at fixed accuracy on the real classifier |
| `FieldScoutEnv` | a 32×32 simulated field whose energy budget caps coverage near 39% |
| PPO | a learned planner, trained to a flat learning curve on three seeds |
| τ sensitivity | every degradation ratio measured across a grid of confirmation thresholds |
| Uncertainty methods | temperature scaling, MC-dropout and a five-member deep ensemble compared on PlantDoc `shift_eval`, raw and with each method's fitted temperature (Figure 16); calibration only, not flown by the planners |
| Oracle and regret | a greedy clairvoyant reference and each planner's gap to it |
| Deployment | classifier and PPO policy exported and verified; latency measured on a laptop CPU; demonstration live on Streamlit Community Cloud at <https://scoutfield.streamlit.app/> and runs offline on a laptop. A Google Cloud Run copy is optional and not deployed; its container is defined in `Dockerfile` |

Results are in [`docs/RESULTS.md`](docs/RESULTS.md). Every number there is read from the
files in `results/`, which are copies of one run's outputs; if the two disagree, the
document is wrong.

---

## What this run measured

Run `r2026-12-08`: 735 evaluation runs, a 2610-run τ sweep and an 1800-run energy-model
sweep, on PlantDoc field images the classifier was never trained on, with `T` relative
to the temperature fitted on field images. Detections per energy unit at τ = 0.75 (IQM,
95% stratified bootstrap CI):

| Planner | `T` = 0.3 | `T` = 1 (calibrated) | `T` = 4 |
| --- | --- | --- | --- |
| Oracle | 0.2137 [0.1988, 0.2219] | 0.0824 [0.0818, 0.0832] | 0 |
| Lawnmower | 0.0691 [0.0602, 0.0745] | 0.0116 [0.0100, 0.0129] | 0 |
| PPO | 0.0640 [0.0598, 0.0672] | 0.0411 [0.0397, 0.0424] | 0 |
| GreedyEntropy | 0.0620 [0.0535, 0.0673] | 0.0361 [0.0314, 0.0396] | 0 |
| Random | 0.0351 [0.0309, 0.0383] | 0.0146 [0.0130, 0.0156] | 0 |

The planners' belief update corrects each reported probability for the base rate of the
images it was calibrated on (Saerens et al., 2002). Under that update a softened
classifier all but stops confirmation: at `T` = 3 only a handful of cells are called, and
at `T` = 4 no planner calls a single cell at any τ in the grid, so the underconfident
degradation ratio has no finite value. On the
overconfident half (`T` 0.3 → 1) every planner's score falls, Lawnmower's most (5.95
[4.99, 7.03]) and PPO's least (1.56 [1.45, 1.65]). At the calibrated point PPO scores 3.5
times Lawnmower's detections per energy unit. Of the five predictions registered before
the run, one held (P5), two did not (P1, P4) and two cannot be judged by their rules
because the ratios they compare are not finite; `docs/RESULTS.md`, section *"5.
Pre-registered predictions"*, has the rules and values. Rankings are the same under all
five energy models in stage 09, and keeping the energy to fly home costs about 1% of the
budget.

The classifier's own uncertainty was compared three ways on the same field images. Raw,
temperature scaling, MC-dropout and a five-member deep ensemble are all overconfident by
a similar margin (ECE 0.1337, 0.1297 and 0.1155), and each needs a fitted temperature
between 3.17 and 3.44. With it, the three end within 0.0031 ECE of each other; this is
one pool of images and not a ranking. MC-dropout's and the ensemble's spread is larger on
wrong predictions than on right ones. Details in `docs/RESULTS.md`, section *"7.
Uncertainty methods"*.

**Checkpoints and every intermediate file** (classifier weights, logit pools, PPO
policies, resume state and the run manifest) are in the public artefact store, pinned to
the revision the results were taken from:
[`runs/r2026-12-08`](https://huggingface.co/datasets/OSegun/scoutfield-artifacts/tree/3d51e66e08756d434ef13eba1a8922474d8b4a3d/runs/r2026-12-08).
`results/RUN.json` lists every file promoted into this repository with its SHA-256;
`docs/REPRODUCING.md` shows how to download the run and check it.

---

## Related work

[scoutplan](https://github.com/OSegun/scoutplan) `v1.0.0` is an earlier pilot study by the
same author. It asks the same question with a synthetic, temperature-scaled classifier on
a 12 × 12 field, a REINFORCE agent and three hand-written planners, over 195 runs, and
reports Lawnmower's detections per energy unit falling 13.4× from `T` = 0.3 to `T` = 4 at
τ = 0.75. scoutfield uses none of its code. What the pilot did, which of its results are
compared here and where they are read from are in
[`docs/PROVENANCE.md`](docs/PROVENANCE.md); the comparison itself is in `docs/RESULTS.md`,
section *"6. Comparison with the pilot, on matched spans"*.

### Known limitations

These limits apply to every result reported here.

- **The headline table pools three cluster scales.** Planner performance can vary
  strongly with σ. Aggregating over σ is a deliberate choice for the temperature
  comparison, not a claim that σ does not matter.
- **No single effect size exists without its threshold.** The degradation depends
  strongly on the confirmation threshold τ, and differently for each planner; every ratio
  is quoted at its τ.
- **The τ sweep evaluates one PPO policy.** For cost, PPO's τ runs use the seed 0 policy
  at the median cluster scale only, so its τ curve has 5 runs per point against 15 for
  each baseline.
- **Uncertainty methods are compared on calibration only.** MC-dropout and the deep
  ensemble are scored against temperature scaling on the same images, but the planners
  were flown on temperature-scaled logits only; whether either would change where a drone
  flies is not measured. The comparison is not at fixed accuracy, and the ensemble's
  members share their ImageNet starting weights.
- **Deployment numbers are machine-specific.** The exported classifier's latency is
  measured on a laptop CPU, stated in `docs/RESULTS.md`, section *"8. Deployment"*; no
  drone or embedded computer was measured, and latency says nothing about the model's
  field behaviour.
- **No drone flew.** The field is simulated throughout.

---

## Install

```bash
git clone https://github.com/OSegun/scoutfield.git
cd scoutfield
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install-dev
make test
```

`make test` runs the test suite. It needs no network, no dataset and no trained model.

## Usage

The library is importable and holds no CLI. Runnable entry points live in `experiments/`.

One episode, built exactly as the evaluation sweep builds one: the field and τ from
`configs/ppo_field32.yaml`, observations drawn from the PlantDoc `shift_eval` logit pool
in the artefact store, and `T` relative to the shift-fitted temperature.

```python
from scoutfield.app import demo

settings = demo.load_settings()                              # read from configs/
pool = demo.load_pool(settings.pool_split)                   # stage 02 logit pool
reference = demo.fitted_temperature(settings.reference_condition)   # shift-fitted
run = demo.run_episode(demo.make_planner("greedy_entropy", seed=0), settings, pool,
                       reference, temperature=4.0, seed=0)   # T = 4: underconfident
print(run["info"]["detections_per_joule"], run["info"]["recall"])
```

```bash
python experiments/01_finetune_perception.py --config configs/perception.yaml
python experiments/02_calibrate.py           --config configs/perception.yaml
python experiments/03_train_ppo.py           --config configs/ppo_field32.yaml
python experiments/04_sweep.py               --config configs/sweep.yaml
python experiments/05_tau_sensitivity.py     --config configs/sweep.yaml
python experiments/09_energy_sensitivity.py  --config configs/sweep.yaml
python experiments/07_uncertainty.py train --member 1   # then 2, 3 and 4
python experiments/07_uncertainty.py evaluate
```

Same commands via `make train-perception`, `make calibrate`, `make train-ppo`, `make
sweep`, `make tau`, `make energy`.

`figures/` holds the figures, drawn from the files in `results/` by figure scripts kept
outside the repository. Every number a figure shows is in `results/`.

The demonstration is live at <https://scoutfield.streamlit.app/>. Three panels show the
coupling under the conditions the experiment measured; a fourth, "Analyse your leaves",
runs your own leaf photographs through the deployed classifier and gives a downloadable
report. Uploads are processed in memory and never saved. The classifier tells healthy
from diseased only, names no disease, and is not a diagnosis. The hosted copy reads the
public artefact store and offers only the PlantDoc sample images. To run it yourself
(settings in `configs/deployment.yaml`):

```bash
make app            # reads the public artefact store
make demo-fill      # once, online: copies what the app reads into .demo_offline/
make app-offline    # reads only that folder; runs with the network off
```

Reproducing any specific number: [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

---

## Architecture

```
  configs/*.yaml                    every parameter, read at run time
        │
  ┌─────▼──────────────────────────────────────────────────────────┐
  │ scoutfield                                                     │
  │  perception/  EfficientNet-B0, temperature scaling,            │
  │               MC-dropout and ensembles (stage 07),             │
  │               CNNClassifier.observe(true_label)                │
  │  envs/        disease field, belief update, energy model,      │
  │               FieldScoutEnv, Gymnasium adapter                 │
  │  planners/    Lawnmower, GreedyEntropy, Random, oracle, PPO    │
  │  analysis/    IQM and stratified bootstrap intervals           │
  │  app/         ONNX export, latency, demonstration              │
  └─────┬──────────────────────────────────────────────────────────┘
        │
  experiments/01 … 08              one driver per stage, reading and
                                   writing the artefact store
```

### The one interface that matters

The environment talks to perception through exactly one method:

```python
CNNClassifier.observe(true_label: int) -> tuple[float, int]
#                                        (probability, hard_prediction)
```

The environment hands over the true label of the cell under the drone; the classifier
draws a held-out image of that class, runs it through the network and returns the
temperature-scaled probability with the hard prediction. Everything downstream — belief
update, energy accounting, reward, every planner — sees only that pair. If a result
changes with `T`, the classifier's calibration is the only thing that changed.
`tests/test_instrument.py` fails if the signature drifts.

---

## Layout

```
scoutfield/
├── scoutfield/                 the library — importable, small, no CLI
│   ├── perception/             datasets · model · train · metrics · calibrate · adapter
│   ├── envs/                   disease_field · belief · energy · field_env · gym_wrapper
│   ├── planners/               base · baselines · oracle · ppo
│   ├── analysis/               stats — IQM, stratified bootstrap, P(improvement)
│   ├── app/                    export_onnx · inference · streamlit_app
│   └── utils/                  paths · seeding · checkpoint
│
├── experiments/                runnable entry points, one per pipeline stage
├── configs/                    YAML — no hyperparameter lives in code
├── notebooks/                  Kaggle kernels, git-tracked, synced via the API
├── docs/                       METHOD.md · REPRODUCING.md · RESULTS.md · PROVENANCE.md
├── tests/                      unit and contract tests; no network or model needed
├── results/                    one run's final results, copied from the artefact store
├── figures/                    figures drawn from results/ outside the repository
└── checkpoints/                created locally, untracked
```

`docs/METHOD.md` lists every hyperparameter and the citation behind it, so the
implementation can be checked against the method without reading the code.
`docs/REPRODUCING.md` maps each reported number to the exact command that produces it.
`docs/RESULTS.md` holds the numbers themselves and is written *from* the summary
files. `docs/PROVENANCE.md` lists every component, the module that implements it and the
third-party libraries it uses.

---

## Compute

Everything runs on free-tier Kaggle. No budget, no paid data, no purchased hardware.

Kaggle supplies the GPU and nothing else — the code lives here and is installed into the
notebook, never pasted into it. A notebook that contains logic is a bug.

Each notebook's first cell clones this repository and installs from the clone. Cloning
rather than only pip-installing is deliberate: `experiments/` and `configs/` are not
packaged, so a pip install alone would leave the drivers and the YAML configs missing.

```python
subprocess.run(["git", "clone", "--depth", "1", REPO, "/kaggle/working/scoutfield"])
# then, from inside the clone:
#   pip install -r requirements-kaggle.txt
#   pip install -e . --no-deps
```

The notebooks are in `notebooks/`; the cell above is `notebooks/_bootstrap.py`, with its
settings in `configs/kaggle.yaml`.

Internet **on**, accelerator **GPU T4 x2** (None for the CPU-only sweep notebook), and the
`HF_TOKEN` secret attached to each notebook. Sessions are
killed at nine hours and much sooner when idle, so every long job pushes its progress to
the artefact store and resumes from there when the notebook is run again. See
`notebooks/README.md`.

```bash
pip install kaggle                                   # credentials at ~/.kaggle/kaggle.json
kaggle kernels push -p notebooks/01_perception_finetune   # local -> Kaggle, one notebook
```

---

## Pipeline stages

Each stage, the driver that runs it, and the check it must pass. Their results are in
`docs/RESULTS.md`.

| Stage | Driver | What it does | Check |
| --- | --- | --- | --- |
| 01 | `01_finetune_perception.py` | fine-tunes EfficientNet-B0 on PlantVillage, with PlantDoc held out | accuracy and per-class ECE reported on both sets; checkpoint reproducible from a seed |
| 02 | `02_calibrate.py` | fits the lab and shift temperatures and sweeps `T` relative to each | accuracy invariant to 4 d.p. across `T`; signed error changes sign at `T` = 1 |
| 03 | `03_train_ppo.py` | trains PPO on the 32×32 field, three seeds | learning curve flat at the end on every seed; coverage ceiling checked before training |
| 04 | `04_sweep.py` | flies every planner at every `T`, seed and cluster scale | every planner meets the same fields and pays the same energy |
| 05 | `05_tau_sensitivity.py` | repeats the comparison over a grid of τ | each ratio reported as a curve over τ, not a single number |
| 09 | `09_energy_sensitivity.py` | repeats the comparison with a return reserve, and at three ratios of flight cost to look cost | every condition meets the same fields as stage 04; every cost condition holds the coverage ceiling |
| 07 | `07_uncertainty.py` | compares temperature scaling, MC-dropout and a deep ensemble | all three scored on the same images and the same axis |
| 08 | `08_*.py` | exports the classifier and the PPO policy to ONNX and measures latency | predictions identical after export; latency measured on stated hardware |

The oracle and each planner's regret against it are computed within stage 04. The
demonstration is live at <https://scoutfield.streamlit.app/>.

---

## Ground rules

The rules every result here follows.

1. **Seed everything.** A run that does not reproduce from `(agent, seed, T, τ, σ)` is
   not a result.
2. **Baselines get the same observation and pay the same energy.** Never advantage the
   proposed method through the interface.
3. **No number is hard-coded into a document.** Results are read from summary
   files, so text and data cannot drift apart.
4. **Negative results are reported.** A prediction that does not hold, or a planner that
   loses, is stated plainly.
5. **Results and figures are written only by the code that produces them, never by
   hand.** A wrong figure means wrong code or wrong data.

---

## Citing

Cite this repository, the release a number appears in, and the run it comes from — see
[`CITATION.cff`](CITATION.cff).

```bibtex
@software{odusina2026scoutfield,
  author  = {Odusina, Oluwasegun Ibrahim},
  title   = {Development of a Calibration-Aware {UAV} Path Planning Model for Efficient
             Crop Disease Detection Under Limited Battery Capacity},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/OSegun/scoutfield},
  note    = {Research engineering project, Miva Open University.
             Supervisor: Dr. Chukwuemeka Odi Agwu. Results: run r2026-12-08
             in the Hugging Face artefact store}
}
```

The earlier pilot study, cited as related work:

```bibtex
@software{odusina2026scoutplan,
  author  = {Odusina, Oluwasegun Ibrahim},
  title   = {{ScoutPlan}: calibration-aware active sensing for energy-constrained aerial
             crop scouting},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/OSegun/scoutplan}
}
```

MIT licensed. See [`LICENSE`](LICENSE).

## References

Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep
reinforcement learning at the edge of the statistical precipice. *NeurIPS 34*.

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural
networks. *ICML 34*.

Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a
classifier to new a priori probabilities: A simple procedure. *Neural Computation,
14*(1), 21–41. https://doi.org/10.1162/089976602753284446

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy
optimization algorithms. *arXiv:1707.06347*.

Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural
networks. *ICML 36*.

---

**Suggested GitHub topics:** `reinforcement-learning` `computer-vision`
`uncertainty-quantification` `calibration` `informative-path-planning` `pytorch`
`stable-baselines3` `precision-agriculture` `uav` `reproducible-research`
