# Provenance

## scoutfield is independent software

scoutfield is self-contained. Every component it runs, from the disease field to the
planners, is written for scoutfield from its own specification, in
[`docs/METHOD.md`](METHOD.md). It installs, imports, copies and adapts no code from any
other project of the author's. The test `tests/test_independence.py` fails if any module
under `scoutfield/`, `experiments/` or `tests/` imports a top-level module named `env`,
`field`, `agents`, `perception`, `experiment`, `run_jobs`, `scipy_free` or `scoutplan`,
and if importing the package loads any of them.

## The earlier pilot study

**scoutplan** is a separate, earlier pilot study by the same author:

- repository: <https://github.com/OSegun/scoutplan>
- version: tag `v1.0.0`
- cited as software:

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

The pilot asks whether a classifier's calibration error, at fixed accuracy, changes how
well a drone planner finds crop disease under an energy budget. It answers with a
synthetic instrument: a surrogate classifier whose reported confidence is temperature
scaled at a fixed accuracy of 0.816. It flies a 12 × 12 simulated field with three
hand-written planners and a REINFORCE agent, in NumPy only, over six temperatures and
five seeds: 195 executed runs.

### How scoutfield relates to it

scoutfield asks the same question and changes the parts the pilot could not test:

| | Pilot (scoutplan v1.0.0) | scoutfield |
| --- | --- | --- |
| Classifier | synthetic surrogate at fixed accuracy | EfficientNet-B0 fine-tuned on PlantVillage, scored on PlantDoc field images |
| Field | 12 × 12 | 32 × 32, budget capping coverage near 39% |
| Learned planner | REINFORCE, NumPy | PPO, Stable-Baselines3 |
| Implementation | the pilot's own | scoutfield's own, throughout |

The first column describes the pilot; nothing in it is part of scoutfield. The two
projects share the question, the temperature-scaling instrument as an idea, and the
temperature grid 0.3 to 4, so their ratios can be set side by side.

### Pilot results docs/RESULTS.md compares against

[`docs/RESULTS.md`](RESULTS.md), section "6. Comparison with the pilot, on matched spans",
sets this project's degradation ratios beside the pilot's. The pilot's values are read from
`scoutplan/results/summary.json` at `v1.0.0` (the `dpj_iqm` entries: detections per
energy unit, interquartile mean):

| Planner | Full, T 0.3 → 4 | Overconfident, T 0.3 → 1 | Underconfident, T 1 → 4 |
| --- | --- | --- | --- |
| Lawnmower | 13.41× | 1.23× | 10.86× |
| GreedyEntropy | 1.84× | 1.59× | 1.16× |

The table gives, for each planner, how many times higher detections per energy unit are
at the lower temperature of a span than at the higher one. A comparison is like-for-like
only span by span, because most of the pilot's full-span ratio lies on the
underconfident half.

## Components

| Component | Module | Lines |
| --- | --- | --- |
| Disease field (Neyman–Scott process, Morisita index) | `scoutfield/envs/disease_field.py` | 106 |
| Belief update, entropy, confirmation rule | `scoutfield/envs/belief.py` | 92 |
| Move set, step cost, stopping rule, return reserve | `scoutfield/envs/energy.py` | 93 |
| Scouting environment | `scoutfield/envs/field_env.py` | 502 |
| Gymnasium adapter | `scoutfield/envs/gym_wrapper.py` | 83 |
| Planner interface | `scoutfield/planners/base.py` | 21 |
| Lawnmower, GreedyEntropy and Random planners | `scoutfield/planners/baselines.py` | 148 |
| Oracle (greedy clairvoyant reference) | `scoutfield/planners/oracle.py` | 114 |
| PPO training and planner | `scoutfield/planners/ppo.py` | 352 |
| Datasets, splits, leakage check | `scoutfield/perception/datasets.py` | 827 |
| Classifier network | `scoutfield/perception/model.py` | 101 |
| Fine-tuning | `scoutfield/perception/train.py` | 474 |
| Calibration metrics (ECE, signed error, NLL, Brier) | `scoutfield/perception/metrics.py` | 172 |
| Temperature fitting and sweep | `scoutfield/perception/calibrate.py` | 493 |
| MC-dropout and deep ensemble | `scoutfield/perception/uncertainty.py` | 267 |
| Classifier adapter (`observe(true_label)`) | `scoutfield/perception/adapter.py` | 324 |
| Interquartile mean and bootstrap intervals | `scoutfield/analysis/stats.py` | 168 |
| Results summary | `scoutfield/analysis/summary.py` | 319 |
| Field statistics | `scoutfield/analysis/environment.py` | 44 |
| Planner colours, markers and display names | `scoutfield/analysis/planner_style.py` | 76 |
| ONNX export of the classifier | `scoutfield/app/export_onnx.py` | 630 |
| ONNX export of the PPO policy | `scoutfield/app/export_policy.py` | 244 |
| Inference on the exported classifier | `scoutfield/app/inference.py` | 137 |
| Demonstration logic | `scoutfield/app/demo.py` | 888 |
| Demonstration interface | `scoutfield/app/streamlit_app.py` | 511 |
| Artefact store | `scoutfield/utils/artifacts.py` | 434 |
| Resumable jobs | `scoutfield/utils/checkpoint.py` | 155 |
| Seeding | `scoutfield/utils/seeding.py` | 77 |
| Configuration loading | `scoutfield/config.py` | 53 |
| Paths and device | `scoutfield/utils/paths.py`, `scoutfield/utils/device.py` | 101, 51 |

Each row names one part of the system, the file that implements it, and the length of
that file in lines, comments and docstrings included. Package `__init__.py` files are
not listed. The counts come from this command, run at the repository root:

```bash
git ls-files 'scoutfield/*.py' | xargs wc -l
```

## Third-party libraries

| Library | Purpose | Version floor |
| --- | --- | --- |
| NumPy | arrays, the field, belief and every random generator | 1.24 |
| PyYAML | reading `configs/*.yaml` | 6.0 |
| huggingface_hub | the public artefact store every stage reads and writes | 0.24 |
| PyTorch | fine-tuning and running the classifier | 2.2 |
| torchvision | the EfficientNet-B0 backbone and image transforms | 0.17 |
| Pillow | reading images | 10.0 |
| Gymnasium | the environment interface PPO trains through | 0.29 |
| Stable-Baselines3 | the PPO implementation | 2.3 |
| Matplotlib | the demonstration's charts | 3.7 |
| ONNX | exporting the classifier and the policy | 1.16 |
| ONNX Runtime | running the exported models in the demonstration | 1.18 |
| onnxscript | required by PyTorch's ONNX exporter | 0.1 |
| Streamlit | the demonstration interface | 1.35 |
| pytest | tests | 8.0 |
| Ruff | linting | 0.5 |

Each row gives a library scoutfield depends on, what it is used for, and the lowest
version `pyproject.toml` accepts. The core install needs only the first three; the rest
come with the optional extras named in `pyproject.toml`.
