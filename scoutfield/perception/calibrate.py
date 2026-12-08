"""
Calibration: fitting the temperature, sweeping it, and the alternatives.

Run:
    python -m scoutfield.perception.calibrate --config configs/perception.yaml

Three things happen here, in order
----------------------------------
1. **Fit two temperatures** by minimising NLL with the network frozen (Guo et al.,
   2017): the *lab* temperature on PlantVillage ``val_calib``, and the *shift*
   temperature on the PlantDoc ``shift_fit`` half. A lab-fitted temperature is
   overconfident under field shift, so only the shift-fitted one makes T = 1 the
   calibrated point for the condition the planners are scored on.

2. **Sweep T** relative to each fitted temperature, so the sweep varies calibration at
   fixed accuracy on a real classifier. The invariant below must hold on every sweep,
   and on ``shift_eval`` the signed error must change sign at T = 1.

3. **MC-dropout and deep ensembles**: the functions stage 07 uses to compare them
   with temperature scaling on the same axis (``scoutfield/perception/uncertainty.py``).

The invariant, restated because it is the whole experiment
----------------------------------------------------------
Temperature scaling divides logits by a scalar. The link is strictly monotone and
the decision boundary is at logit 0, so accuracy cannot move while confidence
does. Assert it:

    accs = {sweep_result[t]["accuracy"] for t in temperatures}
    assert len(accs) == 1, f"instrument broken: {accs}"

If this fails, the temperature is being applied after a softmax, or the hard
prediction is being recomputed from scaled values. It is not a tolerance issue —
the invariance is exact, to floating-point equality of the arg-max.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scoutfield.perception.metrics import (
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
    negative_log_likelihood,
    per_class_breakdown,
    reliability_data,
    signed_calibration_error,
)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic link with the logit clipped to [-60, 60], so exp() cannot overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -60, 60)))


def collect_logits(model, loader, device=None, max_batches: int | None = None):
    """Run the model over a loader once and return ``(logits, binary, fine)``.

    One forward pass, cached afterwards. Everything calibration does acts on the
    logits alone, so caching them is exact rather than approximate.
    """
    import torch

    # Shared with training: a device this build cannot target must fail here,
    # with an explanation, rather than inside the first forward pass.
    from scoutfield.utils.device import select_device
    device = select_device(device)
    model = model.to(device).eval()

    logits, binary, fine = [], [], []
    with torch.no_grad():
        for i, (x, y, y_fine) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            z = model(x.to(device, non_blocking=True))
            logits.append(z.detach().float().cpu().numpy().ravel())
            binary.append(np.asarray(y).ravel())
            fine.append(np.asarray(y_fine).ravel())

    return (
        np.concatenate(logits) if logits else np.empty(0),
        np.concatenate(binary).astype(int) if binary else np.empty(0, dtype=int),
        np.concatenate(fine).astype(int) if fine else np.empty(0, dtype=int),
    )


def evaluate_at_temperature(logits, labels, temperature: float, bins: int = 15) -> dict:
    """All calibration metrics at one temperature.

    The hard prediction comes from ``logit > 0``, never from the scaled
    probability, so accuracy is invariant to ``temperature`` by construction
    rather than by luck.
    """
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=int)
    probs = sigmoid(logits / float(temperature))
    preds = (logits > 0).astype(int)
    correct = (preds == labels).astype(float)
    conf = np.maximum(probs, 1.0 - probs)

    return {
        "temperature": float(temperature),
        "accuracy": float(correct.mean()),
        "ece": float(expected_calibration_error(conf, correct, n_bins=bins)),
        "signed_calibration_error": signed_calibration_error(probs, labels, bins),
        "maximum_calibration_error": maximum_calibration_error(probs, labels, bins),
        "nll": negative_log_likelihood(probs, labels),
        "brier": brier_score(probs, labels),
        "mean_confidence": float(conf.mean()),
        "n": int(labels.size),
    }


def fit_temperature(val_logits, val_labels) -> float:
    """Fit a single scalar T by minimising NLL on the validation split.

    Optimises log-T so T stays positive without a constraint (Guo et al., 2017).
    LBFGS over one parameter converges well within 50 iterations.
    """
    import torch

    z = torch.as_tensor(np.asarray(val_logits, dtype=np.float64), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(val_labels, dtype=np.float64), dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = loss_fn(z / torch.exp(log_t), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).item())


def sweep_temperature(logits, labels, temperatures: list[float], bins: int = 15) -> dict:
    """Evaluate accuracy, ECE, signed error, NLL and Brier at each temperature.

    Asserts accuracy invariance before returning. The invariance is exact — it
    follows from the arg-max being unmoved by a positive scalar divisor — so this
    is an equality check, not a tolerance check.
    """
    result = {float(t): evaluate_at_temperature(logits, labels, t, bins) for t in temperatures}

    accs = {r["accuracy"] for r in result.values()}
    if len(accs) != 1:
        raise AssertionError(
            f"instrument broken: accuracy varies with temperature: {sorted(accs)}. "
            "The temperature is being applied after the link function, or the hard "
            "prediction is being recomputed from scaled values."
        )
    return result


def collect_features(model, loader, device=None):
    """The head's input for every image: ``(features, binary, fine)``.

    The classifier's only dropout layer is the first layer of the head
    (``perception.model.BinaryClassifier``); everything before it is deterministic
    in eval mode. So the backbone runs once per image, and MC-dropout draws are
    taken on these features, which gives exactly the draws a full forward pass
    with dropout active would give, at a thirtieth of the cost.
    """
    import torch

    from scoutfield.utils.device import select_device

    device = select_device(device)
    model = model.to(device).eval()
    net = model.backbone
    feats, binary, fine = [], [], []
    with torch.no_grad():
        for x, y, y_fine in loader:
            f = torch.flatten(net.avgpool(net.features(x.to(device, non_blocking=True))), 1)
            feats.append(f.float().cpu())
            binary.append(np.asarray(y).ravel())
            fine.append(np.asarray(y_fine).ravel())
    return (torch.cat(feats),
            np.concatenate(binary).astype(int),
            np.concatenate(fine).astype(int))


def mc_dropout_logits(model, features, n_samples: int = 30, seed: int = 0) -> np.ndarray:
    """``n_samples`` stochastic logits per image, shape ``(n_samples, n_images)``.

    The head's dropout is applied on features from ``collect_features`` exactly as
    ``nn.Dropout`` applies it in training mode (keep each feature with probability
    1 - p, scale the kept ones by 1 / (1 - p)), and the head's other layers run as
    in eval mode. Draws come from a generator seeded with ``seed``, so they
    reproduce exactly. Calling ``collect_logits`` per draw would not work: it puts
    the model in eval mode, which switches dropout off, so every draw would be the
    same. ``tests/test_uncertainty.py`` asserts that the draws differ.
    """
    import copy

    import torch

    # A CPU copy, so the model itself is neither moved nor left in a changed mode.
    head = copy.deepcopy(model.backbone.classifier).to("cpu").eval()
    dropouts = [m for m in head if isinstance(m, torch.nn.Dropout)]
    if len(dropouts) != 1 or float(dropouts[0].p) <= 0.0:
        raise RuntimeError(
            f"MC-dropout needs exactly one dropout layer with p > 0 in the head; found "
            f"{[float(m.p) for m in dropouts]}. Without it every draw would be the same.")
    dropout = dropouts[0]
    if head[0] is not dropout:
        raise RuntimeError("MC-dropout here assumes the head's first layer is its "
                           "dropout, so the mask applies to the backbone features")
    generator = torch.Generator().manual_seed(int(seed))
    keep = 1.0 - float(dropout.p)
    draws = []
    with torch.no_grad():
        for _ in range(int(n_samples)):
            # The same operation nn.Dropout performs, with an explicit generator so
            # the draws do not depend on anything else that used the global RNG.
            mask = torch.bernoulli(torch.full(features.shape, keep), generator=generator)
            dropped = features * mask / keep
            out = dropped
            for layer in head:
                if layer is not dropout:
                    out = layer(out)
            draws.append(out.squeeze(-1).numpy().astype(float))
    return np.stack(draws)


def mc_dropout_predict(model, loader, n_samples: int = 30, device=None, seed: int = 0):
    """Predictive mean and variance under MC-dropout.

    Reports both the mean probability (comparable to the temperature-scaled
    probability) and the variance, which temperature scaling cannot produce at
    all — that difference is the reason for comparing the methods.
    """
    features, labels, fine = collect_features(model, loader, device=device)
    probs = sigmoid(mc_dropout_logits(model, features, n_samples, seed))
    return {
        "mean": probs.mean(axis=0),
        "variance": probs.var(axis=0),
        "labels": labels,
        "fine_labels": fine,
        "n_samples": int(n_samples),
    }


def deep_ensemble_predict(checkpoints: list[str], loader, config=None, device=None):
    """Ensemble prediction over independently seeded fine-tuning runs.

    Members must differ in initialisation *and* data order. Ensembling
    checkpoints that differ only in data order understates a real ensemble's
    diversity, and therefore understates its calibration benefit.

    Five members is what a weekly Kaggle quota affords; that constraint is a
    reported limitation, not a silent choice.
    """
    from scoutfield.perception.model import build_model

    if config is None:
        raise ValueError("deep_ensemble_predict needs the config used to build the members")

    members = []
    for ckpt in checkpoints:
        model = build_model(config)
        state = _load_model_state(ckpt)
        model.load_state_dict(state)
        z, labels, fine = collect_logits(model, loader, device=device)
        members.append(sigmoid(z))

    probs = np.stack(members)
    return {
        "mean": probs.mean(axis=0),
        "variance": probs.var(axis=0),
        "labels": labels,
        "fine_labels": fine,
        "n_members": len(members),
    }


def _load_model_state(checkpoint):
    """Accept either a bare state_dict or a full training checkpoint."""
    from scoutfield.utils.checkpoint import load_training_state

    state = load_training_state(checkpoint)
    if state is None:
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    return state.get("model", state)


def summarise(logits, labels, temperatures, fitted_t: float, bins: int = 15) -> dict:
    """Sweep plus the fitted-temperature reference point and per-class detail.

    The sweep is applied to *calibrated* logits — the raw logits divided by the
    fitted temperature — so that sweep T = 1 is the calibrated point. Sweeping the
    raw temperature instead would place the calibrated point somewhere other than
    1 and make "T = 4" mean a different manipulation for every network.
    """
    logits = np.asarray(logits, dtype=float)
    calibrated = logits / float(fitted_t)
    sweep = sweep_temperature(calibrated, labels, temperatures, bins)
    return {
        "fitted_temperature": float(fitted_t),
        "at_fitted_temperature": evaluate_at_temperature(calibrated, labels, 1.0, bins),
        "raw_at_unit_temperature": evaluate_at_temperature(logits, labels, 1.0, bins),
        "sweep": {f"{t:g}": v for t, v in sweep.items()},
        "sweep_is_relative_to_fitted_temperature": True,
        "per_class_at_fitted": per_class_breakdown(sigmoid(calibrated), labels, bins),
        "reliability_at_fitted": {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in reliability_data(sigmoid(calibrated), labels, bins).items()
        },
    }


#: Which fitted temperature each sweep is relative to, and which split it runs on.
#: ``shift_eval`` relative to the shift temperature is the condition the planner
#: sweep uses; ``shift_eval_lab`` is the same images relative to the lab
#: temperature, the condition a system calibrated in the lab meets in the field.
SWEEPS = {
    "val_calib": ("val_calib", "lab_fitted"),
    "test": ("test", "lab_fitted"),
    "shift_eval": ("shift_eval", "shift_fitted"),
    "shift_eval_lab": ("shift_eval", "lab_fitted"),
}

#: The split each temperature is fitted on. The diseased share of the same split is
#: recorded as that condition's calibration prevalence, the divisor of the planners'
#: belief update, so the fit and its base rate cannot come from different images.
CALIBRATION_SPLITS = {
    "lab_fitted": "val_calib",
    "shift_fitted": "shift_fit",
}


def calibration_prevalence(labels) -> float:
    """Diseased share of a calibration split's binary labels; raises if it is 0 or 1.

    A calibrated probability is a posterior at this base rate, so the belief update
    divides its odds out. A split with only one class has no finite odds.
    """
    labels = np.asarray(labels, dtype=int)
    if labels.size == 0:
        raise ValueError("calibration split is empty")
    share = float(labels.mean())
    if not 0.0 < share < 1.0:
        raise ValueError(f"calibration split has diseased share {share}; both classes "
                         "are needed for a finite calibration prevalence")
    return share


#: Pools the planners sample from: PPO trains on ``shift_fit``, the sweep scores
#: on ``shift_eval``, and ``test`` is the in-distribution control.
POOL_SPLITS = ("shift_fit", "shift_eval", "test")


def check_sign_change(sweep: dict, name: str = "shift_eval") -> None:
    """Signed error must be positive below T = 1 and negative above it.

    This is what centring the sweep on the shift-fitted temperature is for: T = 1
    is then the calibrated point under shift, so sharpening (T < 1) is
    overconfident and softening (T > 1) underconfident. If the sign does not flip,
    the sweep does not straddle the calibrated point, and the overconfident and
    underconfident spans are not what their names say. Raises rather than
    continuing.
    """
    bad = []
    for key, row in sweep.items():
        t, err = float(key), row["signed_calibration_error"]
        if (t < 1.0 and not err > 0) or (t > 1.0 and not err < 0):
            bad.append((t, err))
    if bad:
        raise AssertionError(
            f"signed calibration error on {name} does not change sign at T = 1: "
            + ", ".join(f"T={t:g} -> {e:+.4f}" for t, e in sorted(bad))
            + ". The sweep is not centred on the calibrated point; stop here."
        )


def run(config, checkpoint=None, store=None) -> dict:
    """Fit both temperatures, sweep every condition, build the pools, push them.

    Reads stage 01's selected checkpoint (``selection.checkpoint_file``) from the
    store unless ``checkpoint`` names a local file. Writes ``results/calibration_sweep.json`` and the three logit
    pools, and pushes all four to stage ``02_calibration``. The planner sweep reads
    its reference temperature, the calibration prevalence its belief update divides
    out, and its ECE column from that file, so the two stages cannot disagree about
    what a temperature meant.
    """
    from scoutfield.perception.adapter import (
        logit_pool_filename,
        pool_from_logits,
        save_logit_pool,
    )
    from scoutfield.perception.datasets import build_dataloaders
    from scoutfield.perception.model import build_model
    from scoutfield.perception.train import selected_checkpoint_file
    from scoutfield.utils.artifacts import get_store, git_commit, sha256_of
    from scoutfield.utils.paths import checkpoints_dir, results_dir

    store = store or get_store()
    cal_cfg = config.section("calibration")
    bins = int(cal_cfg.get("ece_bins", 15))
    temperatures = [float(t) for t in cal_cfg["temperature_sweep"]]
    if str(cal_cfg["fit_temperature_on"]) != CALIBRATION_SPLITS["lab_fitted"]:
        raise ValueError(
            f"calibration.fit_temperature_on is {cal_cfg['fit_temperature_on']!r}, but the "
            f"lab temperature is fitted on {CALIBRATION_SPLITS['lab_fitted']!r}")

    checkpoint = (Path(checkpoint) if checkpoint
                  else store.pull("01_perception", selected_checkpoint_file(config)))
    model = build_model(config)
    model.load_state_dict(_load_model_state(checkpoint))

    loaders = build_dataloaders(config)
    membership = loaders["meta"]["membership"]
    needed = ({split for split, _ in SWEEPS.values()} | set(POOL_SPLITS)
              | set(CALIBRATION_SPLITS.values()))
    collected = {split: collect_logits(model, loaders[split]) for split in sorted(needed)}

    fitted = {condition: fit_temperature(*collected[split][:2])
              for condition, split in CALIBRATION_SPLITS.items()}
    prevalence = {condition: calibration_prevalence(collected[split][1])
                  for condition, split in CALIBRATION_SPLITS.items()}

    sweeps = {}
    for name, (split, condition) in SWEEPS.items():
        logits, labels, _ = collected[split]
        entry = summarise(logits, labels, temperatures, fitted[condition], bins)
        entry["split"] = split
        entry["relative_to"] = condition
        entry["membership"] = membership[split]
        sweeps[name] = entry
    check_sign_change(sweeps["shift_eval"]["sweep"])

    pool_files, pools = [], {}
    for split in POOL_SPLITS:
        logits, labels, _ = collected[split]
        pool, names = pool_from_logits(logits, labels, loaders[split].dataset.items)
        path = checkpoints_dir("perception") / logit_pool_filename(split)
        save_logit_pool(path, pool, names, membership=membership[split], split=split)
        pool_files.append(path)
        pools[split] = {"membership": membership[split],
                        "n_by_class": {str(k): int(v.size) for k, v in pool.items()}}

    out = {
        "lab_fitted_temperature": fitted["lab_fitted"],
        "shift_fitted_temperature": fitted["shift_fitted"],
        "lab_fitted_calibration_prevalence": prevalence["lab_fitted"],
        "shift_fitted_calibration_prevalence": prevalence["shift_fitted"],
        "calibration_splits": dict(CALIBRATION_SPLITS),
        "sweep_is_relative_to_fitted_temperature": True,
        "sweeps": sweeps,
        "pools": pools,
        "membership": membership,
        "split_sizes": {k: v["n"] for k, v in loaders["meta"].items()
                        if isinstance(v, dict) and "n" in v},
        "checkpoint_sha256": sha256_of(checkpoint),
        "config": str(config.path),
        "git_commit": git_commit(),
    }
    path = results_dir() / "calibration_sweep.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"lab-fitted temperature:   {fitted['lab_fitted']:.4f}")
    print(f"shift-fitted temperature: {fitted['shift_fitted']:.4f}")
    for condition, split in CALIBRATION_SPLITS.items():
        print(f"{condition} calibration prevalence ({split}): {prevalence[condition]:.4f}")

    store.push("02_calibration", [path, *pool_files], "calibration sweep and logit pools")
    store.record_inputs("02_calibration")
    print(f"pushed {path.name} and {len(pool_files)} pools to run {store.run_id}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/perception.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    from scoutfield.config import load_config
    from scoutfield.utils.seeding import seed_everything

    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    run(config, args.checkpoint)


if __name__ == "__main__":
    main()
