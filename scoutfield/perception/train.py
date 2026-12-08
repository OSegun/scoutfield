"""
Fine-tuning EfficientNet-B0 on PlantVillage.

Run:
    python -m scoutfield.perception.train --config configs/perception.yaml

Design constraints that are not stylistic
-----------------------------------------
**Checkpoint every epoch.** Kaggle kills sessions at nine hours and much sooner
when idle. A twelve-epoch run that has to restart from scratch because the
session dropped at epoch eleven wastes a meaningful fraction of a weekly GPU
quota. Resume must restore the optimizer, scheduler *and* RNG states — a resumed
run that reseeds is not a continuation of the run it claims to continue.

**Label smoothing stays at zero.** It is a standard accuracy trick and it
directly alters confidence calibration, which is this study's dependent variable.
Turning it on would confound the thing being measured. If it is ever enabled, it
must be swept and reported, not silently defaulted.

**One job per PlantVillage split.** ``val_select`` chooses the epoch and nothing
else; ``val_calib`` fits the lab temperature; ``test`` is read once, after the
selected epoch is fixed, to report the in-distribution accuracy. The epoch loop
(``_fit_epochs``) is given the ``train`` and ``val_select`` loaders only, so no
other split can influence which weights are kept.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

#: The only selection rule this code runs (``selection`` in configs/perception.yaml):
#: highest ``val_select`` accuracy, then lowest ``val_select`` NLL, then earliest epoch.
SELECTION_RULE = {"split": "val_select", "metric": "accuracy",
                  "tie_breaks": ["nll", "earliest"]}


def _build_optimizer(model, train_cfg):
    """AdamW with separate backbone and head learning rates.

    Two groups because the backbone is pretrained and the head is not: one
    learning rate that suits a randomly initialised head will wreck pretrained
    features.
    """
    import torch

    head, backbone = [], []
    for name, param in model.backbone.named_parameters():
        (head if name.startswith("classifier") else backbone).append(param)

    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": float(train_cfg["backbone_lr"])},
            {"params": head, "lr": float(train_cfg["lr"])},
        ],
        weight_decay=float(train_cfg["weight_decay"]),
    )


def _evaluate(model, loader, device, bins: int):
    from scoutfield.perception.calibrate import collect_logits, evaluate_at_temperature

    logits, labels, _ = collect_logits(model, loader, device=device)
    return evaluate_at_temperature(logits, labels, temperature=1.0, bins=bins), logits, labels


class ResumeRefused(RuntimeError):
    """Resume state exists but resuming was not asked for."""


def selection_rule(config) -> dict:
    """The ``selection`` block of the perception config, checked against the stated rule.

    Any other split, metric or tie rule raises: the rule is fixed before a run, and
    a config that quietly selected on another split would reintroduce the leak the
    four-way split exists to prevent.
    """
    sel = config.section("selection")
    actual = {"split": str(sel["split"]), "metric": str(sel["metric"]),
              "tie_breaks": [str(t) for t in sel["tie_breaks"]]}
    if actual != SELECTION_RULE:
        raise ValueError(
            f"selection {actual} is not the stated rule {SELECTION_RULE}: highest "
            "val_select accuracy, ties broken by lowest val_select NLL, then the "
            "earliest epoch (docs/METHOD.md, section \"2. Perception\", subsection "
            "\"Checkpoint selection\")")
    name = str(sel["checkpoint_file"])
    if not name.endswith(".pt"):
        raise ValueError(f"selection.checkpoint_file {name!r} must be a .pt file")
    return {**actual, "checkpoint_file": name}


def selected_checkpoint_file(config) -> str:
    """Store name of stage 01's selected checkpoint (``selection.checkpoint_file``)."""
    return selection_rule(config)["checkpoint_file"]


def select_epoch(history: list[dict]) -> int:
    """The epoch the selection rule picks from a training history.

    Highest ``val_select_accuracy``; among ties, lowest ``val_select_nll``; among
    ties on both, the earliest ``epoch``. Accuracies are counts over the same images,
    so a tie is exact equality. A history without a finite NLL raises.
    """
    if not history:
        raise ValueError("no epochs to select from")
    for row in history:
        if not math.isfinite(float(row["val_select_nll"])):
            raise ValueError(f"epoch {row['epoch']}: val_select NLL is not finite "
                             f"({row['val_select_nll']})")
    best = min(history, key=lambda r: (-float(r["val_select_accuracy"]),
                                       float(r["val_select_nll"]), int(r["epoch"])))
    return int(best["epoch"])


def member_files(config, member: int) -> dict[str, str]:
    """Store names of one deep-ensemble member's files (stage 07)."""
    return {"last": f"member{member}_last.pt",
            "selected": f"member{member}_{selected_checkpoint_file(config)}",
            "summary": f"member{member}_summary.json"}


def run_target(config, member: int | None = None) -> dict:
    """Where a training run files its outputs, and the seed it trains with.

    ``member=None`` is stage 01: the selected checkpoint (``selection.checkpoint_file``),
    ``last.pt`` and ``perception_summary.json`` in ``01_perception``, trained with the
    top-level ``seed``. ``member=k`` (1 to 4) is a deep-ensemble member: its own
    files in the ``uncertainty.stage`` stage, trained with
    ``uncertainty.member_seeds[k - 1]``. The PlantVillage split is drawn from the
    top-level ``seed`` either way (``perception.datasets.index_and_split``), so every
    member sees the same split and is selected by the same rule.
    """
    selected = selected_checkpoint_file(config)
    if member is None:
        return {"stage": "01_perception", "seed": int(config["seed"]), "subdir": None,
                "last": "last.pt", "selected": selected,
                "summary": "perception_summary.json"}
    unc = config.section("uncertainty")
    seeds = [int(s) for s in unc["member_seeds"]]
    n_members = int(config.section("calibration")["ensemble_members"])
    if 1 + len(seeds) != n_members:
        raise ValueError(
            f"uncertainty.member_seeds lists {len(seeds)} seeds, but "
            f"calibration.ensemble_members is {n_members}: member 0 is stage 01's "
            f"{selected}, so there must be {n_members - 1} member seeds")
    if member not in range(1, len(seeds) + 1):
        raise ValueError(f"member {member} does not exist; members 1 to {len(seeds)} "
                         f"are trained here, member 0 is 01_perception/{selected}")
    if seeds[member - 1] == int(config["seed"]):
        raise ValueError(f"member {member} would reuse the stage 01 seed "
                         f"{config['seed']}, so it would repeat member 0")
    return {"stage": str(unc["stage"]), "seed": seeds[member - 1], "subdir": "ensemble",
            **member_files(config, member)}


def _fit_epochs(model, train_loader, select_loader, *, run: dict, history: list,
                start_epoch: int) -> list:
    """Train from ``start_epoch`` and keep the epoch the selection rule picks.

    Receives the ``train`` and ``val_select`` loaders and no other: no split that
    reports a result or fits a temperature can be read while the selected epoch can
    still change. After every epoch ``last.pt`` is written (with the history, so a
    resumed run selects from every epoch) and, if this epoch is now the selected
    one, the selected checkpoint is written after it.

    ``run`` carries the training objects and settings built by ``train``.
    """
    import torch

    from scoutfield.utils.checkpoint import rng_state, save_training_state

    optimizer, scheduler, scaler = run["optimizer"], run["scheduler"], run["scaler"]
    criterion, device, use_amp = run["criterion"], run["device"], run["use_amp"]
    last_path, selected_path = run["last_path"], run["selected_path"]

    for epoch in range(start_epoch, run["epochs"]):
        model.set_backbone_trainable(epoch >= run["freeze_epochs"])
        model.train()
        running, n_seen = 0.0, 0

        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item()) * x.size(0)
            n_seen += x.size(0)

        scheduler.step()
        train_loss = running / max(n_seen, 1)

        metrics, _, _ = _evaluate(model, select_loader, device, run["bins"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_select_accuracy": metrics["accuracy"],
            "val_select_nll": metrics["nll"],
            # Logged per epoch because calibration typically degrades as training
            # accuracy saturates, and where that happens is worth knowing.
            "val_select_ece": metrics["ece"],
            "lr": scheduler.get_last_lr(),
        }
        history.append(row)
        print(
            f"epoch {epoch:>3}  loss {train_loss:.4f}  "
            f"val_select_acc {row['val_select_accuracy']:.4f}  "
            f"val_select_nll {row['val_select_nll']:.4f}  "
            f"val_select_ece {row['val_select_ece']:.4f}"
        )

        if run["checkpoint_every_epoch"]:
            save_training_state(last_path, {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "rng": rng_state(),
                "history": history,
                "config": run["config_path"],
            })

        selected = select_epoch(history) == epoch
        if selected:
            save_training_state(selected_path, _selected_state(model, row, run))

        # Pushed every epoch: a session that dies loses one epoch, not the run.
        if last_path.exists():
            member = run["member"]
            label = f"epoch {epoch}" if member is None else f"member {member} epoch {epoch}"
            store = run["store"]
            store.push(run["stage"], [last_path, selected_path] if selected else [last_path],
                       label)
    return history


def _selected_state(model, row: dict, run: dict) -> dict:
    return {
        "epoch": int(row["epoch"]),
        "model": model.state_dict(),
        "val_select_accuracy": row["val_select_accuracy"],
        "val_select_nll": row["val_select_nll"],
        "selection": run["rule"],
        "config": run["config_path"],
    }


def _reconcile_selected(model, history: list, run: dict) -> None:
    """On resume, make the selected checkpoint agree with the resumed history.

    ``last.pt`` is written before the selected checkpoint, so a session killed
    between the two leaves a history whose selected epoch is the last one while the
    selected file still holds an earlier epoch. ``last.pt``'s weights are that
    epoch's weights, so the file is rewritten from them. Any other disagreement
    raises: the selected file then belongs to a different run.
    """
    from scoutfield.utils.checkpoint import load_training_state, save_training_state

    if not history:
        return
    want = select_epoch(history)
    have = load_training_state(run["selected_path"])
    if have is not None and int(have["epoch"]) == want:
        return
    if want == int(history[-1]["epoch"]):
        save_training_state(run["selected_path"], _selected_state(model, history[-1], run))
        return
    raise RuntimeError(
        f"the resumed history selects epoch {want}, but {run['selected_path'].name} "
        f"holds epoch {None if have is None else have['epoch']}; the stored files do "
        "not belong to one run")


def train(config, resume: bool = False, store=None, member: int | None = None) -> dict:
    """Fine-tune, select an epoch, then evaluate it once, and return a summary dict.

    The summary is written to ``results/perception_summary.json`` and pushed with
    the checkpoints to stage ``01_perception``; downstream stages read these
    numbers from there and nothing hard-codes an accuracy or an ECE.

    Order: the epochs run on ``train``, each scored on ``val_select``; the selected
    epoch is reloaded; the lab temperature is fitted on ``val_calib``; ``test`` and
    the PlantDoc halves are evaluated once. ``test``, ``val_calib`` and PlantDoc are
    not read before the last epoch has finished.

    ``last.pt`` (model, optimizer, scheduler, scaler and RNG states, and the
    history) is pushed to the store after every epoch, so a killed session loses at
    most one epoch. With ``resume=True`` training continues from that file. Without
    it, an existing ``last.pt`` in the store or on disk refuses the run: silently
    starting over would overwrite a partially trained model.

    ``member=k`` trains deep-ensemble member ``k`` instead, with the same code,
    hyperparameters, split and selection rule, its own seed and its own files
    (``run_target``).
    """
    import torch
    from torch import nn

    from scoutfield.perception.calibrate import (
        collect_logits,
        evaluate_at_temperature,
        fit_temperature,
    )
    from scoutfield.perception.datasets import build_dataloaders
    from scoutfield.perception.model import build_model
    from scoutfield.utils.artifacts import get_store, git_commit
    from scoutfield.utils.checkpoint import load_training_state, restore_rng_state
    from scoutfield.utils.device import select_device
    from scoutfield.utils.paths import checkpoints_dir, repo_root, results_dir
    from scoutfield.utils.seeding import seed_everything

    rule = selection_rule(config)
    store = store or get_store()
    target = run_target(config, member)
    stage = target["stage"]
    ckpt_dir = (checkpoints_dir("perception", target["subdir"]) if target["subdir"]
                else checkpoints_dir("perception"))
    last_path, selected_path = ckpt_dir / target["last"], ckpt_dir / target["selected"]
    if not resume:
        if store.has(stage, target["last"]) or last_path.exists():
            raise ResumeRefused(
                f"resume state already exists for run {store.run_id} "
                f"({stage}/{target['last']} in the store, or {last_path}). Pass "
                "--resume (notebook 01: RESUME = True) to continue that run, or set "
                "a new run_id in configs/artifacts.yaml to start a separate one."
            )
    else:
        import shutil

        pulled = store.pull(stage, target["last"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pulled, last_path)
        selected = store.pull(stage, target["selected"], required=False)
        if selected is not None:
            shutil.copyfile(selected, selected_path)

    seed = target["seed"]
    seed_everything(seed)

    train_cfg = config.section("train")
    model_cfg = config.section("model")
    cal_cfg = config.section("calibration")
    bins = int(cal_cfg.get("ece_bins", 15))
    epochs = int(train_cfg["epochs"])

    device = select_device()
    loaders = build_dataloaders(config)
    model = build_model(config).to(device)
    optimizer = _build_optimizer(model, train_cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Label smoothing stays at zero: it alters confidence calibration, which is
    # this study's dependent variable. Enabling it would confound the measurement.
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    if label_smoothing != 0.0:
        raise ValueError(
            f"label_smoothing={label_smoothing} confounds the calibration measurement; "
            "if it is genuinely wanted it must be swept and reported, not defaulted"
        )

    use_amp = bool(train_cfg.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    run = {
        "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler,
        "criterion": nn.BCEWithLogitsLoss(), "device": device, "use_amp": use_amp,
        "bins": bins, "epochs": epochs,
        "freeze_epochs": int(model_cfg.get("freeze_backbone_epochs", 0)),
        "checkpoint_every_epoch": bool(train_cfg.get("checkpoint_every_epoch", True)),
        "last_path": last_path, "selected_path": selected_path, "store": store,
        "stage": stage, "member": member, "rule": rule, "config_path": str(config.path),
    }

    start_epoch, history = 0, []
    resumed = load_training_state(last_path) if resume else None
    if resumed is not None:
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        if resumed.get("scaler") is not None:
            scaler.load_state_dict(resumed["scaler"])
        restore_rng_state(resumed.get("rng"))
        start_epoch = int(resumed["epoch"]) + 1
        history = list(resumed.get("history", []))
        _reconcile_selected(model, history, run)
        print(f"resumed from epoch {start_epoch} of {epochs}")

    history = _fit_epochs(model, loaders["train"], loaders[rule["split"]], run=run,
                          history=history, start_epoch=start_epoch)

    # The selected epoch is now fixed. Only from here are the held-back splits read.
    selected_epoch = select_epoch(history)
    selected_state = load_training_state(selected_path)
    if selected_state is None or int(selected_state["epoch"]) != selected_epoch:
        raise RuntimeError(
            f"the history selects epoch {selected_epoch}, but {selected_path.name} holds "
            f"{None if selected_state is None else selected_state['epoch']}")
    model.load_state_dict(selected_state["model"])

    calib_logits, calib_labels, _ = collect_logits(model, loaders["val_calib"], device=device)
    fitted_t = fit_temperature(calib_logits, calib_labels)

    test_logits, test_labels, _ = collect_logits(model, loaders["test"], device=device)
    fit_logits, fit_labels, _ = collect_logits(model, loaders["shift_fit"], device=device)
    eval_logits, eval_labels, _ = collect_logits(model, loaders["shift_eval"], device=device)
    shift_logits = np.concatenate([fit_logits, eval_logits])
    shift_labels = np.concatenate([fit_labels, eval_labels])
    test_at_t = evaluate_at_temperature(test_logits, test_labels, fitted_t, bins)
    shift_at_t = evaluate_at_temperature(shift_logits, shift_labels, fitted_t, bins)
    shift_eval_at_t = evaluate_at_temperature(eval_logits, eval_labels, fitted_t, bins)
    selected_row = next(r for r in history if int(r["epoch"]) == selected_epoch)

    summary = {
        # In-distribution (PlantVillage test) accuracy: the control condition.
        "accuracy": test_at_t["accuracy"],
        # All of PlantDoc, and the shift_eval half the planners are scored on.
        # BASE_ACC is the shift_eval accuracy; see docs/METHOD.md, "BASE_ACC".
        "accuracy_shift": shift_at_t["accuracy"],
        "accuracy_shift_eval": shift_eval_at_t["accuracy"],
        "ece": test_at_t["ece"],
        "ece_shift": shift_at_t["ece"],
        "signed_calibration_error": test_at_t["signed_calibration_error"],
        "signed_calibration_error_shift": shift_at_t["signed_calibration_error"],
        # Lab-fitted, on PlantVillage val_calib. Stage 02 fits both temperatures
        # again and is the authoritative source for them.
        "lab_fitted_temperature": fitted_t,
        "selected_epoch": selected_epoch,
        "selected_val_select_accuracy": selected_row["val_select_accuracy"],
        "selected_val_select_nll": selected_row["val_select_nll"],
        "selection": rule,
        "history": history,
        "splits": loaders["meta"],
        "config": str(config.path),
        "git_commit": git_commit(),
        "seed": seed,
        "member": member,
        "device": device,
    }

    out = results_dir() / target["summary"]
    with out.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.tolist()
                  if isinstance(o, np.ndarray) else str(o))
    print(f"selected epoch {selected_epoch} on {rule['split']}; wrote {out}  "
          f"(repo root {repo_root()})")
    store.push(stage, [selected_path, last_path, out],
               "fine-tune complete" if member is None else f"member {member} complete")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/perception.yaml")
    parser.add_argument("--resume", action="store_true",
                        help="continue from 01_perception/last.pt in the store")
    args = parser.parse_args()

    from scoutfield.config import load_config

    try:
        train(load_config(args.config), resume=args.resume)
    except ResumeRefused as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
