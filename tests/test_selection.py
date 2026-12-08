"""
Checkpoint selection, and the PlantVillage splits it depends on.

PlantVillage is split four ways and each split has one job: ``train`` fits the
weights, ``val_select`` chooses the epoch, ``val_calib`` fits the lab temperature and
``test`` reports the in-distribution accuracy once. A split that does two jobs leaks
one into the other, and the leak is silent: every number still looks plausible.

These tests pin the order in which the splits are read during fine-tuning, the
selection rule, the halving of the validation split, and the recorded split hashes.
No datasets, no downloaded weights, no GPU.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: Every split the training code could be offered. ``val`` is offered too, so a
#: regression that reads the whole validation split is caught rather than raising.
SPLITS = ("train", "val", "val_select", "val_calib", "test", "shift_fit", "shift_eval")
HELD_BACK = ("val", "val_calib", "test", "shift_fit", "shift_eval")


def _config(**changes):
    from scoutfield.config import Config, load_config

    base = load_config(ROOT / "configs" / "perception.yaml")
    data = copy.deepcopy(base.data)
    for dotted, value in changes.items():
        section, key = dotted.split(".") if "." in dotted else (None, dotted)
        (data[section] if section else data)[key] = value
    return Config(data=data, path=base.path)


# ------------------------------------------------------------------ the rule

def _row(epoch, accuracy, nll):
    return {"epoch": epoch, "val_select_accuracy": accuracy, "val_select_nll": nll}


def test_selection_takes_the_highest_accuracy_first():
    from scoutfield.perception.train import select_epoch

    history = [_row(0, 0.90, 0.10), _row(1, 0.95, 0.40), _row(2, 0.93, 0.05)]
    assert select_epoch(history) == 1


def test_an_accuracy_tie_goes_to_the_lowest_nll_then_the_earliest_epoch():
    """A fixed sequence with a three-way accuracy tie and an NLL tie inside it."""
    from scoutfield.perception.train import select_epoch

    history = [
        _row(0, 0.9000, 0.300),
        _row(1, 0.9500, 0.200),   # tied on accuracy, higher NLL
        _row(2, 0.9500, 0.150),   # tied on accuracy and NLL with epoch 3: earlier wins
        _row(3, 0.9500, 0.150),
        _row(4, 0.9400, 0.100),   # lowest NLL, but lower accuracy
    ]
    assert select_epoch(history) == 2
    # The answer does not depend on the order the rows are listed in.
    assert select_epoch(list(reversed(history))) == 2


def test_selection_refuses_a_missing_or_non_finite_nll():
    from scoutfield.perception.train import select_epoch

    with pytest.raises(ValueError, match="no epochs"):
        select_epoch([])
    with pytest.raises(ValueError, match="not finite"):
        select_epoch([_row(0, 0.9, float("nan"))])


@pytest.mark.parametrize("key,value", [
    ("split", "test"),
    ("split", "val"),
    ("metric", "nll"),
    ("tie_breaks", ["earliest"]),
    ("tie_breaks", ["earliest", "nll"]),
])
def test_any_other_selection_rule_is_refused(key, value):
    from scoutfield.perception.train import selection_rule

    cfg = _config()
    cfg.data["selection"] = {**cfg.data["selection"], key: value}
    with pytest.raises(ValueError, match="selection"):
        selection_rule(cfg)


def test_the_configured_rule_is_the_stated_one():
    from scoutfield.perception.train import selection_rule

    rule = selection_rule(_config())
    assert rule == {"split": "val_select", "metric": "accuracy",
                    "tie_breaks": ["nll", "earliest"], "checkpoint_file": "selected.pt"}


# ------------------------------------------------------------------ training order

class _RecordingLoader:
    """A loader that writes its name into a shared log every time it is iterated."""

    def __init__(self, name, data, log):
        import torch

        self.name, self.log = name, log
        self._loader = torch.utils.data.DataLoader(data, batch_size=2, shuffle=False)
        self.dataset = self._loader.dataset

    def __iter__(self):
        self.log.append(self.name)
        return iter(self._loader)

    def __len__(self):
        return len(self._loader)


def _loaders(log, n=4, size=64):
    torch = pytest.importorskip("torch")

    out = {}
    for i, name in enumerate(SPLITS):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(n, 3, size, size, generator=g)
        y = torch.arange(n) % 2
        out[name] = _RecordingLoader(name, [(x[j], y[j], y[j]) for j in range(n)], log)
    out["meta"] = {"membership": {s: f"hash-{s}" for s in SPLITS}}
    return out


def _patched_training(monkeypatch, tmp_path, log):
    """Point ``train`` at recording loaders, an untrained network and ``tmp_path``.

    Saves of the selected checkpoint are logged too, so a test can see whether the
    selection could still change after a held-back split was read.
    """
    from scoutfield.perception import datasets, model
    from scoutfield.utils import checkpoint, paths

    loaders = _loaders(log)
    monkeypatch.setattr(datasets, "build_dataloaders", lambda config: loaders)
    monkeypatch.setattr(model, "build_model",
                        lambda config: model.BinaryClassifier(pretrained=False))
    monkeypatch.setattr(paths, "results_dir", lambda: tmp_path)
    monkeypatch.setattr(paths, "checkpoints_dir", lambda *p: tmp_path.joinpath(*p))
    real_save = checkpoint.save_training_state

    def logged_save(path, state):
        log.append(f"save:{Path(path).name}")
        return real_save(path, state)

    monkeypatch.setattr(checkpoint, "save_training_state", logged_save)
    return _config(**{"train.epochs": 3, "train.amp": False,
                      "model.freeze_backbone_epochs": 0})


def test_held_back_splits_are_read_only_after_the_selection_is_fixed(store, tmp_path,
                                                                    monkeypatch):
    """The leakage test.

    Over three epochs, ``train`` and ``val_select`` are read once per epoch. ``test``,
    ``val_calib`` and the PlantDoc halves are read only after the last epoch, after
    the last save of the selected checkpoint, and ``test`` exactly once. The whole
    ``val`` split is never read.
    """
    pytest.importorskip("torch")
    from scoutfield.perception import train as train_module

    log: list[str] = []
    cfg = _patched_training(monkeypatch, tmp_path, log)
    train_module.train(cfg, store=store)

    reads = [e for e in log if not e.startswith("save:")]
    assert reads.count("train") == 3
    assert reads.count("val_select") == 3
    assert reads.count("test") == 1
    assert "val" not in reads

    first_held = min(log.index(s) for s in HELD_BACK if s in log)
    last_train = max(i for i, e in enumerate(log) if e in ("train", "val_select"))
    last_selected_save = max(i for i, e in enumerate(log) if e == "save:selected.pt")
    assert first_held > last_train, f"a held-back split was read during training: {log}"
    assert first_held > last_selected_save, f"the selection moved after a held-back read: {log}"


def test_the_selected_checkpoint_follows_the_rule(store, tmp_path, monkeypatch):
    """Fed fixed per-epoch metrics, training keeps the epoch the rule picks.

    Epochs 1 and 2 tie on accuracy and epoch 2 has the lower NLL, so epoch 2 is
    selected, and the summary and the selected file both say so.
    """
    pytest.importorskip("torch")
    from scoutfield.perception import train as train_module
    from scoutfield.utils.checkpoint import load_training_state

    log: list[str] = []
    cfg = _patched_training(monkeypatch, tmp_path, log)
    scripted = iter([(0.90, 0.30), (0.95, 0.20), (0.95, 0.10)])

    def fake_evaluate(model, loader, device, bins):
        accuracy, nll = next(scripted)
        return {"accuracy": accuracy, "nll": nll, "ece": 0.0}, None, None

    monkeypatch.setattr(train_module, "_evaluate", fake_evaluate)
    summary = train_module.train(cfg, store=store)

    assert summary["selected_epoch"] == 2
    assert summary["selection"]["split"] == "val_select"
    assert [row["epoch"] for row in summary["history"]] == [0, 1, 2]
    state = load_training_state(tmp_path / "perception" / "selected.pt")
    assert state["epoch"] == 2
    assert (state["val_select_accuracy"], state["val_select_nll"]) == (0.95, 0.10)
    assert set(store.stage_entry("01_perception")["files"]) >= {
        "selected.pt", "last.pt", "perception_summary.json"}


class _SessionKilled(RuntimeError):
    pass


@pytest.mark.parametrize("third,expected", [((0.95, 0.10), 2), ((0.94, 0.05), 1)])
def test_a_killed_run_resumes_and_selects_over_every_epoch(store, tmp_path, monkeypatch,
                                                           third, expected):
    """Kill training during epoch 2, resume it, and select over epochs 0 to 2.

    Epoch 1 is selected before the kill. After the resume, epoch 2 is selected if it
    wins on the rule, and otherwise epoch 1's weights, pulled back from the store,
    stay selected.
    """
    pytest.importorskip("torch")
    from scoutfield.perception import train as train_module
    from scoutfield.utils.checkpoint import load_training_state

    log: list[str] = []
    cfg = _patched_training(monkeypatch, tmp_path, log)
    first = iter([(0.90, 0.30), (0.95, 0.20)])

    def dies_in_epoch_two(model, loader, device, bins):
        try:
            accuracy, nll = next(first)
        except StopIteration:
            raise _SessionKilled from None
        return {"accuracy": accuracy, "nll": nll, "ece": 0.0}, None, None

    monkeypatch.setattr(train_module, "_evaluate", dies_in_epoch_two)
    with pytest.raises(_SessionKilled):
        train_module.train(cfg, store=store)
    assert load_training_state(tmp_path / "perception" / "selected.pt")["epoch"] == 1
    (tmp_path / "perception" / "selected.pt").unlink()   # the session's disk is gone

    monkeypatch.setattr(train_module, "_evaluate", lambda *a: (
        {"accuracy": third[0], "nll": third[1], "ece": 0.0}, None, None))
    summary = train_module.train(cfg, resume=True, store=store)
    assert [row["epoch"] for row in summary["history"]] == [0, 1, 2]
    assert summary["selected_epoch"] == expected
    assert load_training_state(tmp_path / "perception" / "selected.pt")["epoch"] == expected


def test_resume_rewrites_a_selected_file_one_save_behind(tmp_path):
    """Killed between the two saves: last.pt holds the selected epoch, selected.pt does not."""
    pytest.importorskip("torch")
    from scoutfield.perception.model import BinaryClassifier
    from scoutfield.perception.train import _reconcile_selected
    from scoutfield.utils.checkpoint import load_training_state, save_training_state

    model = BinaryClassifier(pretrained=False)
    path = tmp_path / "selected.pt"
    run = {"selected_path": path, "rule": {"split": "val_select"}, "config_path": "x"}
    save_training_state(path, {"epoch": 0, "model": model.state_dict()})
    history = [_row(0, 0.90, 0.3), _row(1, 0.95, 0.2)]

    _reconcile_selected(model, history, run)
    assert load_training_state(path)["epoch"] == 1

    save_training_state(path, {"epoch": 0, "model": model.state_dict()})
    with pytest.raises(RuntimeError, match="do not belong to one run"):
        _reconcile_selected(model, history + [_row(2, 0.80, 0.1)], run)


def test_no_history_row_reports_a_held_back_split(store, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from scoutfield.perception import train as train_module

    log: list[str] = []
    cfg = _patched_training(monkeypatch, tmp_path, log)
    summary = train_module.train(cfg, store=store)
    written = json.loads((tmp_path / "perception_summary.json").read_text(encoding="utf-8"))
    for row in summary["history"] + written["history"]:
        held = [k for k in row if k.startswith(("test", "val_calib", "shift"))
                or k.startswith("val_") and not k.startswith("val_select")]
        assert not held, f"epoch {row['epoch']} logs {held}"
        assert {"val_select_accuracy", "val_select_nll", "val_select_ece"} <= set(row)


# ------------------------------------------------------------------ the splits

def _images(base, spec):
    items = []
    for rel, payload in spec:
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        items.append((path, rel.split("/")[-2]))
    return items


def _validation_items(tmp_path):
    from scoutfield.perception.datasets import content_hashes

    spec = [(f"color/Tomato___healthy/h{i:03d}.jpg", f"h{i}".encode()) for i in range(40)]
    spec += [(f"color/Tomato___Early_blight/d{i:03d}.jpg", f"d{i}".encode())
             for i in range(100)]
    # An augmented variant (same source key) and an exact copy under another name.
    spec.append(("color/Tomato___Early_blight/d005_flip.jpg", b"d5-flipped"))
    spec.append(("color/Tomato___Early_blight/unrelated.jpg", b"d7"))
    items = _images(tmp_path, spec)
    return items, content_hashes(items)


def test_the_validation_halves_partition_val_by_group_and_keep_its_balance(tmp_path):
    from scoutfield.perception.datasets import (
        _group_items,
        _split_validation,
        binarise_label,
        item_key,
    )

    items, hashes = _validation_items(tmp_path)
    parts = _split_validation(items, 0.5, seed=0, hashes=hashes)
    assert set(parts) == {"val_select", "val_calib"}

    keys = {name: {item_key(p) for p, _ in members} for name, members in parts.items()}
    assert not keys["val_select"] & keys["val_calib"]
    assert keys["val_select"] | keys["val_calib"] == {item_key(p) for p, _ in items}

    for members in _group_items(items, hashes).values():
        homes = {name for name, part in keys.items()
                 for p, _ in members if item_key(p) in part}
        assert len(homes) == 1, f"a group straddles the halves: {members}"

    healthy = {name: sum(1 - binarise_label(c) for _, c in part)
               for name, part in parts.items()}
    assert healthy == {"val_select": 20, "val_calib": 20}


def _dataset_tree(tmp_path):
    """Two tiny datasets laid out as Kaggle mounts them."""
    spec = []
    for crop in ("Tomato", "Apple"):
        spec += [(f"pv/plantvillage dataset/color/{crop}___healthy/h{i:03d}.jpg",
                  f"{crop}h{i}".encode()) for i in range(30)]
        spec += [(f"pv/plantvillage dataset/color/{crop}___Black_rot/d{i:03d}.jpg",
                  f"{crop}d{i}".encode()) for i in range(60)]
    spec += [(f"pd/PlantDoc/train/Apple leaf/h{i}.jpg", f"pdh{i}".encode())
             for i in range(20)]
    spec += [(f"pd/PlantDoc/test/Apple Scab Leaf/d{i}.jpg", f"pdd{i}".encode())
             for i in range(40)]
    _images(tmp_path, spec)
    for wrapper in ("grayscale", "segmented"):
        (tmp_path / "pv" / "plantvillage dataset" / wrapper).mkdir(parents=True)


def _indexed(tmp_path, monkeypatch, cfg):
    from scoutfield.perception import datasets

    if not (tmp_path / "pv").exists():
        _dataset_tree(tmp_path)
    roots = {"abdallahalidev/plantvillage-dataset": tmp_path / "pv",
             "nirmalsankalana/plantdoc-dataset": tmp_path / "pd"}
    monkeypatch.setattr(datasets, "data_dir", lambda slug: roots[slug])
    monkeypatch.setattr(datasets, "hash_cache_file",
                        lambda name: tmp_path / "cache" / f"{name}.json")
    return datasets.index_and_split(cfg)


def _synthetic_config(**changes):
    """The real perception config, without the recorded hashes of the real datasets."""
    cfg = _config(**changes)
    cfg.data["data"].pop("expected_membership", None)
    return cfg


def test_halving_val_leaves_every_other_split_unchanged(tmp_path, monkeypatch):
    """``train`` and ``test`` are drawn as before; only ``val`` is divided.

    Changing the halving seed moves images between the two halves and nowhere else.
    """
    from scoutfield.perception.datasets import _split_by_source, membership_hash

    a = _indexed(tmp_path, monkeypatch, _synthetic_config(**{"data.val_split_seed": 0}))
    b = _indexed(tmp_path, monkeypatch, _synthetic_config(**{"data.val_split_seed": 7}))
    assert "val" not in a["parts"]

    pv = a["datasets"]["train"]
    all_pv = [it for k in ("train", "val_select", "val_calib", "test") for it in a["parts"][k]]
    cfg = _synthetic_config()
    reference = _split_by_source(all_pv, float(cfg.section("data")["val_fraction"]),
                                 float(cfg.section("data")["test_fraction"]),
                                 int(cfg["seed"]), hashes=a["hashes"][pv])
    for name in ("train", "test"):
        assert membership_hash(a["parts"][name]) == membership_hash(reference[name])
    for name in ("train", "test", "shift", "shift_fit", "shift_eval"):
        assert membership_hash(a["parts"][name]) == membership_hash(b["parts"][name])
    halves = a["parts"]["val_select"] + a["parts"]["val_calib"]
    assert membership_hash(halves) == membership_hash(reference["val"]) == a["membership"]["val"]
    assert a["membership"]["val"] == b["membership"]["val"]


def test_a_recorded_split_hash_that_differs_stops_the_split(tmp_path, monkeypatch):
    first = _indexed(tmp_path, monkeypatch, _synthetic_config())
    recorded = {k: first["membership"][k] for k in ("train", "test", "shift_fit")}

    cfg = _synthetic_config()
    cfg.data["data"]["expected_membership"] = recorded
    assert _indexed(tmp_path, monkeypatch, cfg)["membership"]["train"] == recorded["train"]

    cfg.data["data"]["expected_membership"] = {**recorded, "test": "0" * 64}
    with pytest.raises(ValueError, match="test"):
        _indexed(tmp_path, monkeypatch, cfg)


def test_the_real_split_hashes_are_pinned():
    """The recorded hashes in the config are the ones the promoted run measured."""
    cfg = _config()
    pinned = cfg.section("data")["expected_membership"]
    recorded = json.loads((ROOT / "results" / "perception_summary.json")
                          .read_text(encoding="utf-8"))["splits"]["membership"]
    assert {"train", "val", "test", "shift_fit", "shift_eval"} <= set(pinned)
    for name, digest in pinned.items():
        assert recorded[name] == digest, name


def test_the_leakage_report_audits_four_plantvillage_splits(tmp_path, monkeypatch):
    from scoutfield.perception import datasets

    cfg = _synthetic_config()
    indexed = _indexed(tmp_path, monkeypatch, cfg)
    report = datasets.leakage_report(cfg, indexed)
    assert set(report["plantvillage"]["split_sizes"]) == {
        "train", "val_select", "val_calib", "test"}
    assert report["cross_split_duplicates"] == 0
    assert {"val", "val_select", "val_calib"} <= set(report["membership"])
