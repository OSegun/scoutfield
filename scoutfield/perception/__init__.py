"""
Perception: a real crop-disease classifier behind one method, ``observe(true_label)``.

Modules, in the order data flows through them:

    datasets   PlantVillage (train) and PlantDoc (held-out shift test)
    model      EfficientNet-B0 with an MC-dropout-capable head
    train      fine-tuning, checkpointed per epoch
    metrics    ECE, MCE, NLL, Brier, reliability-diagram data
    calibrate  temperature fitting and the temperature sweep
    adapter    CNNClassifier, the classifier the environment observes through

``adapter`` is the hinge between images and the grid-world environment; its contract
is checked by tests/test_instrument.py.
"""

from scoutfield.perception.adapter import CNNClassifier  # noqa: F401
