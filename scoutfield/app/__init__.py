"""
The deployable part of ScoutField.

The experiments answer a research question. This package turns the answer into
something a person can run: the classifier exported to ONNX, its inference latency
measured on stated hardware, and an interface in front of it.

Measure latency, do not estimate it. An estimate is not a result, and "runs at
interactive speed on commodity hardware" is a claim that has to be earned with a
number and a stated machine.
"""
