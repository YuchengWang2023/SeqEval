Usage
=====

Environment setup
-----------------

Follow ``README.rst`` to create the ``SeqEval`` conda environment, install
``requirements.txt``, and install FlashAttention from the required local wheel.
Alternatively, run ``setup_env.sh`` with the wheel path. Activate ``SeqEval``
before running the notebooks or benchmark scripts.

Sequence Evaluation
-------------------

See ``tutorials/SeqEval_tutorial.ipynb`` for individual metrics, model and motif
features, seqlet metrics, BLAT, ranking, result storage, and one-call workflows.
Open the notebook from the repository root or its ``tutorials`` directory.

Benchmark configs live in ``Runs/configs/`` and use scripts under ``Tools/``.
Update the external resource paths before running them. Batch configuration
and output details are described in ``docs/batch-calculation.md``.
