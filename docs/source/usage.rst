Usage
=====

Installation
------------

From the repository root, install the evaluation package:

.. code-block:: bash

   pip install -e .

For the full GPU benchmark environment, follow ``README.rst`` and run
``setup_env.sh`` with the required local FlashAttention wheel. Activate
``SeqEval`` before launching benchmark runs.

Sequence evaluation
-------------------

.. code-block:: python

   import pandas as pd
   from seqeval import SeqEval

   evaluation = SeqEval(pd.DataFrame({"Sequence": ["ACGT", "GGGG"]}))
   evaluation.cal.add_GC_content()
   evaluation.save("seqeval_state.pkl")

See ``docs/api-guide.md`` and ``tutorials/SeqEval_tutorial.ipynb`` for more
examples. Benchmark configs live in ``Runs/configs/`` and use scripts under
``Tools/``. Update the external resource paths before running them.
