# Batch calculation

The batch workflow follows `Step1_Cal.py`: one call runs sequence composition,
GC synthesizability, repeats, k-mer diversity/embedding, model embeddings and
activity predictions, motif features/diversity/recovery, attribution/seqlets,
the four retained seqlet metrics, and BLAT.

## Python interface

```python
from seqeval import BatchConfig, batch_calculate

singlecell_results, celltype_results = batch_calculate(
    singlecell_task_seqs=singlecell_task_seqs,  # task -> DataFrame
    celltype_task_seqs=celltype_task_seqs,      # either group can be omitted
    natural_data_dict=natural_data_dict,       # task -> DataFrame or Series
    output_dir="evaluation_results",
    complete_ckpts_path=complete_ckpts_path,   # task -> local checkpoint path
    motif_enrichment=reference_motifs,         # task -> list of motif names
    bg_freq=task_backgrounds,                  # optional; task -> A/C/G/T dict
    config=BatchConfig(
        dnabert2_model_path="/path/to/DNABERT-2-117M",
        dnabert2_conda_env="dnabert2",
        blat_exe="/path/to/blat",
    ),
)
```

Each task is named `<modality>_<cell>`, such as `EpisomalMPRA_HepG2`.
Generated tables need `Sequence` and `Tools` columns by default; use
`BatchConfig(sequence_col="...", group_col="...")` for different names.
Natural tables may use `sequence` or the configured sequence column. Pass
`bg_freq=None` (the default) to estimate motif background from task sequences.
Resource mappings only need entries for tasks being computed.

The two return values map task names to complete `SeqEval` objects. Each
object retains its DataFrame, calculation history, feature names and results.
The workflow adds timings and configuration to `results["batch_calculation"]`.

## SingleCell and CellType predictions

SingleCell stores the target checkpoint prediction as `Target_activity`.
CellType predicts all three cells in the task's modality:

| Modality | Cell prediction columns |
| --- | --- |
| EpisomalMPRA | `EpisomalMPRA_HepG2`, `EpisomalMPRA_K562`, `EpisomalMPRA_SKNSH` |
| LentiMPRA | `LentiMPRA_HepG2`, `LentiMPRA_K562`, `LentiMPRA_WTC11` |

CellType sets `Target_activity` to the task cell's prediction and computes
`Specificity = Target_activity - max(other two cell predictions)`. Provide
all three modality checkpoints for CellType tasks. Embedding and attribution
use the target cell's checkpoint.

## Script and configuration

Copy `Runs/configs/batch_calculate.example.json` and replace the example
input/resource paths and reference motif names. Sequence inputs and natural
references accept CSV, TSV, FASTA/FNA and plain text. CSV/TSV sequence columns
must match `options.sequence_col` (default `Sequence`); generated tables also
need the configured group column. Supply motif names as JSON arrays under
`reference_motifs`, using names from the scanned motif database.

From a source checkout:

```bash
python scripts/batch_calculate.py --config /path/to/batch.json
```

From the repository root, the module entry point runs the same workflow:

```bash
python -m seqeval.cli --config /path/to/batch.json
```

For executable Python examples, see
[`tutorials/SeqEval_tutorial.ipynb`](../tutorials/SeqEval_tutorial.ipynb).

All relative paths, including output paths, resolve against the JSON file's
directory. `singlecell_tasks` and `celltype_tasks` are maps from task names to
sequence file paths; `natural_data` uses the same form. `checkpoints` maps task
names to checkpoint paths. `options` accepts the fields of `BatchConfig`.
No reference data is automatically loaded from a tutorial or a machine-specific
`load_results.py`.

## Outputs and resuming

```text
evaluation_results/
  SingleCell/
    EpisomalMPRA_HepG2.pkl
    EpisomalMPRA_HepG2/blat_output/
  CellType/
    EpisomalMPRA_HepG2.pkl
    EpisomalMPRA_HepG2/blat_output/
```

Groups and tasks have separate BLAT output directories. A task pickle is
written only after every selected stage succeeds, using an atomic replacement.
Existing pickle files are loaded without recalculating the task or initializing
its models. This check is based on the output filename; changing input data or
stage configuration requires `overwrite=True` in Python or `--overwrite` on
the command line. An interrupted task is rerun from its first selected stage;
already completed task pickles are reused. BLAT intermediate files can be
replaced when a task is rerun.

## Select stages or calculate one object

The default stage order is `sequence`, `models`, `dnabert2`, `motifs`,
`seqlets`, `blat`. Select a subset to run only the required work. Selecting
`seqlets` also requires `motifs`. Only selected stages need their resources.
The `sequence` stage needs NumPy and pandas only:

```python
config = BatchConfig(stages=("sequence",))
singlecell_results, _ = batch_calculate(
    singlecell_task_seqs={"EpisomalMPRA_HepG2": generated_df},
    output_dir="sequence_results",
    config=config,
)
```

For an existing object:

```python
from seqeval import SeqEval

evaluation = SeqEval(generated_df)
evaluation.cal.calculate_all(
    task="EpisomalMPRA_HepG2",
    config=BatchConfig(stages=("sequence",)),
)
evaluation.save("evaluation.pkl")
```

The object method returns the object's DataFrame and does not save a pickle
automatically. With BLAT selected, supply a per-object `output_dir`. With model
or motif stages selected, pass `complete_ckpts_path`, `reference_motifs`, and
`reference_sequences` as appropriate, plus `prediction_mode="celltype"` for
CellType prediction. Full workflows require the corresponding optional model,
FIMO, modisco-lite and BLAT installations and local resources.

Seqlet features remain limited to `n_valid_pos_seqlets_aug`,
`n_valid_pos_seqlet_with_matched_motif_aug`, `valid_pos_seqlets_pair_uniq_aug`
and `valid_adjacent_heterotypic_seqlets_aug`.
