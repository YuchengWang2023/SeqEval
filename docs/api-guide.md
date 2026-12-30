# SeqEval

SeqEval is a focused refactor of the original sequence-evaluation project. The
top-level class is `SeqEval`; calculations are exposed through `obj.cal`.
There are no
`within`, `between`, `pipe`, or `train` namespaces.

## Quick start

```python
import pandas as pd
from seqeval import SeqEval

df = pd.DataFrame(
    {
        "Sequence": ["ACGTACGT", "GGGGTTTT", "ATATATAT"],
        "source": ["natural", "model_a", "model_b"],
    }
)

trust = SeqEval(df, sequence_col="Sequence")
trust.cal.add_GC_content()
trust.cal.add_complexity_score()
trust.cal.add_kmer_diversity(kmer_size=3)

trust.save("seqeval_state.pkl")
restored = SeqEval.load("seqeval_state.pkl")
```

Files can also be read directly:

```python
trust = SeqEval.from_file("sequences.tsv", sequence_col="Sequence")
```

Supported input formats are CSV, TSV, FASTA/FNA, and plain-text sequences.

## Calculation API

The following methods process the complete `trust.df` without grouping:

- `add_GC_content`
- `add_complexity_score`
- `add_max_repeat_length`
- `add_max_tandem_repeat_length`
- `add_max_dispersed_repeat_count`
- `add_kmer_diversity`
- `add_seq2function_embedding`
- `add_DNABERT2_embedding`
- `add_kmer_embedding`
- `add_seq2function_prediction`
- `add_seq2function_attribution`
- `add_seqlets`
- `add_seqlet_features`
- `add_motif_features`
- `add_motif_diversity`
- `add_motif_recovery`

`add_motif_features` scans the complete DataFrame in one pass:

```python
trust.cal.add_motif_features()
```

`blat_match` compares every group in `trust.df` with an external reference
column. The reference is not taken from `trust.df`.

```python
summary = trust.cal.blat_match(
    reference_dataset=reference_df["Sequence"],
    group_col="Tools",
    output_dir="blat_output",
)
```

The summary has one row per group, including `n_query_matched` and
`n_query_unmatched`. It is written under `output_dir` and stored in
`trust.results["blat_match"]`.

The same call also stores one DataFrame per original tool name in
`trust.results["blat_match_sequences"]`. A custom `store_key="other"` uses
`"other_sequences"` for these details. The summary and CSV stay unchanged.

```python
by_tool = trust.results["blat_match_sequences"]
queries = by_tool["AdaLead"]
row = queries.iloc[0]
source_row = trust.df.iloc[row["df_position"]]
hits = pd.DataFrame(row["alignments"])
```

Each row represents one query, including unmatched queries. `qName` is the
tool-local FASTA ID. `matched` and `n_alignments` describe the hits, and
`alignments` holds a list of all 21-field PSL records (empty for no hits).
`df_position` is the zero-based row position at calculation time, even when
index labels repeat. `df_index` and `query_sequence` retain the original label
and sequence for checking the mapping if rows are later reordered. These
details are saved with the object and do not require the PSL files to reload.

## Batch calculation

Use `from seqeval import BatchConfig, batch_calculate` to run all selected
metrics for SingleCell and CellType tasks in one call, or
`evaluation.cal.calculate_all(...)` for one object. See the
[batch calculation guide](batch-calculation.md) for input mappings, model
resources, stage selection, outputs and the command-line script.

## Seqlet metrics

`trust.cal.add_seqlet_features()` adds only these four per-sequence columns:

| Column | Meaning |
| --- | --- |
| `n_valid_pos_seqlets_aug` | Number of positive seqlets and motif-derived seqlets that pass the entropy threshold. |
| `n_valid_pos_seqlet_with_matched_motif_aug` | Number of those seqlets with a qualifying motif match. |
| `valid_pos_seqlets_pair_uniq_aug` | Fraction of pairs that are nonredundant under the k-mer and reverse-complement matching rule. |
| `valid_adjacent_heterotypic_seqlets_aug` | Number of seqlets whose nearest neighbor passes the k-mer and motif nonredundancy rules. |

Motif-derived seqlets do not count their own source motif as a match. Pair
uniqueness is `NaN` with fewer than two valid augmented seqlets; the adjacent
metric is `NaN` with fewer than `min_seqlets` (default: 3).

```python
trust.cal.add_seqlet_features(
    attribution_key="seq2function_attribution",
    seqlet_key="seqlets",
    motif_scan_key="motif_scan",
)
```

The required attribution maps, extracted seqlets and motif scan must already
exist in `trust.results`. Parameters, the four-column grouping and the number
of overlap-suppressed seqlets are saved in
`trust.results["seqlet_feature_details"]`; output column names and parameters
are recorded in `trust.history`. Combinatorial pair tables are not generated.

## Result storage

Columns produced per sequence are added to `trust.df`. Non-tabular results,
including attribution maps, seqlets, motif scan positions, and BLAT summaries,
are stored in `trust.results`. Vector feature names are stored in
`trust.feature_names`, and every public calculation records a structured entry
in `trust.history`.

## Optional dependencies

The basic sequence metrics and k-mer embedding require only NumPy and pandas.
FIMO motif scanning requires `pymemesuite`; seqlet extraction requires
`modisco-lite`; model-based methods require their corresponding PyTorch model
packages. DNABERT-2 is run through the conda environment given by `conda_env`.
BLAT requires a BLAT executable supplied through `blat_exe` or configured in
`seqeval/tools/blat.py`.

## Tool ranking

Rank tools globally or independently inside each dataset/category. Larger
values rank first unless `higher_is_better=False` is supplied.

```python
ranks = trust.rank_tools(
    value_col="score",
    tool_col="tool",
    aggregation="topn",  # mean, max, or topn
    top_n=10,
    category_col="dataset",  # omit for one global ranking
)
```

For `topn`, the score is the arithmetic mean of the largest `top_n` available
values in each group. Missing numeric values are excluded rather than converted
to zero.
