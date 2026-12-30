from __future__ import annotations

from pathlib import Path

import pandas as pd


class BlatMixin:
    """BLAT each group against an external reference sequence column."""

    def blat_match(
        self,
        reference_dataset,
        group_col: str,
        output_dir: str | Path | None = None,
        blat_exe: str | Path | None = None,
        min_score: int = 20,
        min_identity: float = 100,
        tile_size: int = 11,
        step_size: int = 5,
        min_match: int = 1,
        rep_match: int = 2253,
        keep_fasta: bool = True,
        save_summary: bool = True,
        summary_filename: str = "blat_group_summary.csv",
        store_key: str = "blat_match",
        verbose: bool = True,
    ):
        """Match every group against one external reference column.

        ``reference_dataset`` is one column of reference sequences, for
        example ``reference_df["Sequence"]``. It is not taken from this
        SeqEval table. Sequences in each ``group_col`` value are the BLAT
        queries. The returned table, also stored in ``trust.results``, has
        one row per group with matched and unmatched query counts.

        trust.results[f"{store_key}_sequences"] maps each original group
        value to a DataFrame with one row per query. Use df_position with
        trust.df.iloc at calculation time. df_index and query_sequence retain
        the original label and sequence. alignments contains all PSL records
        for the query, or an empty list when it has no hits.
        """
        from seqeval.tools.blat import blat_group_match

        if group_col not in self.trust.df.columns:
            raise ValueError(f"Group column {group_col!r} was not found.")
        reference = _reference_sequences(reference_dataset)
        if reference.empty:
            raise ValueError("reference_dataset does not contain any sequences.")

        sequence_store_key = f"{store_key}_sequences"
        sequence_results = {}
        summary = blat_group_match(
            df=self.trust.df,
            database=reference,
            query_group=None,
            sequence_col=self.sequence_col,
            group_cols=[group_col],
            database_name="reference",
            output_dir=output_dir,
            blat_exe=blat_exe,
            min_score=min_score,
            min_identity=min_identity,
            tile_size=tile_size,
            step_size=step_size,
            min_match=min_match,
            rep_match=rep_match,
            keep_fasta=keep_fasta,
            save_summary=save_summary,
            summary_filename=summary_filename,
            verbose=verbose,
            sequence_results=sequence_results,
        )
        self.trust.results[store_key] = summary
        self.trust.results[sequence_store_key] = sequence_results
        self._record(
            "blat_match",
            group_col=group_col,
            n_reference=int(len(reference)),
            store_key=store_key,
            sequence_store_key=sequence_store_key,
        )
        return summary


def _reference_sequences(reference_dataset) -> pd.Series:
    """Accept one DataFrame column, such as ``reference_df["Sequence"]``."""
    if isinstance(reference_dataset, pd.DataFrame):
        if reference_dataset.shape[1] != 1:
            raise ValueError(
                "reference_dataset must be one column, for example reference_df['Sequence']."
            )
        reference = reference_dataset.iloc[:, 0]
    elif isinstance(reference_dataset, pd.Series):
        reference = reference_dataset
    else:
        raise TypeError(
            "reference_dataset must be one DataFrame column, "
            "for example reference_df['Sequence']."
        )
    reference = reference.dropna().astype(str)
    reference = reference[reference.str.len() > 0]
    return reference.reset_index(drop=True)
