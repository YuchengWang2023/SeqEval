from __future__ import annotations


class SequenceMetricsMixin:
    """Whole-dataset sequence composition and repeat metrics."""

    def _apply_sequence_metric(self, function, output_col: str, **kwargs):
        result = function(
            self.trust.df,
            sequence_col=self.sequence_col,
            output_col=output_col,
            **kwargs,
        )
        self.trust.df[output_col] = result[output_col]
        return self.trust.df

    def add_GC_content(self, output_col: str = "GC_content"):
        """Add the fraction of G and C bases in every sequence."""
        from seqeval.tools.sequence_composition import calculate_gc

        result = self._apply_sequence_metric(calculate_gc, output_col)
        self._record("add_GC_content", output_col=output_col)
        return result

    def add_complexity_score(self, output_col: str = "complexity_score"):
        """Add normalized nucleotide Shannon entropy for every sequence."""
        from seqeval.tools.sequence_composition import calculate_complexity

        result = self._apply_sequence_metric(calculate_complexity, output_col)
        self._record("add_complexity_score", output_col=output_col)
        return result

    def add_max_repeat_length(self, output_col: str = "max_repeat_length"):
        """Add the longest homopolymer run length for every sequence."""
        from seqeval.tools.sequence_composition import calculate_max_repeat

        result = self._apply_sequence_metric(calculate_max_repeat, output_col)
        self._record("add_max_repeat_length", output_col=output_col)
        return result

    def add_max_tandem_repeat_length(
        self,
        output_col: str = "max_tandem_repeat_length",
        min_unit_size: int = 6,
        min_copies: int = 2,
    ):
        """Add the longest adjacent multi-base tandem repeat length."""
        from seqeval.tools.sequence_composition import calculate_max_tandem_repeat

        result = self._apply_sequence_metric(
            calculate_max_tandem_repeat,
            output_col,
            min_unit_size=min_unit_size,
            min_copies=min_copies,
        )
        self._record(
            "add_max_tandem_repeat_length",
            output_col=output_col,
            min_unit_size=min_unit_size,
            min_copies=min_copies,
        )
        return result

    def add_max_dispersed_repeat_count(
        self,
        output_col: str = "max_dispersed_repeat_count",
        unit_size: int = 3,
    ):
        """Add the largest non-overlapping count of a dispersed repeat unit."""
        from seqeval.tools.sequence_composition import calculate_max_dispersed_repeat

        result = self._apply_sequence_metric(
            calculate_max_dispersed_repeat,
            output_col,
            unit_size=unit_size,
        )
        self._record(
            "add_max_dispersed_repeat_count",
            output_col=output_col,
            unit_size=unit_size,
        )
        return result

    def add_kmer_diversity(
        self,
        output_col: str = "kmer_diversity",
        kmer_size: int = 3,
        normalize: bool = True,
    ):
        """Add per-sequence Shannon diversity of overlapping k-mers."""
        from seqeval.tools.sequence_composition import calculate_kmer_diversity

        result = self._apply_sequence_metric(
            calculate_kmer_diversity,
            output_col,
            kmer_size=kmer_size,
            normalize=normalize,
        )
        self._record(
            "add_kmer_diversity",
            output_col=output_col,
            kmer_size=kmer_size,
            normalize=normalize,
        )
        return result

    def add_knn_kmer_diversity(
        self,
        group_col: str,
        output_col: str = "knn_kmer_diversity",
        k_neighbors: int = 4,
        kmer_size: int = 7,
        metric: str = "cosine",
    ):
        """Add the mean k-mer distance to the nearest sequences in each group."""
        from seqeval.tools.sequence_composition import calculate_knn_kmer_diversity

        result = self._apply_sequence_metric(
            calculate_knn_kmer_diversity,
            output_col,
            group_col=group_col,
            k_neighbors=k_neighbors,
            kmer_size=kmer_size,
            metric=metric,
        )
        self._record(
            "add_knn_kmer_diversity",
            group_col=group_col,
            output_col=output_col,
            k_neighbors=k_neighbors,
            kmer_size=kmer_size,
            metric=metric,
        )
        return result

    def add_synthesizability_GC(
        self,
        gc_col: str = "synthesizability_GC",
        ratio_col: str = "synthesizability_GC_ratio",
        window_size: int = 30,
        step: int = 1,
        gc_low: float = 0.3,
        gc_high: float = 0.7,
    ):
        """Add sliding-window GC fractions and the share inside (0.3, 0.7)."""
        from seqeval.tools.sequence_composition import calculate_synthesizability_gc

        result = calculate_synthesizability_gc(
            self.trust.df,
            sequence_col=self.sequence_col,
            gc_col=gc_col,
            ratio_col=ratio_col,
            window_size=window_size,
            step=step,
            gc_low=gc_low,
            gc_high=gc_high,
        )
        self.trust.df[gc_col] = result[gc_col]
        self.trust.df[ratio_col] = result[ratio_col]
        self._record(
            "add_synthesizability_GC",
            gc_col=gc_col,
            ratio_col=ratio_col,
            window_size=window_size,
            step=step,
            gc_low=gc_low,
            gc_high=gc_high,
        )
        return result
