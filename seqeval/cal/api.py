from __future__ import annotations

from .attribution import AttributionMixin
from .blat import BlatMixin
from .embeddings import EmbeddingMixin
from .motifs import MotifMixin
from .sequence import SequenceMetricsMixin


class CalculationAPI(
    SequenceMetricsMixin,
    EmbeddingMixin,
    AttributionMixin,
    MotifMixin,
    BlatMixin,
):
    """Unified calculation namespace for all supported SeqEval features."""

    def __init__(self, trust) -> None:
        self.trust = trust

    @property
    def df(self):
        """Return the live DataFrame owned by the parent SeqEval object."""
        return self.trust.df

    @property
    def sequence_col(self) -> str:
        """Return the configured sequence column name."""
        return self.trust.sequence_col

    def _record(self, operation: str, **parameters) -> None:
        """Append one structured calculation record to the history."""
        self.trust.history.append({"operation": operation, **parameters})

    def calculate_all(self, **kwargs):
        """Run the batch workflow on this object; see seqeval.batch.calculate_all."""
        from seqeval.batch import calculate_all

        return calculate_all(self.trust, **kwargs)
