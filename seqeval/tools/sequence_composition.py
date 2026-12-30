import pandas as pd
import numpy as np


def calculate_gc(df: pd.DataFrame, sequence_col: str, output_col: str = "GC_content",) -> pd.DataFrame:
    seqs = df[sequence_col].astype(str)
    gc = (
        seqs.str.count("G")
        +
        seqs.str.count("C")
    )
    length = seqs.str.len()
    df[output_col] = gc / length
    return df



def calculate_complexity(df: pd.DataFrame, sequence_col: str, output_col: str = "complexity_score",) -> pd.DataFrame:

    sequences = df[sequence_col].astype(str)

    scores = []

    for seq in sequences:

        counts = {
            "A": seq.count("A"),
            "C": seq.count("C"),
            "G": seq.count("G"),
            "T": seq.count("T"),
        }

        length = sum(counts.values())

        if length == 0:
            scores.append(float("nan"))
            continue


        entropy = 0.0

        for count in counts.values():

            if count > 0:
                p = count / length
                entropy -= p * np.log2(p)


        # normalize maximum entropy log2(4)=2
        scores.append(
            entropy / 2
        )


    df[output_col] = scores

    return df


def calculate_max_repeat(df: pd.DataFrame, sequence_col: str, output_col: str = "max_repeat_length",) -> pd.DataFrame:

    sequences = df[sequence_col].astype(str)

    repeat_lengths = []

    for seq in sequences:

        if len(seq) == 0:
            repeat_lengths.append(0)
            continue

        max_run = 1
        current_run = 1

        previous = seq[0]

        for base in seq[1:]:

            if base == previous:
                current_run += 1
            else:
                max_run = max(
                    max_run,
                    current_run
                )
                current_run = 1
                previous = base

        max_run = max(
            max_run,
            current_run
        )

        repeat_lengths.append(max_run)


    df[output_col] = repeat_lengths

    return df


def calculate_max_tandem_repeat(df: pd.DataFrame, sequence_col: str, output_col: str = "max_tandem_repeat_length", min_unit_size: int = 2, min_copies: int = 2,) -> pd.DataFrame:
    """
    Longest substring made of >= min_copies consecutive copies
    of a unit whose length is >= min_unit_size.

    For a candidate unit size p, positions with seq[i] == seq[i + p]
    form runs; a run of length L corresponds to a tandem repeat tract
    of length L + p, i.e. (L + p) / p copies of the unit.
    """

    sequences = df[sequence_col].astype(str)

    tandem_lengths = []

    for seq in sequences:

        n = len(seq)

        # need at least min_copies complete copies of the smallest unit
        if n < min_unit_size * min_copies:
            tandem_lengths.append(0)
            continue

        arr = np.array(list(seq))

        best = 0

        for p in range(min_unit_size, n // min_copies + 1):

            matches = arr[:-p] == arr[p:]

            # lengths of consecutive True runs in `matches`
            changes = np.diff(
                np.concatenate(([False], matches, [False])).astype(np.int8)
            )
            run_starts = np.where(changes == 1)[0]
            run_ends = np.where(changes == -1)[0]

            if run_starts.size == 0:
                continue

            max_run = int((run_ends - run_starts).max())

            # tract length = max_run + p requires >= min_copies copies,
            # i.e. max_run >= p * (min_copies - 1)
            if max_run >= p * (min_copies - 1):
                best = max(best, max_run + p)

        tandem_lengths.append(best)


    df[output_col] = tandem_lengths

    return df


def calculate_max_dispersed_repeat(df: pd.DataFrame, sequence_col: str, output_col: str = "max_dispersed_repeat_count", unit_size: int = 3,) -> pd.DataFrame:
    """
    Maximum number of (possibly non-adjacent) occurrences of any
    unit of length `unit_size` within each sequence.

    Occurrences are counted without overlap (like str.count), i.e.
    as disjoint copies. Unlike `calculate_max_tandem_repeat`, the
    copies do NOT need to be positionally consecutive.
    """

    sequences = df[sequence_col].astype(str)

    repeat_counts = []

    for seq in sequences:

        n = len(seq)

        if n < unit_size:
            repeat_counts.append(0)
            continue

        units = {seq[i:i + unit_size] for i in range(n - unit_size + 1)}

        # str.count is non-overlapping, so copies are disjoint
        repeat_counts.append(max(seq.count(u) for u in units))

    df[output_col] = repeat_counts

    return df


def calculate_kmer_diversity(df: pd.DataFrame, sequence_col: str, output_col: str = "kmer_diversity", kmer_size: int = 3, normalize: bool = True,) -> pd.DataFrame:
    """
    Shannon entropy of the k-mer frequency spectrum of each sequence.

    K-mers are collected with an overlapping sliding window.
    High entropy means the sequence is built from diverse units;
    low entropy means a few k-mers dominate (repetitive sequence).
    When `normalize` is True, entropy is divided by the achievable
    maximum log2(min(4**kmer_size, num_windows)), giving [0, 1].
    """

    sequences = df[sequence_col].astype(str)

    scores = []

    for seq in sequences:

        n = len(seq)
        num_windows = n - kmer_size + 1

        if num_windows <= 0:
            scores.append(float("nan"))
            continue

        counts = {}

        for i in range(num_windows):
            kmer = seq[i:i + kmer_size]
            counts[kmer] = counts.get(kmer, 0) + 1

        entropy = 0.0

        for count in counts.values():
            p = count / num_windows
            entropy -= p * np.log2(p)

        if normalize:
            max_entropy = np.log2(min(4 ** kmer_size, num_windows))
            entropy = entropy / max_entropy if max_entropy > 0 else 0.0

        scores.append(entropy)

    df[output_col] = scores

    return df


def _valid_dna_kmers(sequence: str, kmer_size: int) -> list[str]:
    """Return overlapping A/C/G/T k-mers, skipping windows with other bases."""
    sequence = str(sequence).upper()
    valid = set("ACGT")
    return [
        sequence[start : start + kmer_size]
        for start in range(len(sequence) - kmer_size + 1)
        if set(sequence[start : start + kmer_size]).issubset(valid)
    ]


def _knn_mean_distance(distance_matrix: np.ndarray, k_neighbors: int) -> np.ndarray:
    """Average distance from each row to its nearest other rows."""
    n_rows = distance_matrix.shape[0]
    if n_rows <= 1:
        return np.full(n_rows, np.nan)
    neighbor_count = min(k_neighbors, n_rows - 1)
    masked = distance_matrix.copy()
    np.fill_diagonal(masked, np.inf)
    nearest = np.partition(masked, kth=neighbor_count - 1, axis=1)[:, :neighbor_count]
    return nearest.mean(axis=1)


def _kmer_frequency_matrix(sequences: list[str], kmer_size: int) -> np.ndarray | None:
    """Count valid k-mers and convert each sequence to a frequency vector."""
    tokens = [_valid_dna_kmers(sequence, kmer_size) for sequence in sequences]
    vocabulary: dict[str, int] = {}
    for sequence_tokens in tokens:
        for token in sequence_tokens:
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)
    if not vocabulary:
        return None

    counts = np.zeros((len(sequences), len(vocabulary)), dtype=float)
    for row, sequence_tokens in enumerate(tokens):
        for token in sequence_tokens:
            counts[row, vocabulary[token]] += 1
    row_sums = counts.sum(axis=1)
    row_sums[row_sums == 0] = 1.0
    return counts / row_sums[:, None]


def _pairwise_distance(frequencies: np.ndarray, metric: str) -> np.ndarray:
    """Pairwise distance after k-mer frequencies are row-normalized."""
    if metric == "cosine":
        norms = np.linalg.norm(frequencies, axis=1)
        norms[norms == 0] = 1.0
        normalized = frequencies / norms[:, None]
        similarity = np.clip(normalized @ normalized.T, -1.0, 1.0)
        return 1.0 - similarity
    if metric == "euclidean":
        squared = np.sum(frequencies * frequencies, axis=1, keepdims=True)
        return np.sqrt(np.maximum(squared + squared.T - 2.0 * frequencies @ frequencies.T, 0.0))

    try:
        from sklearn.metrics import pairwise_distances
    except ImportError as exc:
        raise ImportError(
            "knn k-mer diversity supports cosine and euclidean directly. "
            f"metric={metric!r} requires scikit-learn."
        ) from exc
    return pairwise_distances(frequencies, metric=metric)


def _group_knn_kmer_diversity(
    sequences: list[str],
    k_neighbors: int,
    kmer_size: int,
    metric: str,
) -> np.ndarray:
    """Average k-nearest k-mer distance for sequences that belong to one group."""
    diversity = np.full(len(sequences), np.nan)
    if len(sequences) <= 1 or max(map(len, sequences), default=0) < kmer_size:
        return diversity
    frequencies = _kmer_frequency_matrix(sequences, kmer_size)
    if frequencies is None:
        return diversity
    return _knn_mean_distance(
        _pairwise_distance(frequencies, metric),
        k_neighbors,
    )


def calculate_knn_kmer_diversity(
    df: pd.DataFrame,
    sequence_col: str,
    group_col: str,
    output_col: str = "knn_kmer_diversity",
    k_neighbors: int = 4,
    kmer_size: int = 7,
    metric: str = "cosine",
) -> pd.DataFrame:
    """Average k-mer distance to the nearest sequences inside each group.

    Each row is compared only with other rows that share ``group_col``.
    Sequences become overlapping A/C/G/T k-mer frequency vectors. The value
    is the mean distance to the ``k_neighbors`` nearest sequences, excluding
    the sequence itself. Groups with fewer than two sequences are NaN.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column {group_col!r} was not found.")
    if k_neighbors <= 0:
        raise ValueError("k_neighbors must be positive.")
    if kmer_size <= 0:
        raise ValueError("kmer_size must be positive.")

    diversity = np.full(len(df), np.nan)
    positions = np.arange(len(df))
    grouped = df[[group_col]].copy()
    grouped["_seqeval_position"] = positions
    for _, group in grouped.groupby(group_col, dropna=False, sort=False):
        group_positions = group["_seqeval_position"].to_numpy()
        sequences = df.iloc[group_positions][sequence_col].astype(str).tolist()
        diversity[group_positions] = _group_knn_kmer_diversity(
            sequences,
            k_neighbors=k_neighbors,
            kmer_size=kmer_size,
            metric=metric,
        )
    df[output_col] = diversity
    return df


def _window_gc_fractions(sequence: str, window_size: int, step: int) -> list[float]:
    """GC fraction of each full window, stepping until the sequence end."""
    sequence = str(sequence).upper()
    length = len(sequence)
    if length < window_size:
        return []
    is_gc = np.fromiter(
        (base in {"G", "C"} for base in sequence),
        dtype=np.int16,
        count=length,
    )
    cumulative = np.empty(length + 1, dtype=np.int32)
    cumulative[0] = 0
    np.cumsum(is_gc, out=cumulative[1:])
    starts = np.arange(0, length - window_size + 1, step)
    counts = cumulative[starts + window_size] - cumulative[starts]
    return (counts / window_size).tolist()


def calculate_synthesizability_gc(
    df: pd.DataFrame,
    sequence_col: str,
    gc_col: str = "synthesizability_GC",
    ratio_col: str = "synthesizability_GC_ratio",
    window_size: int = 30,
    step: int = 1,
    gc_low: float = 0.3,
    gc_high: float = 0.7,
) -> pd.DataFrame:
    """Record sliding-window GC fractions and the share inside an open interval.

    Windows are ``window_size`` bases long and advance by ``step``. The last
    window ends on the final base. ``gc_col`` stores one fraction per window.
    ``ratio_col`` is the fraction of those windows whose GC content is strictly
    inside ``(gc_low, gc_high)``. Sequences shorter than the window get an
    empty list and a missing ratio.
    """
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    if step < 1:
        raise ValueError("step must be at least 1.")
    if not gc_low < gc_high:
        raise ValueError("gc_low must be smaller than gc_high.")

    window_values = []
    ratios = []
    for sequence in df[sequence_col].astype(str):
        fractions = _window_gc_fractions(sequence, window_size, step)
        window_values.append(fractions)
        if not fractions:
            ratios.append(np.nan)
            continue
        values = np.asarray(fractions, dtype=float)
        inside = np.count_nonzero((values > gc_low) & (values < gc_high))
        ratios.append(inside / values.size)

    df[gc_col] = window_values
    df[ratio_col] = ratios
    return df