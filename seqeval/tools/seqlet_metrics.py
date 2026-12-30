from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


DEFAULT_PARAMS = {
    "tau": 0.75,
    "pseudo_overlap_min": 6,
    "overlap_min": 4,
    "uniq_k": 6,
    "uniq_min_match": 5,
    "fraction_1": 0.75,
    "fraction_2": 0.75,
    "min_motif_ov": 1,
    "min_seqlets": 3,
}

_INT_COLUMNS = [
    "n_valid_pos_seqlets_aug",
    "n_valid_pos_seqlet_with_matched_motif_aug",
]
_FLOAT_COLUMNS = [
    "valid_pos_seqlets_pair_uniq_aug",
    "valid_adjacent_heterotypic_seqlets_aug",
]
ALL_COLUMNS = _INT_COLUMNS + _FLOAT_COLUMNS
COLUMN_GROUPS = {
    "valid_aug": ["n_valid_pos_seqlets_aug", "valid_pos_seqlets_pair_uniq_aug"],
    "matched_motif": ["n_valid_pos_seqlet_with_matched_motif_aug"],
    "adjacent_heterotypic": ["valid_adjacent_heterotypic_seqlets_aug"],
}

_RC_TABLE = str.maketrans("ACGT", "TGCA")



class _MotifSeqlet:
    """Seqlet-compatible representation of an attributed standalone motif."""

    def __init__(self, start, end, contrib_scores, sequence):
        self.start = int(start)
        self.end = int(end)
        self.contrib_scores = np.asarray(contrib_scores)
        self.sequence = np.asarray(sequence)
        self.own_motif = (self.start, self.end)


def _seqlet_entropy(contrib_scores) -> float:
    """Return normalized Shannon entropy of positive per-base attribution."""
    scores = np.asarray(contrib_scores)
    per_base = scores.sum(axis=1) if scores.ndim > 1 else scores
    weights = np.maximum(per_base, 0.0)
    total = weights.sum()
    if total <= 0 or len(weights) <= 1:
        return 0.0
    probabilities = weights[weights > 0] / total
    return float(-(probabilities * np.log2(probabilities)).sum() / np.log2(len(weights)))


def _one_hot_to_string(one_hot) -> str:
    bases = np.asarray(["A", "C", "G", "T"])
    array = np.asarray(one_hot)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError("Seqlet sequence arrays must have shape (length, 4).")
    return "".join(bases[np.argmax(array, axis=1)])


def _reverse_complement(sequence: str) -> str:
    return sequence.translate(_RC_TABLE)[::-1]


def _sliding_kmers(sequence: str, k: int) -> list[str]:
    sequence = sequence.upper()
    return [
        sequence[i : i + k]
        for i in range(len(sequence) - k + 1)
        if set(sequence[i : i + k]) <= set("ACGT")
    ]


def _kmer_match(first: str, second: str, min_match: int) -> bool:
    return (
        sum(a == b for a, b in zip(first, second)) >= min_match
        or sum(a == b for a, b in zip(first, _reverse_complement(second))) >= min_match
    )


def _seqlets_redundant(first: str, second: str, k: int, min_match: int) -> bool:
    second_kmers = _sliding_kmers(second, k)
    return any(
        _kmer_match(a, b, min_match)
        for a in _sliding_kmers(first, k)
        for b in second_kmers
    )


def _group_seqlets(seqlets, n_sequences: int) -> dict[int, list]:
    grouped = {i: [] for i in range(n_sequences)}
    for seqlet in seqlets:
        position = int(seqlet.example_idx)
        if position < 0 or position >= n_sequences:
            raise IndexError(
                f"seqlet.example_idx={position} is outside 0..{n_sequences - 1}."
            )
        grouped[position].append(seqlet)
    return grouped


def _suppress_overlaps(grouped, overlap_min: int | None):
    """Greedily retain the strongest seqlets when overlap exceeds a limit."""
    if overlap_min is None:
        return {key: list(value) for key, value in grouped.items()}, set()
    kept_by_sequence = {}
    removed_ids = set()
    for position, seqlets in grouped.items():
        ordered = sorted(
            seqlets,
            key=lambda item: float(np.asarray(item.contrib_scores).sum()),
            reverse=True,
        )
        kept = []
        regions = []
        for seqlet in ordered:
            start, end = int(seqlet.start), int(seqlet.end)
            if any(min(end, b) - max(start, a) > overlap_min for a, b in regions):
                removed_ids.add(id(seqlet))
            else:
                kept.append(seqlet)
                regions.append((start, end))
        kept_by_sequence[position] = kept
    return kept_by_sequence, removed_ids


def _prepare_motifs(
    motif_scan: pd.DataFrame,
    motif_list,
    n_sequences: int,
    sequence_length: int,
):
    scan = motif_scan.copy()
    if "ID" not in scan.columns:
        if scan.index.name == "ID":
            scan = scan.reset_index()
        else:
            raise ValueError("motif_scan must contain an 'ID' column or ID index.")
    required = {"ID", "start", "end"}
    missing = required - set(scan.columns)
    if missing:
        raise ValueError(f"motif_scan is missing required columns: {sorted(missing)}")
    if motif_list is not None:
        if "Matrix_id" not in scan.columns:
            raise ValueError("motif_list filtering requires motif_scan.Matrix_id.")
        allowed = {str(value) for value in motif_list}
        scan = scan[scan["Matrix_id"].astype(str).isin(allowed)]
    motifs = {i: [] for i in range(n_sequences)}
    for row in scan.itertuples(index=False):
        try:
            position = int(str(row.ID))
        except ValueError as exc:
            raise ValueError("motif_scan.ID values must be DataFrame row positions.") from exc
        if position < 0 or position >= n_sequences:
            continue
        start, end = sorted((int(row.start), int(row.end)))
        start = max(0, start)
        end = min(sequence_length, end)
        if end > start:
            motifs[position].append((start, end))
    return motifs


def _build_context(position, positive, occupied, motifs, per_base, mean_attr, sequences, params):
    """Build raw and motif-augmented positive seqlet sets for one sequence."""
    cb = per_base[position]
    candidates = []
    for start, end in motifs[position]:
        start = max(0, start)
        end = min(len(cb), end)
        if end <= start:
            continue
        if any(min(end, b) - max(start, a) >= 1 for a, b in occupied):
            continue
        score = float(cb[start:end].mean())
        if score > mean_attr[position]:
            candidates.append((score, start, end))
    pseudo = []
    pseudo_regions = []
    for _, start, end in sorted(candidates, reverse=True):
        if any(
            min(end, b) - max(start, a) >= params["pseudo_overlap_min"]
            for a, b in pseudo_regions
        ):
            continue
        pseudo_regions.append((start, end))
        pseudo.append(_MotifSeqlet(start, end, cb[start:end], sequences[position, start:end]))
    return {"pos": positive, "pseudo": pseudo, "motifs": motifs[position], "cb": cb}


def _matched_motifs(seqlets, motifs, cb, fraction_1, fraction_2):
    regions, hit_lists = [], []
    for seqlet in seqlets:
        start, end = int(seqlet.start), int(seqlet.end)
        if end <= start:
            continue
        own_motif = getattr(seqlet, "own_motif", None)
        seqlet_attr = float(cb[start:end].sum())
        hits = []
        for motif_start, motif_end in motifs:
            if own_motif == (motif_start, motif_end):
                continue
            overlap_start = max(start, motif_start)
            overlap_end = min(end, motif_end)
            overlap = overlap_end - overlap_start
            if overlap <= 0:
                continue
            if max(overlap / (end - start), overlap / (motif_end - motif_start)) < fraction_1:
                continue
            overlap_attr = float(cb[overlap_start:overlap_end].sum())
            motif_attr = float(cb[motif_start:motif_end].sum())
            fractions = [overlap_attr / value for value in (seqlet_attr, motif_attr) if value > 0]
            if fractions and max(fractions) >= fraction_2:
                hits.append((motif_start, motif_end))
        regions.append((start, end))
        hit_lists.append(hits)
    return regions, hit_lists


def _max_motif_overlap(first, second) -> int:
    return max(
        [0]
        + [min(a1, b1) - max(a0, b0) for a0, a1 in first for b0, b1 in second]
    )


def _pair_uniqueness(sequences, k: int, min_match: int) -> float:
    count = len(sequences)
    if count < 2:
        return np.nan
    redundant = sum(
        _seqlets_redundant(sequences[i], sequences[j], k, min_match)
        for i in range(count)
        for j in range(i + 1, count)
    )
    return 1.0 - redundant / (count * (count - 1) / 2)


def _sequence_metrics(ctx, sequence, params):
    valid_augmented = [
        item for item in ctx["pos"] + ctx["pseudo"]
        if _seqlet_entropy(item.contrib_scores) >= params["tau"]
    ]
    regions, hits = _matched_motifs(
        valid_augmented, ctx["motifs"], ctx["cb"],
        params["fraction_1"], params["fraction_2"],
    )
    uniqueness = _pair_uniqueness(
        [_one_hot_to_string(item.sequence) for item in valid_augmented],
        params["uniq_k"], params["uniq_min_match"],
    )
    adjacent_heterotypic = np.nan
    if len(regions) >= params["min_seqlets"]:
        strings = [_one_hot_to_string(sequence[start:end]) for start, end in regions]
        heterotypic = 0
        for i, region in enumerate(regions):
            distances = [
                (max(0, max(region[0], other[0]) - min(region[1], other[1])), j)
                for j, other in enumerate(regions) if j != i
            ]
            nearest = min(distances)[1]
            redundant = _seqlets_redundant(
                strings[i], strings[nearest], params["uniq_k"], params["uniq_min_match"]
            )
            motif_overlap = _max_motif_overlap(hits[i], hits[nearest])
            shared_hit = bool(hits[i]) and bool(hits[nearest]) and motif_overlap >= 1
            heterotypic += int(
                not redundant
                and motif_overlap < params["min_motif_ov"]
                and not shared_hit
            )
        adjacent_heterotypic = float(heterotypic)
    return {
        "n_valid_pos_seqlets_aug": len(valid_augmented),
        "n_valid_pos_seqlet_with_matched_motif_aug": sum(bool(hit) for hit in hits),
        "valid_pos_seqlets_pair_uniq_aug": uniqueness,
        "valid_adjacent_heterotypic_seqlets_aug": adjacent_heterotypic,
    }


def calculate_seqlet_features(
    df: pd.DataFrame,
    sequences: np.ndarray,
    attributions: np.ndarray,
    positive_seqlets,
    all_seqlets,
    motif_scan: pd.DataFrame,
    motif_list: Sequence[str] | None = None,
    params: dict | None = None,
):
    """Calculate four metrics for entropy-valid, motif-augmented seqlets.

    Return the per-sequence counts, motif-matched counts, pair uniqueness and
    adjacent-heterotypic counts, plus the calculation parameters and metadata.
    """
    sequences = np.asarray(sequences, dtype=np.float32)
    attributions = np.asarray(attributions, dtype=np.float32)
    if sequences.shape != attributions.shape or sequences.ndim != 3 or sequences.shape[-1] != 4:
        raise ValueError(
            "sequences and attributions must share shape (N, L, 4); "
            f"received {sequences.shape} and {attributions.shape}."
        )
    if len(df) != len(sequences):
        raise ValueError("The DataFrame, sequences, and attributions must have equal length.")

    options = dict(DEFAULT_PARAMS)
    if params:
        unknown = sorted(set(params) - set(options))
        if unknown:
            raise ValueError(f"Unknown seqlet metric parameters: {unknown}")
        options.update(params)
    if options["uniq_min_match"] > options["uniq_k"]:
        raise ValueError("uniq_min_match cannot exceed uniq_k.")
    for name in ("tau", "fraction_1", "fraction_2"):
        if not 0 <= options[name] <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    for name in ("pseudo_overlap_min", "uniq_k", "uniq_min_match", "min_motif_ov", "min_seqlets"):
        if not isinstance(options[name], (int, np.integer)) or options[name] < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
    if options["uniq_k"] < 1 or options["uniq_min_match"] < 1:
        raise ValueError("uniq_k and uniq_min_match must be at least 1.")
    if options["min_seqlets"] < 2:
        raise ValueError("min_seqlets must be at least 2.")
    if options["overlap_min"] is not None and (
        not isinstance(options["overlap_min"], (int, np.integer))
        or options["overlap_min"] < 0
    ):
        raise ValueError("overlap_min must be a non-negative integer or None.")

    n_sequences = len(df)
    positive_by_sequence = _group_seqlets(positive_seqlets, n_sequences)
    positive_by_sequence, removed_ids = _suppress_overlaps(
        positive_by_sequence, options["overlap_min"]
    )
    all_by_sequence = _group_seqlets(all_seqlets, n_sequences)
    if removed_ids:
        all_by_sequence = {
            key: [item for item in value if id(item) not in removed_ids]
            for key, value in all_by_sequence.items()
        }
    motifs = _prepare_motifs(motif_scan, motif_list, n_sequences, sequences.shape[1])
    per_base = (sequences * attributions).sum(axis=2)
    mean_attr = per_base.mean(axis=1)

    columns = {name: np.zeros(n_sequences, dtype=int) for name in _INT_COLUMNS}
    columns.update({name: np.full(n_sequences, np.nan) for name in _FLOAT_COLUMNS})
    for position in range(n_sequences):
        occupied = [(int(item.start), int(item.end)) for item in all_by_sequence[position]]
        context = _build_context(
            position, positive_by_sequence[position], occupied, motifs,
            per_base, mean_attr, sequences, options,
        )
        row = _sequence_metrics(context, sequences[position], options)
        for name, value in row.items():
            columns[name][position] = value

    feature_df = pd.DataFrame({name: columns[name] for name in ALL_COLUMNS}, index=df.index)
    details = {
        "params": options,
        "column_groups": COLUMN_GROUPS,
        "n_overlap_suppressed": len(removed_ids),
    }
    return feature_df, details
