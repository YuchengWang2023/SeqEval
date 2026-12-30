"""Run the Step1 calculation workflow for one object or many benchmark tasks."""
from __future__ import annotations

import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from seqeval.core.trust import SeqEval

STAGES = ("sequence", "models", "dnabert2", "motifs", "seqlets", "blat")
CELLTYPE_TASKS = {
    "EpisomalMPRA": ("EpisomalMPRA_HepG2", "EpisomalMPRA_K562", "EpisomalMPRA_SKNSH"),
    "LentiMPRA": ("LentiMPRA_HepG2", "LentiMPRA_K562", "LentiMPRA_WTC11"),
}


@dataclass(frozen=True)
class BatchConfig:
    """Workflow options; defaults follow Step1_Cal.py, including all stages."""

    stages: tuple[str, ...] = STAGES
    sequence_col: str = "Sequence"
    group_col: str = "Tools"
    model_type: str = "alphagenome"
    pretrained_path: str = "default"
    length: int = 200
    batch_size: int = 128
    attribution_batch_size: int = 1280
    background_num: int = 30
    dnabert2_model_path: str | None = None
    dnabert2_conda_env: str = "dnabert2"
    dnabert2_batch_size: int = 32
    meme_path: str | None = None
    motif_clusters: str | None = None
    blat_exe: str | None = None
    verbose: bool = True

    def __post_init__(self):
        if isinstance(self.stages, str) or not self.stages or set(self.stages) - set(STAGES):
            raise ValueError(f"stages must be a nonempty selection from {STAGES}.")
        object.__setattr__(self, "stages", tuple(stage for stage in STAGES if stage in self.stages))
        if "seqlets" in self.stages and "motifs" not in self.stages:
            raise ValueError("The seqlets stage requires the motifs stage.")
        for name in ("length", "batch_size", "attribution_batch_size", "background_num", "dnabert2_batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")


def _reference_column(reference, sequence_col):
    if isinstance(reference, pd.DataFrame):
        for name in ("sequence", sequence_col):
            if name in reference:
                return reference[name]
        raise ValueError(f"Natural data must have 'sequence' or {sequence_col!r}.")
    if isinstance(reference, pd.Series):
        return reference
    raise TypeError("Natural data must be a DataFrame or a sequence Series.")


def _validate(evaluation, task, mode, checkpoints, reference_motifs, reference_sequences, config):
    if mode not in {"singlecell", "celltype"}:
        raise ValueError("prediction_mode must be 'singlecell' or 'celltype'.")
    if not task or not isinstance(task, str):
        raise ValueError("task must be a nonempty string.")
    if evaluation.sequence_col != config.sequence_col:
        raise ValueError("BatchConfig.sequence_col must match the SeqEval object's sequence column.")
    if evaluation.df.empty:
        raise ValueError(f"{task}: the input table is empty.")
    if {"sequence", "blat"}.intersection(config.stages) and config.group_col not in evaluation.df:
        raise ValueError(f"{task}: missing group column {config.group_col!r}.")
    required = set()
    if {"models", "seqlets"}.intersection(config.stages):
        required.add(task)
    if "models" in config.stages and mode == "celltype":
        candidates = CELLTYPE_TASKS.get(task.rsplit("_", 1)[0], ())
        if task not in candidates:
            raise ValueError(f"{task}: unsupported CellType task; expected one of {CELLTYPE_TASKS}.")
        required.update(candidates)
    missing = sorted(key for key in required if not checkpoints.get(key))
    if missing:
        raise ValueError(f"Missing checkpoints for tasks: {missing}.")
    if "dnabert2" in config.stages and not config.dnabert2_model_path:
        raise ValueError("dnabert2_model_path is required for the dnabert2 stage.")
    if "motifs" in config.stages and not reference_motifs:
        raise ValueError(f"{task}: reference_motifs must not be empty.")
    if "blat" in config.stages:
        column = _reference_column(reference_sequences, config.sequence_col)
        if not column.dropna().astype(str).str.len().gt(0).any():
            raise ValueError(f"{task}: natural sequences must not be empty.")


def calculate_all(
    evaluation: SeqEval, *, task: str, complete_ckpts_path=None,
    reference_motifs=None, reference_sequences=None, prediction_mode="singlecell",
    bg_freq=None, config: BatchConfig | None = None, output_dir: str | Path | None = None,
):
    """Run selected stages on one SeqEval object and return its DataFrame.

    The method is also exposed as ``evaluation.cal.calculate_all(...)``.
    ``output_dir`` is required for BLAT and holds this object's BLAT files.
    """
    config = config or BatchConfig()
    checkpoints = complete_ckpts_path or {}
    reference_motifs = None if reference_motifs is None else list(reference_motifs)
    _validate(evaluation, task, prediction_mode, checkpoints, reference_motifs, reference_sequences, config)
    if "blat" in config.stages and output_dir is None:
        raise ValueError("output_dir is required for the blat stage.")
    cal = evaluation.cal
    model = dict(model_type=config.model_type, pretrained_path=config.pretrained_path,
                 load_ckpt=True, length=config.length, batch_size=config.batch_size)
    attribution_key = f"attribution_{config.model_type}"
    timings = {}
    for stage in config.stages:
        if config.verbose:
            print(f"[{task}] starting {stage}", flush=True)
        start = time.perf_counter()
        if stage == "sequence":
            cal.add_GC_content()
            cal.add_synthesizability_GC()
            cal.add_complexity_score()
            cal.add_max_repeat_length()
            cal.add_max_tandem_repeat_length(min_unit_size=6, min_copies=2)
            cal.add_max_dispersed_repeat_count(unit_size=6)
            cal.add_kmer_diversity(kmer_size=6, normalize=True)
            cal.add_kmer_embedding(kmer_size=6)
            cal.add_knn_kmer_diversity(group_col=config.group_col, k_neighbors=10, kmer_size=6, metric="cosine")
        elif stage == "models":
            cal.add_seq2function_embedding(**model, ckpt_path=checkpoints[task], output_col=f"{config.model_type}_embedding")
            targets = (task,) if prediction_mode == "singlecell" else CELLTYPE_TASKS[task.rsplit("_", 1)[0]]
            for target in targets:
                cal.add_seq2function_prediction(
                    **model, ckpt_path=checkpoints[target],
                    output_col="Target_activity" if prediction_mode == "singlecell" else target,
                )
            if prediction_mode == "celltype":
                others = [name for name in targets if name != task]
                evaluation.df["Target_activity"] = evaluation.df[task]
                evaluation.df["Specificity"] = evaluation.df[task] - evaluation.df[others].max(axis=1)
                cal._record("add_celltype_specificity", task=task, prediction_cols=list(targets))
        elif stage == "dnabert2":
            cal.add_DNABERT2_embedding(
                model_path=config.dnabert2_model_path, conda_env=config.dnabert2_conda_env,
                batch_size=config.dnabert2_batch_size, max_length=config.length,
            )
        elif stage == "motifs":
            cal.add_motif_features(
                meme_path=config.meme_path, motif_clusters=config.motif_clusters,
                source="HOCOMOCO", output_type="binary", qval_cutoff=0.05,
                pval_cutoff=1e-4, bg_freq=bg_freq, show_progress=config.verbose,
            )
            cal.add_motif_diversity()
            cal.add_motif_recovery(reference_motifs=reference_motifs)
        elif stage == "seqlets":
            attribution_model = dict(model, batch_size=config.attribution_batch_size)
            cal.add_seq2function_attribution(**attribution_model, ckpt_path=checkpoints[task],
                                            store_key=attribution_key, background_num=config.background_num)
            cal.add_seqlets(attribution_key=attribution_key, window_size=10, flank_size=2,
                            target_fdr=0.05, min_passing_windows_frac=0.1,
                            max_passing_windows_frac=0.4, weak_threshold_for_counting_sign=0.8)
            cal.add_seqlet_features(attribution_key=attribution_key, tau=0.75,
                                    pseudo_overlap_min=6, overlap_min=4, uniq_k=6,
                                    uniq_min_match=5, fraction_1=0.75, fraction_2=0.75,
                                    min_motif_ov=1, min_seqlets=3)
        elif stage == "blat":
            cal.blat_match(reference_dataset=_reference_column(reference_sequences, config.sequence_col),
                           group_col=config.group_col, output_dir=Path(output_dir) / "blat_output",
                           blat_exe=config.blat_exe, verbose=config.verbose)
        timings[stage] = time.perf_counter() - start
        if config.verbose:
            print(f"[{task}] {stage}: {timings[stage]:.2f}s", flush=True)
    evaluation.results["batch_calculation"] = {
        "task": task, "prediction_mode": prediction_mode,
        "config": asdict(config), "timings_seconds": timings,
    }
    cal._record("calculate_all", task=task, prediction_mode=prediction_mode, stages=list(config.stages))
    return evaluation.df


def _atomic_save(evaluation, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        evaluation.save(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def batch_calculate(
    singlecell_task_seqs=None, celltype_task_seqs=None, natural_data_dict=None,
    output_dir: str | Path | None = None, complete_ckpts_path=None,
    motif_enrichment=None, bg_freq=None, *, config: BatchConfig | None = None,
    overwrite: bool = False,
) -> tuple[dict, dict]:
    """Compute SingleCell/CellType tasks and save one complete object per task.

    Inputs map task names to DataFrames. Resource mappings are keyed by task.
    Results are saved to ``output_dir/{SingleCell,CellType}/<task>.pkl``.
    Existing results are loaded without initializing models unless overwrite
    is true. Returns ``(singlecell_results, celltype_results)``.
    """
    config = config or BatchConfig()
    if not singlecell_task_seqs and not celltype_task_seqs:
        raise ValueError("Provide singlecell_task_seqs or celltype_task_seqs.")
    if output_dir is None:
        raise ValueError("output_dir is required.")
    output_dir = Path(output_dir)
    checkpoints = complete_ckpts_path or {}
    references = natural_data_dict or {}
    motifs = motif_enrichment or {}
    groups = (("SingleCell", singlecell_task_seqs or {}, "singlecell"),
              ("CellType", celltype_task_seqs or {}, "celltype"))
    plan = []
    # Validate all pending tasks before starting any expensive computation.
    for group, frames, mode in groups:
        for task, frame in frames.items():
            if not isinstance(task, str) or not task or task in {".", ".."} or "/" in task or "\\" in task:
                raise ValueError(f"Invalid task name: {task!r}.")
            path = output_dir / group / f"{task}.pkl"
            evaluation = None
            task_motifs = None
            task_bg = None
            if overwrite or not path.exists():
                evaluation = SeqEval(frame, sequence_col=config.sequence_col)
                task_motifs = list(motifs[task]) if task in motifs else None
                if bg_freq is not None and "motifs" in config.stages:
                    if task not in bg_freq:
                        raise ValueError(f"{task}: missing motif background in bg_freq.")
                    task_bg = bg_freq[task]
                _validate(evaluation, task, mode, checkpoints, task_motifs, references.get(task), config)
            plan.append((group, task, mode, path, evaluation, task_motifs, task_bg))
    result = {"SingleCell": {}, "CellType": {}}
    for group, task, mode, path, evaluation, task_motifs, task_bg in plan:
        if evaluation is None:
            if config.verbose:
                print(f"[{group}/{task}] loading existing {path}", flush=True)
            evaluation = SeqEval.load(path)
        else:
            evaluation.cal.calculate_all(
                task=task, prediction_mode=mode, complete_ckpts_path=checkpoints,
                reference_motifs=task_motifs, reference_sequences=references.get(task),
                bg_freq=task_bg, config=config, output_dir=path.parent / task,
            )
            _atomic_save(evaluation, path)
        result[group][task] = evaluation
    return result["SingleCell"], result["CellType"]
