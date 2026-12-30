"""Command-line entry point for a JSON-configured batch calculation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from seqeval.batch import BatchConfig, batch_calculate
from seqeval.io import read_sequence_file


def run_config(config_path, *, overwrite=False):
    """Read inputs and resources relative to the configuration file."""
    config_path = Path(config_path).expanduser().resolve()
    data = json.loads(config_path.read_text())
    allowed = {"output_dir", "singlecell_tasks", "celltype_tasks", "natural_data",
               "checkpoints", "reference_motifs", "bg_freq", "options"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown batch configuration fields: {sorted(unknown)}")

    def resolve(value):
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else config_path.parent / path)

    options = dict(data.get("options", {}))
    for name in ("dnabert2_model_path", "meme_path", "motif_clusters", "blat_exe"):
        if options.get(name):
            options[name] = resolve(options[name])
    if options.get("pretrained_path", "default") != "default":
        options["pretrained_path"] = resolve(options["pretrained_path"])
    config = BatchConfig(**options)

    def read_tables(key):
        return {task: read_sequence_file(resolve(path), sequence_col=config.sequence_col)
                for task, path in data.get(key, {}).items()}

    return batch_calculate(
        singlecell_task_seqs=read_tables("singlecell_tasks"),
        celltype_task_seqs=read_tables("celltype_tasks"),
        natural_data_dict=read_tables("natural_data"),
        complete_ckpts_path={task: resolve(path) for task, path in data.get("checkpoints", {}).items()},
        motif_enrichment=data.get("reference_motifs"), bg_freq=data.get("bg_freq"),
        output_dir=resolve(data["output_dir"]), config=config, overwrite=overwrite,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Calculate SeqEval metrics for SingleCell and CellType tasks.")
    parser.add_argument("--config", required=True, help="Path to a batch JSON configuration.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute tasks even when output pickle files exist.")
    args = parser.parse_args(argv)
    try:
        singlecell, celltype = run_config(args.config, overwrite=args.overwrite)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Completed: {len(singlecell)} SingleCell task(s), {len(celltype)} CellType task(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
