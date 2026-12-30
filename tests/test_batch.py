import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from seqeval import BatchConfig, SeqEval, batch_calculate
from seqeval.cal.api import CalculationAPI
from seqeval.cli import run_config
from seqeval.tools.seqlet_metrics import ALL_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
TASK = "EpisomalMPRA_HepG2"
CHECKPOINTS = {f"EpisomalMPRA_{cell}": cell for cell in ("HepG2", "K562", "SKNSH")}


def frame():
    return pd.DataFrame({"Sequence": ["ACGT" * 10, "GGCC" * 10], "Tools": ["a", "a"]}, index=[8, 8])


class BatchTests(unittest.TestCase):
    def test_sequence_workflow_values_persistence_resume_and_overwrite(self):
        config = BatchConfig(stages=("sequence",), verbose=False)
        source = frame()
        with tempfile.TemporaryDirectory() as tmp:
            single, cell = batch_calculate({TASK: source}, output_dir=tmp, config=config)
            self.assertEqual(cell, {})
            result = single[TASK]
            np.testing.assert_allclose(result.df["GC_content"], [0.5, 1])
            self.assertEqual(result.df.index.tolist(), [8, 8])
            self.assertIn("synthesizability_GC_ratio", result.df)
            self.assertEqual(len(result.df.iloc[0]["kmer_embedding"]), 4096)
            self.assertEqual(list(source), ["Sequence", "Tools"])
            output = Path(tmp) / "SingleCell" / f"{TASK}.pkl"
            saved = output.read_bytes()
            with patch.object(CalculationAPI, "calculate_all", side_effect=AssertionError("cache must not recompute")):
                resumed, _ = batch_calculate({TASK: None}, output_dir=tmp)
            pd.testing.assert_frame_equal(resumed[TASK].df, result.df)
            self.assertEqual(saved, output.read_bytes())
            changed = source.copy()
            changed["Sequence"] = ["A" * 40, "T" * 40]
            updated, _ = batch_calculate({TASK: changed}, output_dir=tmp, config=config, overwrite=True)
            self.assertEqual(updated[TASK].df["GC_content"].tolist(), [0, 0])
            self.assertFalse(list(output.parent.glob("*.tmp")))

    def test_object_api_celltype_predictions_and_specificity(self):
        evaluation = SeqEval(frame())
        scores = {"HepG2": [10, 1], "K562": [4, 3], "SKNSH": [6, 2]}

        def predict(cal, **kwargs):
            cal.df[kwargs["output_col"]] = scores[kwargs["ckpt_path"]]

        with patch.object(CalculationAPI, "add_seq2function_embedding", autospec=True) as embedding, patch.object(
            CalculationAPI, "add_seq2function_prediction", autospec=True, side_effect=predict
        ) as prediction:
            result = evaluation.cal.calculate_all(
                task=TASK, prediction_mode="celltype", complete_ckpts_path=CHECKPOINTS,
                config=BatchConfig(stages=("models",), verbose=False),
            )
        self.assertIs(result, evaluation.df)
        self.assertEqual(embedding.call_count, 1)
        self.assertEqual(prediction.call_count, 3)
        self.assertEqual(result["Target_activity"].tolist(), [10, 1])
        self.assertEqual(result["Specificity"].tolist(), [4, -2])
        self.assertEqual(evaluation.results["batch_calculation"]["prediction_mode"], "celltype")

    def test_full_workflow_calls_all_stages_and_only_four_seqlet_outputs(self):
        calls = []
        methods = ["add_GC_content", "add_synthesizability_GC", "add_complexity_score",
                   "add_max_repeat_length", "add_max_tandem_repeat_length", "add_max_dispersed_repeat_count",
                   "add_kmer_diversity", "add_kmer_embedding", "add_knn_kmer_diversity",
                   "add_seq2function_embedding", "add_seq2function_prediction", "add_DNABERT2_embedding",
                   "add_motif_features", "add_motif_diversity", "add_motif_recovery",
                   "add_seq2function_attribution", "add_seqlets", "add_seqlet_features", "blat_match"]

        def fake(name):
            def run(cal, **kwargs):
                calls.append((name, kwargs))
                if name == "add_seq2function_prediction":
                    cal.df[kwargs["output_col"]] = [1, 2]
                elif name == "add_seqlet_features":
                    for column in ALL_COLUMNS:
                        cal.df[column] = [0, 1]
            return run

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            for name in methods:
                stack.enter_context(patch.object(CalculationAPI, name, autospec=True, side_effect=fake(name)))
            single, cell = batch_calculate(
                {TASK: frame()}, {TASK: frame()}, {TASK: pd.DataFrame({"sequence": ["ACGT"]})},
                tmp, CHECKPOINTS, {TASK: ["M1"]}, {TASK: {base: 0.25 for base in "ACGT"}},
                config=BatchConfig(dnabert2_model_path="local-dnabert", verbose=False),
            )
            self.assertTrue((Path(tmp) / "SingleCell" / f"{TASK}.pkl").is_file())
            self.assertTrue((Path(tmp) / "CellType" / f"{TASK}.pkl").is_file())
            self.assertEqual(set(name for name, _ in calls), set(methods))
            for group in (single, cell):
                self.assertTrue(set(ALL_COLUMNS).issubset(group[TASK].df))
            blat = [args for name, args in calls if name == "blat_match"]
            self.assertEqual(blat[0]["output_dir"], Path(tmp) / "SingleCell" / TASK / "blat_output")
            self.assertEqual(blat[1]["output_dir"], Path(tmp) / "CellType" / TASK / "blat_output")
            motif = [args for name, args in calls if name == "add_motif_features"]
            self.assertEqual(motif[0]["bg_freq"], {base: 0.25 for base in "ACGT"})
            seqlet = [args for name, args in calls if name == "add_seqlet_features"]
            self.assertNotIn("collect_pairs", seqlet[0])
            self.assertNotIn("comb_min_gap", seqlet[0])
            self.assertEqual([name for name, _ in calls[:len(methods)]], methods)

    def test_all_pending_tasks_are_validated_before_calculation(self):
        config = BatchConfig(stages=("models",), verbose=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(CalculationAPI, "calculate_all") as calculate:
            with self.assertRaisesRegex(ValueError, "Missing checkpoints"):
                batch_calculate({TASK: frame(), "missing": frame()}, output_dir=tmp,
                                complete_ckpts_path=CHECKPOINTS, config=config)
            calculate.assert_not_called()
            self.assertFalse(list(Path(tmp).rglob("*.pkl")))

    def test_failed_recalculation_keeps_existing_result_and_cleans_temporary_file(self):
        config = BatchConfig(stages=("sequence",), verbose=False)
        with tempfile.TemporaryDirectory() as tmp:
            batch_calculate({TASK: frame()}, output_dir=tmp, config=config)
            path = Path(tmp) / "SingleCell" / f"{TASK}.pkl"
            before = path.read_bytes()
            with patch.object(SeqEval, "save", side_effect=RuntimeError("write interrupted")):
                with self.assertRaisesRegex(RuntimeError, "write interrupted"):
                    batch_calculate({TASK: frame()}, output_dir=tmp, config=config, overwrite=True)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(list(path.parent.glob("*.tmp")))

    def test_invalid_stage_dependencies_resources_and_task_paths(self):
        for stages in [("unknown",), ("seqlets",), (), "sequence"]:
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                BatchConfig(stages=stages)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Invalid task name"):
                batch_calculate({"../escape": frame()}, output_dir=tmp,
                                config=BatchConfig(stages=("sequence",)))
            with self.assertRaisesRegex(ValueError, "dnabert2_model_path"):
                batch_calculate({TASK: frame()}, output_dir=tmp,
                                config=BatchConfig(stages=("dnabert2",)))
            with self.assertRaisesRegex(ValueError, "reference_motifs"):
                batch_calculate({TASK: frame()}, output_dir=tmp,
                                config=BatchConfig(stages=("motifs",)))
            with self.assertRaisesRegex(ValueError, "unsupported CellType"):
                batch_calculate(celltype_task_seqs={"Unsupported_Cell": frame()}, output_dir=tmp,
                                complete_ckpts_path={"Unsupported_Cell": "checkpoint"},
                                config=BatchConfig(stages=("models",)))

    def test_json_runner_and_checkout_script_work_outside_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            frame().to_csv(tmp / "input.tsv", sep="\t", index=False)
            data = {"output_dir": "results", "singlecell_tasks": {TASK: "input.tsv"},
                    "options": {"stages": ["sequence"], "verbose": False}}
            path = tmp / "batch.json"
            path.write_text(json.dumps(data))
            single, _ = run_config(path)
            self.assertEqual(single[TASK].df["GC_content"].tolist(), [0.5, 1])
            result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/batch_calculate.py"),
                                     "--config", str(path)], cwd=tmp, text=True, capture_output=True,
                                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("1 SingleCell", result.stdout)

    def test_json_resource_paths_resolve_relative_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / "config.json"
            path.write_text(json.dumps({
                "output_dir": "out", "checkpoints": {TASK: "model.pt"},
                "options": {"stages": ["sequence"], "meme_path": "motifs.meme", "blat_exe": "bin/blat"},
            }))
            with patch("seqeval.cli.batch_calculate", return_value=({}, {})) as calculate:
                run_config(path)
            args = calculate.call_args.kwargs
            self.assertEqual(args["complete_ckpts_path"][TASK], str(tmp / "model.pt"))
            self.assertEqual(args["config"].meme_path, str(tmp / "motifs.meme"))
            self.assertEqual(args["config"].blat_exe, str(tmp / "bin/blat"))


if __name__ == "__main__":
    unittest.main()
