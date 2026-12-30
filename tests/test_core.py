import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from seqeval import SeqEval
import seqeval.tools.blat as blat_tools
import seqeval.tools.motifs as motif_tools


def make_trust() -> SeqEval:
    return SeqEval(
        pd.DataFrame(
            {
                "Sequence": ["ACGT", "GGGG", "ATATAT"],
                "source": ["natural", "generated", "generated"],
            }
        )
    )


class SeqEvalTests(unittest.TestCase):
    def test_public_api_contract(self):
        trust = make_trust()
        expected = {
            "add_GC_content",
            "add_complexity_score",
            "add_max_repeat_length",
            "add_max_tandem_repeat_length",
            "add_max_dispersed_repeat_count",
            "add_kmer_diversity",
            "add_seq2function_embedding",
            "add_DNABERT2_embedding",
            "add_kmer_embedding",
            "add_seq2function_prediction",
            "add_seq2function_attribution",
            "add_seqlets",
            "add_seqlet_features",
            "add_motif_features",
            "add_motif_diversity",
            "add_motif_recovery",
            "blat_match",
        }
        self.assertTrue(expected.issubset(set(dir(trust.cal))))
        for removed_namespace in ("within", "between", "pipe", "train", "plot"):
            self.assertFalse(hasattr(trust, removed_namespace))

    def test_basic_metrics_apply_to_all_rows(self):
        trust = make_trust()
        trust.cal.add_GC_content()
        trust.cal.add_complexity_score()
        trust.cal.add_max_repeat_length()
        trust.cal.add_max_tandem_repeat_length(min_unit_size=2)
        trust.cal.add_max_dispersed_repeat_count(unit_size=2)
        trust.cal.add_kmer_diversity(kmer_size=2)
        trust.cal.add_kmer_embedding(kmer_size=2)

        np.testing.assert_allclose(trust.df["GC_content"], [0.5, 1.0, 0.0])
        self.assertEqual(trust.df["max_repeat_length"].tolist(), [1, 4, 1])
        self.assertTrue(all(len(vector) == 16 for vector in trust.df["kmer_embedding"]))
        self.assertEqual(len(trust.history), 7)

    def test_knn_kmer_diversity_uses_neighbors_inside_each_group(self):
        trust = SeqEval(
            pd.DataFrame(
                {
                    "Sequence": ["AAA", "AAA", "TTT", "CCC"],
                    "source": ["a", "a", "a", "b"],
                },
                index=[4, 5, 6, 7],
            )
        )
        trust.cal.add_knn_kmer_diversity(
            group_col="source",
            k_neighbors=1,
            kmer_size=1,
        )

        np.testing.assert_allclose(
            trust.df["knn_kmer_diversity"],
            [0.0, 0.0, 1.0, np.nan],
        )
        self.assertEqual(trust.history[-1]["operation"], "add_knn_kmer_diversity")
        self.assertEqual(trust.history[-1]["group_col"], "source")

    def test_save_and_load(self):
        trust = make_trust()
        trust.cal.add_GC_content()
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "state.pkl"
            trust.save(output)
            restored = SeqEval.load(output)

        pd.testing.assert_frame_equal(restored.df, trust.df)
        self.assertEqual(restored.info["result_keys"], [])

    def test_blat_sequence_results_keep_source_rows_and_all_hits(self):
        trust = SeqEval(pd.DataFrame(
            {
                "seq": ["AAAA", "TTTT", "AAAA", "TTTT", "CCCC"],
                "tool": ["Tool A", "B", "Tool A", "B", "Tool A"],
            },
            index=[42, 19, 42, 42, 10],
        ), sequence_col="seq")
        original = trust.df.copy()

        def fake_blat(*, out_psl, **kwargs):
            records = []
            if out_psl.name == "Tool_A_vs_reference.psl":
                for query, target in [(1, 0), (1, 1), (2, 2)]:
                    fields = [
                        4, 0, 0, 0, 0, 0, 0, 0, "+", f"query_{query}",
                        4, 0, 4, f"db_{target}", 4, 0, 4, 1, "4,", "0,", "0,",
                    ]
                    records.append("\t".join(map(str, fields)))
            out_psl.write_text("\n".join(records))

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            blat_tools, "run_blat", side_effect=fake_blat
        ):
            reference = pd.Series(["AAAA", "AAAA", "CCCC"])
            summary = trust.cal.blat_match(
                reference, "tool", output_dir=tmp, keep_fasta=False
            )
            self.assertIs(summary, trust.results["blat_match"])
            self.assertEqual(summary["n_query_matched"].tolist(), [2, 0])
            self.assertEqual(summary["n_query_unmatched"].tolist(), [1, 2])
            self.assertEqual(summary["n_alignments"].tolist(), [3, 0])
            self.assertEqual(pd.read_csv(Path(tmp) / "blat_group_summary.csv").columns.tolist(),
                             summary.columns.tolist())
            details = trust.results["blat_match_sequences"]
            self.assertEqual(set(details), {"Tool A", "B"})
            self.assertEqual(trust.history[-1]["sequence_store_key"], "blat_match_sequences")
            a, b = details["Tool A"], details["B"]
            self.assertEqual(a["df_position"].tolist(), [0, 2, 4])
            self.assertEqual(a["df_index"].tolist(), [42, 42, 10])
            self.assertEqual(a["query_sequence"].tolist(), ["AAAA", "AAAA", "CCCC"])
            self.assertEqual(a["qName"].tolist(), ["query_0", "query_1", "query_2"])
            self.assertEqual(a["matched"].tolist(), [False, True, True])
            self.assertEqual(a["n_alignments"].tolist(), [0, 2, 1])
            self.assertEqual(a.at[0, "alignments"], [])
            hits = a.at[1, "alignments"]
            self.assertEqual([hit["tName"] for hit in hits], ["db_0", "db_1"])
            self.assertEqual(list(hits[0]), blat_tools.PSL_COLS)
            self.assertEqual(b["df_position"].tolist(), [1, 3])
            self.assertEqual(b["matched"].tolist(), [False, False])
            self.assertEqual(b["alignments"].tolist(), [[], []])

            trust.cal.blat_match(reference, "tool", output_dir=tmp, store_key="other")
            self.assertIs(trust.results["blat_match_sequences"], details)
            pd.testing.assert_frame_equal(trust.results["other_sequences"]["Tool A"], a)
            pd.testing.assert_frame_equal(trust.df, original)
            path = Path(tmp) / "state.pkl"
            trust.save(path)
            restored = SeqEval.load(path)
        pd.testing.assert_frame_equal(restored.results["blat_match_sequences"]["Tool A"], a)

    def test_motif_scan_uses_all_rows_and_blat_wrapper(self):
        trust = SeqEval(
            pd.DataFrame(
                {
                    "Sequence": ["AAAA", "CCCC", "GGGG"],
                    "source": ["natural", "generated", "natural"],
                },
                index=[10, 20, 30],
            )
        )
        scanned_lengths = []

        def fake_scan(frame, **kwargs):
            scanned_lengths.append(len(frame))
            output_col = kwargs["feature_col"]
            result = frame.reset_index(drop=True).copy()
            result[output_col] = [np.array([1, 0], dtype=np.float32)] * len(result)
            scan = pd.DataFrame(
                {
                    "ID": ["0", "2"],
                    "Matrix_id": ["M1", "M1"],
                    "strand": ["+", "+"],
                    "start": [0, 0],
                    "end": [2, 2],
                    "score": [3.0, 3.0],
                    "pval": [1e-6, 1e-6],
                    "qval": [1e-5, 1e-5],
                }
            )
            return result, ["M1", "M2"], scan

        with patch.object(motif_tools, "add_motif_features", side_effect=fake_scan):
            trust.cal.add_motif_features()

        self.assertEqual(scanned_lengths, [3])
        self.assertEqual(trust.results["motif_scan"]["ID"].tolist(), ["0", "2"])
        trust.cal.add_motif_diversity()
        trust.cal.add_motif_recovery(["M1"])
        self.assertEqual(trust.df["motif_recovery_ratio"].tolist(), [1.0, 1.0, 1.0])

        summary = pd.DataFrame({"ok": [1]})
        reference = pd.Series(["AAAA", "CCCC"], name="Sequence")
        with patch.object(blat_tools, "blat_group_match", return_value=summary) as mocked:
            result = trust.cal.blat_match(
                reference_dataset=reference,
                group_col="source",
            )
        self.assertIs(result, summary)
        self.assertIs(trust.results["blat_match"], summary)
        self.assertIsNone(mocked.call_args.kwargs["query_group"])
        self.assertEqual(mocked.call_args.kwargs["group_cols"], ["source"])
        self.assertEqual(mocked.call_args.kwargs["database_name"], "reference")
        self.assertEqual(mocked.call_args.kwargs["database"].tolist(), ["AAAA", "CCCC"])


if __name__ == "__main__":
    unittest.main()
