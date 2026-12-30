import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from seqeval import SeqEval
from seqeval.cal.attribution import _one_hot_sequences
from seqeval.tools.seqlet_metrics import calculate_seqlet_features


METRICS = [
    "n_valid_pos_seqlets_aug",
    "n_valid_pos_seqlet_with_matched_motif_aug",
    "valid_pos_seqlets_pair_uniq_aug",
    "valid_adjacent_heterotypic_seqlets_aug",
]


def make_inputs():
    frame = pd.DataFrame({"Sequence": ["AAACCCTTT", "AAACCCTTT"]}, index=[9, 9])
    sequences = _one_hot_sequences(frame["Sequence"], length=9)
    attributions = np.ones_like(sequences)
    positive = [
        SimpleNamespace(
            example_idx=0, start=start, end=start + 3,
            sequence=sequences[0, start:start + 3],
            contrib_scores=sequences[0, start:start + 3].copy(),
        )
        for start in [0, 3, 6]
    ]
    motifs = pd.DataFrame({
        "ID": ["0"] * 3, "Matrix_id": ["M0", "M1", "M2"],
        "start": [0, 3, 6], "end": [3, 6, 9],
    })
    return dict(
        df=frame, sequences=sequences, attributions=attributions,
        positive_seqlets=positive, all_seqlets=list(positive), motif_scan=motifs,
        params={"uniq_k": 3, "uniq_min_match": 3},
    )


class SeqletMetricTests(unittest.TestCase):
    def test_four_metrics_preserve_reverse_complement_and_nearest_neighbor_rules(self):
        inputs = make_inputs()
        features, details = calculate_seqlet_features(**inputs)
        self.assertEqual(list(features), METRICS)
        self.assertEqual(features.index.tolist(), [9, 9])
        np.testing.assert_allclose(features.iloc[0], [3, 3, 2 / 3, 3])
        np.testing.assert_allclose(features.iloc[1], [0, 0, np.nan, np.nan])
        self.assertTrue(pd.api.types.is_integer_dtype(features[METRICS[0]]))
        self.assertTrue(pd.api.types.is_integer_dtype(features[METRICS[1]]))
        self.assertEqual(set(details), {"params", "column_groups", "n_overlap_suppressed"})
        self.assertEqual(
            {name for group in details["column_groups"].values() for name in group},
            set(METRICS),
        )

    def test_entropy_filter_excludes_concentrated_attribution(self):
        inputs = make_inputs()
        scores = inputs["positive_seqlets"][0].contrib_scores
        scores[1:] = 0
        features, _ = calculate_seqlet_features(**inputs)
        np.testing.assert_allclose(features.iloc[0], [2, 2, 1, np.nan])

    def test_overlap_suppression_keeps_stronger_seqlet(self):
        inputs = make_inputs()
        sequences = inputs["sequences"]
        positive = [SimpleNamespace(
            example_idx=0, start=start, end=start + 3,
            sequence=sequences[0, start:start + 3],
            contrib_scores=sequences[0, start:start + 3] * strength,
        ) for start, strength in [(0, 1), (1, 2)]]
        inputs.update(
            positive_seqlets=positive, all_seqlets=list(positive),
            motif_scan=inputs["motif_scan"].iloc[:0],
            params={"overlap_min": 1},
        )
        features, details = calculate_seqlet_features(**inputs)
        np.testing.assert_allclose(features.iloc[0], [1, 0, np.nan, np.nan])
        self.assertEqual(details["n_overlap_suppressed"], 1)

    def test_motif_augmentation_and_filter_exclude_own_source_motif(self):
        frame = pd.DataFrame({"Sequence": ["AAACCCGGGTTT"]})
        sequences = _one_hot_sequences(frame["Sequence"], length=12)
        attributions = np.zeros_like(sequences)
        attributions[:, :3] = 1
        attributions[:, 6:9] = 3
        positive = [SimpleNamespace(
            example_idx=0, start=0, end=3,
            sequence=sequences[0, :3], contrib_scores=sequences[0, :3].copy(),
        )]
        inputs = dict(
            df=frame, sequences=sequences, attributions=attributions,
            positive_seqlets=positive, all_seqlets=positive,
            motif_scan=pd.DataFrame({
                "ID": ["0", "0"], "Matrix_id": ["M0", "M1"],
                "start": [0, 6], "end": [3, 9],
            }),
            params={"uniq_k": 3, "uniq_min_match": 3},
        )
        features, _ = calculate_seqlet_features(**inputs)
        np.testing.assert_allclose(features.iloc[0], [2, 1, 1, np.nan])
        filtered, _ = calculate_seqlet_features(**inputs, motif_list=["M0"])
        np.testing.assert_allclose(filtered.iloc[0], [1, 1, np.nan, np.nan])

    def test_api_prefix_history_details_and_save_load_only_retain_four_metrics(self):
        inputs = make_inputs()
        evaluation = SeqEval(inputs["df"])
        evaluation.results.update({
            "seq2function_attribution": {"all": inputs["attributions"]},
            "seqlets": {
                "pos_seqlets": inputs["positive_seqlets"],
                "seqlets": inputs["all_seqlets"],
            },
            "motif_scan": inputs["motif_scan"],
        })
        result = evaluation.cal.add_seqlet_features(
            uniq_k=3, uniq_min_match=3, output_prefix="features_",
            detail_store_key="retained_details",
        )
        expected_columns = ["features_" + name for name in METRICS]
        self.assertIs(result, evaluation.df)
        self.assertEqual(list(result), ["Sequence", *expected_columns])
        self.assertEqual(evaluation.history[-1]["output_cols"], expected_columns)
        self.assertEqual(
            set(evaluation.results["retained_details"]),
            {"params", "column_groups", "n_overlap_suppressed"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pkl"
            evaluation.save(path)
            restored = SeqEval.load(path)
        pd.testing.assert_frame_equal(restored.df, evaluation.df)
        self.assertEqual(restored.history, evaluation.history)
        self.assertEqual(restored.results["retained_details"], evaluation.results["retained_details"])

    def test_empty_input_returns_four_typed_columns(self):
        inputs = make_inputs()
        inputs.update(
            df=inputs["df"].iloc[:0], sequences=inputs["sequences"][:0],
            attributions=inputs["attributions"][:0], positive_seqlets=[], all_seqlets=[],
            motif_scan=inputs["motif_scan"].iloc[:0],
        )
        features, _ = calculate_seqlet_features(**inputs)
        self.assertEqual(features.shape, (0, 4))
        self.assertEqual(list(features), METRICS)

    def test_historical_import_path_uses_trimmed_implementation(self):
        from seqeval.tools.seqlets import calculate_seqlet_features as historical

        self.assertIs(historical, calculate_seqlet_features)


if __name__ == "__main__":
    unittest.main()
