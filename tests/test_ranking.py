import unittest

import numpy as np
import pandas as pd

from seqeval import SeqEval


def make_ranking_trust() -> SeqEval:
    rng = np.random.default_rng(42)
    rows = []
    tools = ["Tool A", "Tool B", "Tool C", "Tool D"]
    datasets = ["Dataset 1", "Dataset 2", "Dataset 3"]
    for dataset_index, dataset in enumerate(datasets):
        for tool_index, tool in enumerate(tools):
            for replicate in range(3):
                center = 0.42 + 0.09 * tool_index + 0.035 * dataset_index
                vector = rng.normal(
                    loc=[tool_index, dataset_index, replicate / 3, tool_index / 2],
                    scale=0.12,
                )
                rows.append(
                    {
                        "Sequence": "ACGT" * (replicate + 1),
                        "tool": tool,
                        "dataset": dataset,
                        "score": center + rng.normal(0, 0.025),
                        "embedding": vector,
                        "label": f"Class {tool_index % 3 + 1}",
                    }
                )
    return SeqEval(pd.DataFrame(rows))


class RankingTests(unittest.TestCase):
    def test_rank_tools_global_and_by_category(self):
        trust = make_ranking_trust()
        global_ranks = trust.rank_tools(
            value_col="score",
            tool_col="tool",
            aggregation="topn",
            top_n=2,
        )
        self.assertEqual(global_ranks.iloc[0]["tool"], "Tool D")
        self.assertEqual(global_ranks["rank"].tolist(), [1, 2, 3, 4])
        self.assertTrue((global_ranks["aggregation"] == "topn").all())

        category_ranks = trust.rank_tools(
            value_col="score",
            tool_col="tool",
            aggregation="mean",
            category_col="dataset",
        )
        self.assertEqual(len(category_ranks), 12)
        for _, panel in category_ranks.groupby("dataset"):
            self.assertEqual(sorted(panel["rank"].tolist()), [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
