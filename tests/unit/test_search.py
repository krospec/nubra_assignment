import unittest

from ingest.search import reciprocal_rank_fusion, tokenize


class HybridSearchUtilityTests(unittest.TestCase):
    def test_reciprocal_rank_fusion_rewards_consensus(self) -> None:
        scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])

        self.assertGreater(scores["b"], scores["a"])
        self.assertGreater(scores["a"], scores["c"])

    def test_tokenizer_preserves_compound_regulatory_terms(self) -> None:
        self.assertEqual(
            tokenize("non-tech-savvy client API key"),
            ["non-tech-savvy", "client", "api", "key"],
        )


if __name__ == "__main__":
    unittest.main()
