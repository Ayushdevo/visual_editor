import unittest
import numpy as np
from retrieval import L2Index

class BooleanEmbeddingTests(unittest.TestCase):
    def test_mixed_boolean_gallery_and_queries_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            L2Index([[1.5, True]])
        index = L2Index([[1, 2]])
        for query in ([True, 2], [[1.1, np.bool_(True)]]):
            with self.assertRaisesRegex(ValueError, "boolean"):
                index.search(query)
        np.testing.assert_allclose(index.distances([1.5, 2]), [[0.25]])
