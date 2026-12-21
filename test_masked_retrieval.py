import unittest
import numpy as np
from retrieval import L2Index

class MaskedRetrievalTests(unittest.TestCase):
    def test_hidden_embeddings_or_exclusions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "masked"):
            L2Index(np.ma.array([[1, 2]], mask=[[True, False]]))
        index = L2Index([[1, 2], [3, 4]])
        with self.assertRaisesRegex(ValueError, "masked"):
            index.search(np.ma.array([1, 2], mask=[False, True]))
        with self.assertRaisesRegex(ValueError, "exclude"):
            index.search([1, 2], exclude=np.ma.array([0], mask=[True]))
        np.testing.assert_array_equal(index.search([1, 2], 1)[0], [[0]])
