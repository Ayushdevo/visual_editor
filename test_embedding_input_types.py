import unittest
import numpy as np
from retrieval import L2Index


class EmbeddingInputTypesTest(unittest.TestCase):
    def test_nonnumeric_gallery_or_query_is_not_coerced(self):
        for values in ([['1']], [[True]]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'numeric'):
                L2Index(values)
        index = L2Index([[1.], [2.]])
        for query in (['1'], [True], 1.):
            with self.subTest(query=query), self.assertRaises(ValueError):
                index.distances(query)
        np.testing.assert_allclose(index.distances([1.]), [[0.,1.]])
