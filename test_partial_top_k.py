import unittest
from unittest.mock import patch
import numpy as np
from retrieval import L2Index

class ExactPartialTopKTests(unittest.TestCase):
    def test_partial_selection_matches_full_sort_with_ties_and_exclusion(self):
        rng = np.random.default_rng(934)
        vectors = rng.integers(-3, 4, size=(700, 6))
        vectors[:100] = 0
        queries = np.vstack((np.zeros(6), vectors[33], vectors[110]))
        index = L2Index(vectors)
        for exclusion in (None, [0, 33, 110]):
            distances = index.distances(queries)
            if exclusion is not None:
                distances[np.arange(3), exclusion] = np.inf
            for k in (0, 1, 5, 103, 699, 700, 1000):
                expected = np.argsort(distances, axis=1, kind="stable")[:, :min(k, 700 - (exclusion is not None))]
                ids, values = index.search(queries, k=k, exclude=exclusion)
                np.testing.assert_array_equal(ids, expected)
                np.testing.assert_array_equal(values, np.take_along_axis(distances, expected, axis=1))
    def test_small_top_k_does_not_sort_whole_gallery(self):
        index = L2Index(np.arange(500).reshape(100, 5))
        with patch("retrieval.np.argsort", side_effect=AssertionError("full sort")):
            ids, _ = index.search([0, 1, 2, 3, 4], k=3)
        np.testing.assert_array_equal(ids, [[0, 1, 2]])
