import unittest
from unittest.mock import patch
import numpy as np
from retrieval import L2Index

class SearchMemoryTests(unittest.TestCase):
    def test_search_matches_full_stable_sort_without_distance_matrix(self):
        index = L2Index([[1, 2], [1, 2], [3, 4], [5, 6]])
        queries = [[1, 2], [5, 5], [2, 3]]
        d = index.distances(queries)
        d[np.arange(3), [0, 3, 1]] = np.inf
        expected = np.argsort(d, axis=1, kind="stable")[:, :2]
        with patch.object(index, "distances", side_effect=AssertionError("full matrix")):
            ids, values = index.search(queries, k=2, exclude=[0, 3, 1])
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(values, np.take_along_axis(d, expected, axis=1))

    def test_empty_query_batch(self):
        ids, distances = L2Index([[1, 2]]).search(np.empty((0, 2)), exclude=[])
        self.assertEqual(ids.shape, (0, 0))
        self.assertEqual(distances.shape, (0, 0))
