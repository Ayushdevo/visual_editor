import pytest
from retrieval import L2Index


def test_gallery_snapshot_cannot_be_accidentally_modified_in_place():
    index = L2Index([[0., 1.], [2., 3.]])
    with pytest.raises(ValueError):
        index.gallery[0, 0] = float("nan")
    ids, distances = index.search([[0., 1.]], k=1)
    assert ids.tolist() == [[0]]
    assert distances.tolist() == [[0.]]
