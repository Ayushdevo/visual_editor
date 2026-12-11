import numpy as np
import pytest
from eval import evaluate, triplet_accuracy


@pytest.mark.parametrize("function", [evaluate, triplet_accuracy])
@pytest.mark.parametrize("z", [[["1"], ["2"]], np.array([[1], [2]], dtype=object)])
def test_nonnumeric_embeddings_have_explicit_validation_errors(function, z):
    with pytest.raises(ValueError, match="numeric"):
        function(z, [0, 0])
