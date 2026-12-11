import numpy as np
import pytest
from data import PKSampler


@pytest.mark.parametrize("seed", [True, -1, 1.5, "42"])
def test_sampler_rejects_bad_seed_at_construction(seed):
    with pytest.raises(ValueError, match="seed"):
        PKSampler([0, 0, 1, 1], p=2, k=2, seed=seed)


@pytest.mark.parametrize("labels", [[0, 0, np.nan, np.nan], [0, 0, np.inf, np.inf], [0j, 0j, 1j, 1j]])
def test_sampler_rejects_nonfinite_and_complex_labels(labels):
    with pytest.raises(ValueError, match="finite and real"):
        PKSampler(labels, p=2, k=2)
