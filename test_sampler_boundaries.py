import numpy as np
import pytest
from data import PKSampler


@pytest.mark.parametrize("seed", [True, -1, 1.5, "42"])
def test_sampler_rejects_bad_seed_at_construction(seed):
    with pytest.raises(ValueError, match="seed"):
        PKSampler([0, 0, 1, 1], p=2, k=2, seed=seed)
