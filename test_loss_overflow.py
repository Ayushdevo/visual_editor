import pytest
import torch
from loss import triplet_loss


def test_finite_embeddings_with_overflowing_distances_fail_before_backward():
    z = torch.tensor([[1e30], [-1e30], [0.], [1.]], requires_grad=True)
    with pytest.raises(ValueError, match="floating-point range"):
        triplet_loss(z, torch.tensor([0, 0, 1, 1]))
    assert z.grad is None
