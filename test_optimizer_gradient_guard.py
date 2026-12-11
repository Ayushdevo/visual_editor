import pytest
import torch
from optimizers import Optimizer


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_gradient_does_not_partially_update_parameters(value):
    first = torch.tensor([1.], requires_grad=True)
    second = torch.tensor([2.], requires_grad=True)
    opt = Optimizer([first, second])
    first.grad = torch.tensor([1.])
    second.grad = torch.tensor([value])
    with pytest.raises(ValueError, match="Gradients must be finite"):
        opt.step()
    assert first.item() == 1 and second.item() == 2
    assert not opt.state
