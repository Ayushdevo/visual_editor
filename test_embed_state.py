import pytest
import torch
from torch.utils.data import TensorDataset
from eval import embed


@pytest.mark.parametrize("training", [True, False])
def test_embedding_restores_model_mode(training):
    model = torch.nn.Linear(2, 2)
    model.train(training)
    dataset = TensorDataset(torch.ones(2, 2), torch.tensor([0, 1]))
    z, y = embed(model, dataset, "cpu")
    assert model.training is training
    assert z.shape == (2, 2)


def test_embedding_failure_restores_model_mode():
    model = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError):
        embed(model, TensorDataset(torch.ones(2, 3), torch.tensor([0, 1])), "cpu")
    assert model.training


@pytest.mark.parametrize("size", [True, 0, -1, 1.5])
def test_invalid_embedding_batch_size_fails_before_changing_mode(size):
    model = torch.nn.Linear(2, 2)
    dataset = TensorDataset(torch.ones(2, 2), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="batch_size"):
        embed(model, dataset, "cpu", batch_size=size)
    assert model.training
