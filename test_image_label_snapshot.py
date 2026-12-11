import numpy as np
from data import Images


def test_external_label_mutation_cannot_desynchronize_sampler_targets():
    labels = np.array([0, 1])
    dataset = Images(np.zeros((2, 32, 32, 3), dtype=np.uint8), labels, [0, 1])
    labels[0] = 9
    assert dataset[0][1] == dataset.targets[0] == 0
