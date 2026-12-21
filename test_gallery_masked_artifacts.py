import unittest
import numpy as np
from gallery_artifacts import _validate_gallery

class MaskedGalleryArtifactTests(unittest.TestCase):
    def test_hidden_values_are_rejected_in_all_artifact_fields(self):
        base = [np.eye(2), np.array([0, 1]), np.zeros((2, 2, 2)), np.array(["a", "b"])]
        for i, value in enumerate(base):
            masked = np.ma.array(value, mask=np.zeros(value.shape, dtype=bool))
            masked.mask.flat[0] = True
            data = list(base)
            data[i] = masked
            with self.subTest(index=i), self.assertRaisesRegex(ValueError, "masked"):
                _validate_gallery(*data)
        _validate_gallery(*base)
