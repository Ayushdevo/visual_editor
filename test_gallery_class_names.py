import unittest
import numpy as np
from gallery_artifacts import _validate_gallery

class GalleryClassNameTests(unittest.TestCase):
    def test_blank_or_padded_class_names_are_rejected(self):
        for classes in (["", "b"], [" ", "b"], [" a", "a"], [b"a", b" "]):
            with self.subTest(classes=classes), self.assertRaisesRegex(ValueError, "classes"):
                _validate_gallery(np.eye(2), [0, 1], np.zeros((2, 2, 2)), classes)
        _validate_gallery(np.eye(2), [0, 1], np.zeros((2, 2, 2)), ["a", "b"])
