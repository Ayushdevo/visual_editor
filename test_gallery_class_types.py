import tempfile
import unittest
from pathlib import Path
import numpy as np
from gallery_artifacts import _validate_gallery, save_gallery, load_gallery

class GalleryClassTypesTests(unittest.TestCase):
    def test_mixed_and_byte_class_names_are_not_coerced(self):
        for classes in (["plane", 7], [True, "plane"], [b"plane", b"car"], np.array([b"plane", b"car"])):
            with self.subTest(classes=classes), self.assertRaisesRegex(ValueError, "classes"):
                _validate_gallery(np.eye(2), [0, 1], np.zeros((2, 2)), classes)
    def test_checkpoint_class_labels_are_compared_without_coercion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            checkpoint = path / "weights.bin"
            checkpoint.write_bytes(b"weights")
            gallery = path / "gallery.npz"
            save_gallery(gallery, checkpoint, embeddings=np.eye(2), labels=[0, 1],
                         images=np.zeros((2, 2)), classes=["1", "plane"])
            for classes in ([1, "plane"], np.ma.array(["1", "plane"], mask=[True, False])):
                with self.assertRaisesRegex(ValueError, "classes"):
                    load_gallery(gallery, checkpoint, expected_classes=classes)
            load_gallery(gallery, checkpoint, expected_classes=["1", "plane"])
