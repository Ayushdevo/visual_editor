import tempfile
import unittest
from pathlib import Path
from gallery_artifacts import save_gallery

class BooleanGalleryTests(unittest.TestCase):
    def test_mixed_boolean_fields_do_not_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.pt"
            checkpoint.write_bytes(b"weights")
            target = Path(directory) / "gallery.npz"
            base = dict(embeddings=[[1, 2], [3, 4]], labels=[0, 1],
                        images=[[0, 1], [2, 3]], classes=["a", "b"])
            for field, malformed in (("embeddings", [[True, 2], [3, 4]]),
                                     ("labels", [0, True]),
                                     ("images", [[0, 1], [False, 3]])):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "boolean"):
                    save_gallery(target, checkpoint, **{**base, field: malformed})
                self.assertFalse(target.exists())
