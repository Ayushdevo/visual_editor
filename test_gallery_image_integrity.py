import tempfile
import unittest
from pathlib import Path
import numpy as np
from gallery_artifacts import save_gallery, load_gallery, checkpoint_fingerprint

class GalleryImageTests(unittest.TestCase):
    def test_invalid_image_payload_cannot_be_persisted_or_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            checkpoint.write_bytes(b"model")
            path = Path(directory) / "gallery.npz"
            base = dict(embeddings=np.eye(2), labels=[0, 1], classes=["a", "b"])
            for images in (np.full((2, 2, 2), np.nan), np.empty((2, 0, 2)), np.zeros(2)):
                data = {**base, "images": images}
                with self.assertRaisesRegex(ValueError, "images"):
                    save_gallery(path, checkpoint, **data)
                np.savez(path, **data, checkpoint_sha256=checkpoint_fingerprint(checkpoint))
                with self.assertRaisesRegex(ValueError, "images"):
                    load_gallery(path, checkpoint)
