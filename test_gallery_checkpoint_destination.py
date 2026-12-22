import os
import tempfile
import unittest
from pathlib import Path
from gallery_artifacts import save_gallery

class DestinationTests(unittest.TestCase):
    def test_same_file_and_alias_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.npz"
            checkpoint.write_bytes(b"original model")
            alias = Path(directory) / "alias.npz"
            os.link(checkpoint, alias)
            for target in (checkpoint, checkpoint.with_suffix(""), alias):
                with self.subTest(target=target):
                    with self.assertRaisesRegex(ValueError, "overwrite"):
                        save_gallery(target, checkpoint, embeddings=[[1, 2]], labels=[0],
                                     images=[[0, 1]], classes=["class"])
                    self.assertEqual(checkpoint.read_bytes(), b"original model")
                    self.assertEqual(alias.read_bytes(), b"original model")
