import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from gallery_artifacts import save_gallery,load_gallery


class GalleryAtomicWriteTest(unittest.TestCase):
    def test_failed_archive_write_preserves_previous_usable_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'model.pt'
            checkpoint.write_bytes(b'model')
            target=Path(directory)/'gallery.npz'
            data=dict(embeddings=np.eye(2),labels=[0,1],images=np.zeros((2,4,4,3)),classes=['a','b'])
            save_gallery(target,checkpoint,**data)
            original=target.read_bytes()
            def fail(stream, **kwargs):
                stream.write(b'partial')
                raise OSError('disk full')
            with patch('gallery_artifacts.np.savez',side_effect=fail), self.assertRaises(OSError):
                save_gallery(target,checkpoint,**data)
            self.assertEqual(target.read_bytes(),original)
            self.assertEqual({p.name for p in Path(directory).iterdir()},{'model.pt','gallery.npz'})
            np.testing.assert_array_equal(load_gallery(target,checkpoint)[1],[0,1])
