import tempfile
import unittest
from pathlib import Path
import numpy as np
from gallery_artifacts import save_gallery,load_gallery,checkpoint_fingerprint


class GalleryRowIntegrityTest(unittest.TestCase):
    def test_mismatched_rows_or_out_of_range_labels_cannot_be_saved_or_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'model.pt'
            checkpoint.write_bytes(b'model')
            path=Path(directory)/'gallery.npz'
            data=dict(embeddings=np.eye(2),labels=np.array([0,1]),images=np.zeros((2,4,4,3)),classes=['a','b'])
            for bad in ({**data,'labels':[0]},{**data,'labels':[0,2]},{**data,'images':np.zeros((1,4,4,3))}):
                with self.subTest(bad=bad.keys()), self.assertRaises(ValueError):
                    save_gallery(path,checkpoint,**bad)
                np.savez(path,**bad,checkpoint_sha256=checkpoint_fingerprint(checkpoint))
                with self.assertRaises(ValueError):
                    load_gallery(path,checkpoint)
            save_gallery(path,checkpoint,**data)
            np.testing.assert_allclose(load_gallery(path,checkpoint)[0],data['embeddings'])
